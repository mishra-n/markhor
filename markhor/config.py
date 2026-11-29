"""Target configuration and machine settings.

A target file is deep-merged over ``defaults.yaml``; unknown keys are rejected, required
keys are checked, and relative paths are resolved. The result is a read-only ``Config``
with attribute access (``cfg.spectrum.annulus_kpc``) that also exposes the plain dict
(``cfg.raw``) for hashing into stage manifests.

Includes. A file may list other YAML files under ``include:`` (one path or a list; each is
``markhor:<rel>``, absolute, or relative to the including file's directory), typically the
field file written by ``markhor field build``. Precedence, lowest first::

    defaults.yaml < include[0] < include[1] < ... < the including file

and an included file's own includes come before it. The user-level files are overlaid on
each other before the merge over the defaults: dicts deep-merge, FREE_FORM sections and
other lists are replaced, and ``bands`` merge by ``key`` (an entry updates the band of the
same key field-wise, a new key is appended, ``{key: X, drop: true}`` removes band X). Each
file's keys are checked on their own, so an error names the file it came from; required
keys and paths are only checked and resolved on the merged result. ``cfg.raw["include"]``
lists the resolved include paths in precedence order.

Kept importable under Python 3.7 (the bagpipes environment).
"""

import copy
import hashlib
import json
import os
from pathlib import Path

import yaml

# The checkout this code runs from: its `markhor/` package is what stage subprocesses import and what
# the manifests' code hashes cover.
PACKAGE_ROOT = Path(__file__).resolve().parent.parent
# The repository root that `markhor:<rel>` paths, settings.yaml and the fields/, samples/ and targets/
# directories resolve against. $MARKHOR_ROOT points a second checkout (a worktree, a test copy) at
# another checkout's files: config hashes contain resolved paths, so they then come out the same.
MARKHOR_ROOT = (Path(os.environ["MARKHOR_ROOT"]).resolve() if os.environ.get("MARKHOR_ROOT")
                else PACKAGE_ROOT)
DEFAULTS_PATH = Path(__file__).resolve().parent / "defaults.yaml"
# A user-level settings file, read when the repository root has none.
USER_SETTINGS = Path(os.path.expanduser("~/.config/markhor/settings.yaml"))


def active_settings_path():
    """The machine settings file in use: $MARKHOR_SETTINGS when set; else settings.yaml of the
    repository root; else, when the repository has none, ~/.config/markhor/settings.yaml if it
    exists. The path returned may not exist (load_settings then uses the built-in defaults, unless
    the path was given explicitly)."""
    if os.environ.get("MARKHOR_SETTINGS"):
        return Path(os.environ["MARKHOR_SETTINGS"])
    repo = MARKHOR_ROOT / "settings.yaml"
    if not repo.is_file() and USER_SETTINGS.is_file():
        return USER_SETTINGS
    return repo


SETTINGS_PATH = active_settings_path()

# Sections whose contents are not checked against defaults.yaml.
FREE_FORM = {
    "target.qso",
    "astrometry.override",
    "photometry.peg.check.compare_curves",
    "bagpipes.fit_instructions",
}

REQUIRED = [
    "target.name", "target.ra", "target.dec", "target.z",
    "paths.data_dir", "muse.cube", "segmap.file",
]

BAND_KEYS = {
    "key", "label", "image", "hdu", "filter_curve", "flux_method", "mag_method", "zp",
    "space", "reddening_key", "a_lambda", "sed",
}
BAND_DEFAULTS = {
    "label": None, "hdu": None, "zp": None, "space": False, "reddening_key": None,
    "a_lambda": None, "sed": True,
}
FLUX_METHODS = {"dn_over_exptime", "dn_gain_over_exptime", "as_is"}
MAG_METHODS = {"zeropoint", "photflam", "header_zp"}
# Forward-model band options (markhor.imgfwd; no defaults here, so the bands hash is unchanged without
# them): psf_stretch off | psfsize, psfsize_band (its DR10 letter, default the key), clip_pass.
BAND_KEYS |= {"psf_stretch", "psfsize_band", "clip_pass"}
# figure_label: the band's letter in the summary's filter panel (TeX, e.g. '$g_{\rm HSC}$'; no
# default: derived from label, markhor.plots.style.filter_letter)
BAND_KEYS = BAND_KEYS | {"figure_label"}
# `{key: X, drop: true}` in a file's `bands` removes band X defined by the files it includes.
BAND_DROP = "drop"

# Band keys resolved to paths.
PATH_FIELDS = ["muse.cube", "segmap.file", "slit.file", "slit.aux_file", "phot_table.file"]
BAND_PATH_FIELDS = ["image", "filter_curve"]

# Per-band calibration terms (phot_correct; markhor.phot_correct.CAL_DEFAULTS) and bagpipes
# error handling (sed.fit): flux_scale_mag, zp_sys_mag, aperture_ee_arcsec, crnl, err_floor,
# drop_on_flag. Documented under phot_correct in defaults.yaml. Not in BAND_DEFAULTS: a band
# that sets none of them keeps its config hash, and the code reads them with their defaults.
BAND_KEYS = BAND_KEYS | {"flux_scale_mag", "zp_sys_mag", "aperture_ee_arcsec", "crnl", "err_floor",
                         "drop_on_flag"}


class ConfigError(ValueError):
    pass


class Section(object):
    """Read-only attribute view of a nested dict."""

    def __init__(self, data, name=""):
        object.__setattr__(self, "_data", data)
        object.__setattr__(self, "_name", name)

    def __getattr__(self, key):
        try:
            value = self._data[key]
        except KeyError:
            raise AttributeError("config has no key '{}'".format(
                (self._name + "." if self._name else "") + key))
        return _wrap(value, (self._name + "." if self._name else "") + key)

    def __getitem__(self, key):
        return self.__getattr__(key)

    def __contains__(self, key):
        return key in self._data

    def __setattr__(self, key, value):
        raise AttributeError("config is read-only")

    def get(self, key, default=None):
        return _wrap(self._data.get(key, default), key)

    def keys(self):
        return self._data.keys()

    def items(self):
        return [(k, _wrap(v, k)) for k, v in self._data.items()]

    def to_dict(self):
        return copy.deepcopy(self._data)

    def __repr__(self):
        return "Section({}, {})".format(self._name or "<root>", self._data)


def _wrap(value, name):
    if isinstance(value, dict):
        return Section(value, name)
    return value


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------

def _load_yaml(path):
    with open(str(path)) as fh:
        data = yaml.safe_load(fh)
    return data or {}


def _merge(defaults, override, path, errors):
    """Deep-merge ``override`` into a copy of ``defaults``; record unknown keys."""
    out = copy.deepcopy(defaults)
    for key, value in override.items():
        dotted = path + "." + key if path else key
        if key not in defaults:
            errors.append("unknown key '{}'".format(dotted))
            continue
        if dotted in FREE_FORM:
            out[key] = copy.deepcopy(value)
        elif isinstance(defaults[key], dict) and isinstance(value, dict):
            out[key] = _merge(defaults[key], value, dotted, errors)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _get_dotted(data, dotted):
    node = data
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def _set_dotted(data, dotted, value):
    parts = dotted.split(".")
    node = data
    for part in parts[:-1]:
        node = node[part]
    node[parts[-1]] = value


def resolve_path(value, data_dir):
    """Resolve a config path: absolute, `markhor:<rel>`, or relative to data_dir."""
    if value is None:
        return None
    value = str(value)
    if value.startswith("markhor:"):
        return str((MARKHOR_ROOT / value[len("markhor:"):]).resolve())
    p = Path(os.path.expanduser(value))
    if not p.is_absolute():
        p = Path(data_dir) / p
    return str(p)


def _validate_bands(bands, data_dir, errors, table=False):
    """Check and complete the merged bands. Unknown band keys are checked per file
    (`_check_file`), where the error can name the file. With ``table`` (photometry_source: table)
    a band is its key and filter curve only: there is no image to calibrate."""
    if not isinstance(bands, list) or not bands:
        errors.append("`bands` must be a non-empty list")
        return []
    out = []
    seen = set()
    for i, band in enumerate(bands):
        if not isinstance(band, dict):
            errors.append("bands[{}] is not a mapping".format(i))
            continue
        b = dict(BAND_DEFAULTS)
        b.update(band)
        for req in (("key", "filter_curve") if table else
                    ("key", "image", "filter_curve", "flux_method", "mag_method")):
            if b.get(req) in (None, ""):
                errors.append("bands[{}] is missing '{}'".format(i, req))
        key = b.get("key")
        if key in seen:
            errors.append("duplicate band key '{}'".format(key))
        seen.add(key)
        if table:
            if b.get("label") is None:
                b["label"] = str(key)
            for field in BAND_PATH_FIELDS:
                b[field] = resolve_path(b.get(field), data_dir)
            out.append(b)
            continue
        if b.get("flux_method") not in FLUX_METHODS:
            errors.append("band '{}': flux_method must be one of {}".format(key, sorted(FLUX_METHODS)))
        if b.get("mag_method") not in MAG_METHODS:
            errors.append("band '{}': mag_method must be one of {}".format(key, sorted(MAG_METHODS)))
        if b.get("mag_method") == "zeropoint" and b.get("zp") is None:
            errors.append("band '{}': mag_method 'zeropoint' needs `zp`".format(key))
        if b.get("label") is None:
            b["label"] = str(key)
        for field in BAND_PATH_FIELDS:
            b[field] = resolve_path(b.get(field), data_dir)
        out.append(b)
    return out


# ---------------------------------------------------------------------------
# includes: several user-level files overlaid before the merge over the defaults
# ---------------------------------------------------------------------------

def resolve_include(value, including_file):
    """Absolute path of an `include` entry: `markhor:<rel>` (the markhor repository),
    absolute, or relative to the directory of the file that includes it."""
    value = str(value)
    if value.startswith("markhor:"):
        p = MARKHOR_ROOT / value[len("markhor:"):]
    else:
        p = Path(os.path.expanduser(value))
        if not p.is_absolute():
            p = Path(including_file).parent / p
    return p.resolve()


def _config_files(path, chain=()):
    """``path`` and every file it includes as (path, data) pairs, lowest precedence first.

    Each include comes before the file that lists it (with its own includes before it), in
    the listed order. ``chain`` holds the files that include ``path``, top level first; an
    include that is already on it is a cycle. The `include` key is consumed here.
    """
    data = _load_yaml(path)
    if not isinstance(data, dict):
        raise ConfigError("{}: expected a mapping of config keys, not a {}".format(
            path, type(data).__name__))
    data = dict(data)
    entries = data.pop("include", None)
    if entries is None:
        entries = []
    elif isinstance(entries, str):
        entries = [entries]
    elif not (isinstance(entries, list) and all(isinstance(e, str) for e in entries)):
        raise ConfigError("{}: `include` must be a path or a list of paths".format(path))
    chain = tuple(chain) + (path,)
    files = []
    for entry in entries:
        inc = resolve_include(entry, path)
        if inc in chain:
            raise ConfigError("include cycle: {}".format(
                " -> ".join(str(p) for p in chain + (inc,))))
        if not inc.is_file():
            raise ConfigError("{}: include '{}' not found ({})".format(path, entry, inc))
        files += _config_files(inc, chain)
    files.append((path, data))
    return files


def _check_file(defaults, data, where, errors):
    """Key checks of one file on its own: unknown keys, exactly as `_merge` reports them,
    and unknown band keys. ``where`` prefixes each message ('' for the top-level file)."""
    found = []
    _merge(defaults, data, "", found)
    bands = data.get("bands")
    if "bands" in data and not isinstance(bands, list):
        found.append("`bands` must be a list")
    for i, band in enumerate(bands if isinstance(bands, list) else []):
        if not isinstance(band, dict):
            continue                    # reported after the merge ("is not a mapping")
        unknown = set(band) - BAND_KEYS - {BAND_DROP}
        if unknown:
            found.append("bands[{}] has unknown keys {}".format(i, sorted(unknown)))
        extra = sorted(set(band) - {"key", BAND_DROP})
        if band.get(BAND_DROP) and extra:
            found.append("bands[{}] drops band '{}' but also sets {}".format(
                i, band.get("key"), extra))
    errors.extend(where + e for e in found)


def _overlay(base, layer, path, where, errors):
    """``layer`` over ``base``, both user-level configs: dicts deep-merge, FREE_FORM sections
    and lists are replaced, and `bands` merge by key (`_overlay_bands`)."""
    out = copy.deepcopy(base)
    for key, value in layer.items():
        dotted = path + "." + key if path else key
        if dotted == "bands":
            out[key] = _overlay_bands(base.get(key), value, where, errors)
        elif dotted in FREE_FORM:
            out[key] = copy.deepcopy(value)
        elif isinstance(base.get(key), dict) and isinstance(value, dict):
            out[key] = _overlay(base[key], value, dotted, where, errors)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _overlay_bands(base, layer, where, errors):
    """The `bands` of one file merged into those of the files below it.

    An entry whose key is a band from below updates that band field-wise (it keeps its
    place); ``{key: X, drop: true}`` removes band X; any other entry is appended. The
    `drop` flag is consumed. Entries that are not mappings or have no key are appended
    as they are, for `_validate_bands` to report.
    """
    if not isinstance(layer, list):
        return copy.deepcopy(layer)     # replaced; `_check_file` reports it
    out = [copy.deepcopy(b) for b in base] if isinstance(base, list) else []
    below = {}
    for j, band in enumerate(out):
        if isinstance(band, dict) and band.get("key") is not None:
            below.setdefault(band["key"], j)
    dropped, seen = set(), set()
    for i, entry in enumerate(layer):
        if not isinstance(entry, dict):
            out.append(copy.deepcopy(entry))
            continue
        entry = copy.deepcopy(entry)
        drop = entry.pop(BAND_DROP, False)
        key = entry.get("key")
        if key is not None and key in seen:
            errors.append("{}duplicate band key '{}'".format(where, key))
            continue
        seen.add(key)
        j = below.get(key)
        if drop:
            if j is None:
                errors.append("{}bands[{}] drops band '{}', which no included file defines".format(
                    where, i, key))
            else:
                dropped.add(j)
        elif j is not None:
            out[j].update(entry)
        else:
            out.append(entry)
    return [b for j, b in enumerate(out) if j not in dropped]


class Config(Section):
    """Validated target configuration."""

    def __init__(self, data, source=None):
        Section.__init__(self, data, "")
        object.__setattr__(self, "source", None if source is None else str(source))

    # ---- raw access ----------------------------------------------------
    @property
    def raw(self):
        return copy.deepcopy(self._data)

    @property
    def includes(self):
        """Resolved paths of the included files, lowest precedence first."""
        return list(self._data.get("include") or [])

    def section_hash(self, keys):
        """sha1 of the listed dotted sections, for stage freshness checks."""
        payload = {k: _get_dotted(self._data, k) for k in sorted(keys)}
        blob = json.dumps(payload, sort_keys=True, default=str).encode()
        return hashlib.sha1(blob).hexdigest()

    # ---- bands ---------------------------------------------------------
    @property
    def band_keys(self):
        return [b["key"] for b in self._data["bands"]]

    def band(self, key):
        for b in self._data["bands"]:
            if b["key"] == key:
                return Section(b, "bands." + key)
        raise KeyError("no band '{}' (have {})".format(key, self.band_keys))

    @property
    def bands_list(self):
        return [Section(b, "bands." + b["key"]) for b in self._data["bands"]]

    @property
    def ground_band_keys(self):
        return [b["key"] for b in self._data["bands"] if not b.get("space")]

    @property
    def space_band_keys(self):
        return [b["key"] for b in self._data["bands"] if b.get("space")]

    @property
    def sed_band_keys(self):
        return [b["key"] for b in self._data["bands"] if b.get("sed", True)]

    @property
    def peg_apply_to(self):
        peg = self._data["photometry"]["peg"]
        apply_to = peg.get("apply_to", "ground")
        if apply_to == "ground":
            return [k for k in self.ground_band_keys]
        return list(apply_to)

    @property
    def stamp_order(self):
        """figure.stamp_order, else the fitted bands (sed: true) by pivot wavelength (config order
        when a filter curve cannot be read)."""
        order = self._data["figure"].get("stamp_order")
        if order:
            return list(order)
        keys = self.sed_band_keys
        try:
            from markhor.filters import load_filter
            pivots = [load_filter(self.band(k).filter_curve, name=k).pivot for k in keys]
        except (IOError, OSError, ValueError):
            return keys
        return [k for _, k in sorted(zip(pivots, keys), key=lambda t: t[0])]

    @property
    def astrometry_reference(self):
        ref = self._data["astrometry"].get("reference")
        return ref if ref is not None else self.band_keys[0]

    @property
    def name(self):
        return self._data["target"]["name"]

    @property
    def z(self):
        return float(self._data["target"]["z"])


def settings_overrides():
    """(config_overrides of the active settings.yaml or None, its path).

    The active settings file is $MARKHOR_SETTINGS, else markhor's settings.yaml; read at call
    time so stage subprocesses (which inherit MARKHOR_SETTINGS) see the same overrides.
    """
    path = active_settings_path()
    if not path.is_file():
        return None, path
    return (_load_yaml(path) or {}).get("config_overrides"), path


def load_config(path):
    """Load and validate a target YAML file and the files it includes.

    A ``config_overrides`` block in the active settings.yaml is merged on top of the target
    (after every file), e.g. to run a whole sample with a different spectrum.errors into a
    separate output_root. Being part of the config, it enters every stage's config hash.
    """
    path = Path(path).resolve()
    defaults = _load_yaml(DEFAULTS_PATH)
    files = _config_files(path)
    errors = []
    user = {}
    for source, layer in files:
        where = "" if source == path else "{}: ".format(source)
        _check_file(defaults, layer, where, errors)
        user = _overlay(user, layer, "", where, errors)
    overrides, settings_path = settings_overrides()
    if overrides:
        where = "{} config_overrides: ".format(settings_path)
        _check_file(defaults, overrides, where, errors)
        user = _overlay(user, overrides, "", where, errors)
    data = _merge(defaults, user, "", [])     # unknown keys were reported file by file above
    data["include"] = [str(source) for source, _ in files[:-1]]

    table = data.get("photometry_source") == "table"
    for dotted in REQUIRED:
        if dotted == "muse.cube" and data.get("spectrum_source") in ("slit", "none"):
            continue                      # no cube is read (astrometry then skips the MUSE image)
        if dotted == "segmap.file" and table:
            continue                      # no image and no cube: nothing to segment
        if _get_dotted(data, dotted) in (None, ""):
            errors.append("missing required key '{}'".format(dotted))

    data_dir = data["paths"].get("data_dir")
    if data_dir:
        data_dir = os.path.expanduser(str(data_dir))
        if not os.path.isabs(data_dir):
            # relative to the target file's folder: the stages run in their own folders, so a path
            # relative to the caller's working directory would not be found there
            data_dir = str((path.parent / data_dir).resolve())
        data["paths"]["data_dir"] = data_dir
        for dotted in PATH_FIELDS:
            _set_dotted(data, dotted, resolve_path(_get_dotted(data, dotted), data_dir))
        data["bands"] = _validate_bands(data["bands"], data_dir, errors, table=table)

        keys = [b["key"] for b in data["bands"]]
        refs = {
            "astrometry.reference": data["astrometry"].get("reference"),
            "astrometry.detect_band": data["astrometry"].get("detect_band"),
            "photometry.peg.reference": data["photometry"]["peg"].get("reference"),
            "photometry.peg.via": data["photometry"]["peg"].get("via"),
            "figure.stamp_reference": data["figure"].get("stamp_reference"),
        }
        for dotted, value in refs.items():
            if value is not None and value not in keys:
                errors.append("{} = '{}' is not a band key {}".format(dotted, value, keys))
        for dotted in ("figure.stamp_order",):
            for value in (_get_dotted(data, dotted) or []):
                if value not in keys:
                    errors.append("{} lists unknown band '{}'".format(dotted, value))
        apply_to = data["photometry"]["peg"].get("apply_to")
        if apply_to != "ground":
            for value in (apply_to or []):
                if value not in keys:
                    errors.append("photometry.peg.apply_to lists unknown band '{}'".format(value))

    if data["astrometry"].get("source") not in ("target", "field"):
        errors.append("astrometry.source must be 'target' or 'field'")
    if data["astrometry"].get("source") == "field" and not (data.get("target") or {}).get("field"):
        errors.append("astrometry.source 'field' needs target.field")
    ap = data["segmap"].get("aperture_arcsec")
    if ap is not None:
        if data["segmap"].get("segment_id") is not None:
            errors.append("segmap.aperture_arcsec and segmap.segment_id exclude each other")
        if not isinstance(ap, (int, float)) or isinstance(ap, bool) or not ap > 0:
            errors.append("segmap.aperture_arcsec must be a positive number of arcsec")
    if data["segmap"].get("aperture_frame") not in ("muse", "reference"):
        errors.append("segmap.aperture_frame must be 'muse' or 'reference'")
    if data["muse"].get("wave_medium") not in ("air", "vacuum"):
        errors.append("muse.wave_medium must be 'air' or 'vacuum'")
    if data["spectrum"].get("extraction") not in ("segmap", "circle", "fwdmodel"):
        errors.append("spectrum.extraction must be 'segmap', 'circle' or 'fwdmodel'")
    if data["spectrum"].get("extraction") == "fwdmodel" and not (data.get("hst_segmap") or {}).get("seg_ids"):
        errors.append("spectrum.extraction 'fwdmodel' needs a reviewed hst_segmap (markhor sample hst-segments --apply)")
    if data["spectrum"].get("background") not in ("masked", "ring"):
        errors.append("spectrum.background must be 'masked' or 'ring'")
    if data["spectrum"].get("errors") not in ("empirical", "propagated", "legacy"):
        errors.append("spectrum.errors must be 'empirical', 'propagated' or 'legacy'")
    if data["spectrum"].get("extraction") == "circle" and not data["spectrum"].get("aperture_kpc"):
        errors.append("spectrum.extraction 'circle' needs spectrum.aperture_kpc")
    if data["reddening"].get("source") not in ("catalog", "table"):
        errors.append("reddening.source must be 'catalog' or 'table'")
    if data["bagpipes"].get("photometry") not in ("mag", "flux"):
        errors.append("bagpipes.photometry must be 'mag' or 'flux'")
    if data["photometry"].get("method") not in ("segment", "fwdmodel", "auto"):
        errors.append("photometry.method must be 'segment', 'fwdmodel' or 'auto'")
    if data["photometry"].get("method") == "fwdmodel" and not (data.get("hst_segmap") or {}).get("seg_ids"):
        errors.append("photometry.method 'fwdmodel' needs a reviewed hst_segmap (markhor sample hst-segments --apply)")
    if (data["photometry"].get("fwdmodel") or {}).get("kernel") not in ("matched", "direct", "moffat"):
        errors.append("photometry.fwdmodel.kernel must be 'matched', 'direct' or 'moffat'")
    for b in data["bands"]:
        if str(b.get("psf_stretch") or "off") not in ("off", "psfsize"):
            errors.append("band '{}': psf_stretch must be 'off' or 'psfsize'".format(b.get("key")))
    if data["photometry"]["peg"].get("enabled") not in (True, False, "auto"):
        errors.append("photometry.peg.enabled must be true, false or auto")
    if data["photometry"]["peg"]["check"].get("on_fail") not in ("warn", "error"):
        errors.append("photometry.peg.check.on_fail must be 'warn' or 'error'")
    psrc = data.get("photometry_source")
    if psrc not in ("images", "table"):
        errors.append("photometry_source must be 'images' or 'table'")
    elif psrc == "table":
        if not data["phot_table"].get("file"):
            errors.append("photometry_source 'table' needs phot_table.file")
        if data.get("spectrum_source") == "muse":
            errors.append("photometry_source 'table' goes with spectrum_source 'slit' (a 1-D spectrum) or "
                          "'none'; a cube target measures its photometry on images")
        if data["photometry"].get("method") != "segment":
            errors.append("photometry_source 'table' needs photometry.method: segment (the default)")
        if data["photometry"]["peg"].get("reference") is not None:
            errors.append("photometry_source 'table' needs photometry.peg.reference: null")
        if str((data["photometry"].get("qso_subtraction") or {}).get("method") or "none") != "none":
            errors.append("photometry_source 'table' needs photometry.qso_subtraction.method: none")
    src = data.get("spectrum_source")
    if src not in ("muse", "slit", "none"):
        errors.append("spectrum_source must be 'muse', 'slit' or 'none'")
    elif src != "muse":
        if src == "slit" and not data["slit"].get("file"):
            errors.append("spectrum_source 'slit' needs slit.file")
        if src == "slit" and data["slit"].get("format") not in ("spec1d", "1dspec", "cosmos", "desi", "table"):
            errors.append("slit.format must be 'spec1d', '1dspec', 'cosmos', 'desi' or 'table'")
        if data["bagpipes"].get("use_spectrum"):
            errors.append("spectrum_source '{}' needs bagpipes.use_spectrum: false (a slit spectrum is "
                          "calibrated against the photometric fit, not fitted)".format(src))
        if (data["bagpipes"].get("lines_in_sed") or {}).get("enabled"):
            errors.append("spectrum_source '{}' needs bagpipes.lines_in_sed.enabled: false".format(src))
        if data["calib_lines"].get("source") != "linefit":
            errors.append("spectrum_source '{}' needs calib_lines.source: linefit".format(src))
    if data["slit"].get("flux") not in ("relative", "absolute"):
        errors.append("slit.flux must be 'relative' or 'absolute'")
    if data["slit_calib"].get("line_scale") not in ("per_line", "global"):
        errors.append("slit_calib.line_scale must be 'per_line' or 'global'")
    mc = data["muse_calib"]
    if mc.get("mode") not in ("bagpipes", "fixed"):
        errors.append("muse_calib.mode must be 'bagpipes' or 'fixed'")
    elif mc.get("mode") == "fixed":
        if src != "muse":
            errors.append("muse_calib.mode fixed is for spectrum_source muse")
        if data["calib_lines"].get("source") != "linefit":
            errors.append("muse_calib.mode fixed needs calib_lines.source: linefit")
        if isinstance(mc.get("fixed"), bool) or not isinstance(mc.get("fixed"), (int, float)) or mc["fixed"] <= 0:
            errors.append("muse_calib.mode fixed needs a factor muse_calib.fixed > 0")

    if errors:
        raise ConfigError("{}:\n  - {}".format(path, "\n  - ".join(errors)))
    return Config(data, source=path)


# ---------------------------------------------------------------------------
# machine settings
# ---------------------------------------------------------------------------

class Settings(Section):
    def __init__(self, data, source):
        Section.__init__(self, data, "settings")
        # the settings file; None for the built-in defaults (no file)
        object.__setattr__(self, "source", None if source is None else str(source))

    def python_for(self, env):
        """The interpreter of a stage environment: ``envs.<env>``; without one, ``envs.fitting``; without
        that, the interpreter running now. One Python with every dependency therefore needs no
        ``envs`` at all."""
        import sys
        envs = self._data.get("envs") or {}
        return envs.get(env) or envs.get("fitting") or sys.executable

    @property
    def output_root(self):
        return Path(os.path.expanduser(self._data["output_root"])).resolve()

    @property
    def read_only_roots(self):
        return [Path(os.path.expanduser(p)).resolve() for p in self._data.get("read_only_roots", [])]

    def subprocess_env(self, base=None, python=None):
        """Environment for stage subprocesses: PYTHONPATH, PYOBS, a headless backend,
        SOURCE_DATE_EPOCH=0, and the conda env's lib/ first on LD_LIBRARY_PATH.

        SOURCE_DATE_EPOCH fixes the CreationDate matplotlib writes into PDFs, so redrawing
        an unchanged figure gives the same bytes. LD_LIBRARY_PATH matters: without it the
        system libstdc++ (older than the env's) can be picked up depending on import order,
        and pymultinest needs libmultinest.so.
        """
        env = dict(os.environ if base is None else base)
        if python:
            lib = Path(python).resolve().parent.parent / "lib"
            if lib.is_dir():
                old = env.get("LD_LIBRARY_PATH")
                env["LD_LIBRARY_PATH"] = str(lib) + (os.pathsep + old if old else "")
        parts = [str(PACKAGE_ROOT)]
        pyobs = self._data.get("pyobs") or {}
        if pyobs.get("parent"):
            parts.append(str(pyobs["parent"]))
        if env.get("PYTHONPATH"):
            parts.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(parts)
        if pyobs.get("root"):
            env["PYOBS"] = str(pyobs["root"])
        env["MPLBACKEND"] = "Agg"
        env["SOURCE_DATE_EPOCH"] = "0"
        if self.source is None:
            # built-in defaults: the stage subprocesses run elsewhere and must use the same root
            env["MARKHOR_OUTPUT_ROOT"] = str(self.output_root)
        else:
            env["MARKHOR_SETTINGS"] = str(self.source)
        return env

    def apply_to_current_process(self):
        """Make pyobs importable and PYOBS set when running in-process (tests, notebooks)."""
        import sys
        pyobs = self._data.get("pyobs") or {}
        if pyobs.get("parent") and str(pyobs["parent"]) not in sys.path:
            sys.path.append(str(pyobs["parent"]))
        if pyobs.get("root"):
            os.environ.setdefault("PYOBS", str(pyobs["root"]))


def default_settings():
    """The settings used when there is no settings file: every stage runs under the current
    interpreter and the run directories go to $MARKHOR_OUTPUT_ROOT, else ./runs."""
    root = os.environ.get("MARKHOR_OUTPUT_ROOT") or str(Path.cwd() / "runs")
    return {"envs": {}, "output_root": root}


def load_settings(path=None):
    """The machine settings: ``path``, else the active settings file (active_settings_path). Without
    an explicit path, without $MARKHOR_SETTINGS and without a file, the built-in defaults."""
    if path is None:
        # $MARKHOR_SETTINGS as it is now (it may have been set after this module was imported)
        named = os.environ.get("MARKHOR_SETTINGS")
        path = named or SETTINGS_PATH
        if not named and not Path(path).is_file():
            return Settings(default_settings(), None)
    path = Path(path).resolve()
    data = _load_yaml(path)
    data.setdefault("envs", {})            # no envs: every stage under the current interpreter
    if "output_root" not in data:
        raise ConfigError("{} is missing '{}'".format(path, "output_root"))
    return Settings(data, path)
