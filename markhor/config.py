"""Target configuration and machine settings.

A target file is deep-merged over ``defaults.yaml``; unknown keys are rejected, required
keys are checked, and relative paths are resolved. The result is a read-only ``Config``
with attribute access (``cfg.spectrum.annulus_kpc``) that also exposes the plain dict
(``cfg.raw``) for hashing into stage manifests.

Kept importable under Python 3.7 (the bagpipes environment).
"""

import copy
import hashlib
import json
import os
from pathlib import Path

import yaml

MARKHOR_ROOT = Path(__file__).resolve().parent.parent
DEFAULTS_PATH = Path(__file__).resolve().parent / "defaults.yaml"
SETTINGS_PATH = Path(os.environ.get("MARKHOR_SETTINGS", str(MARKHOR_ROOT / "settings.yaml")))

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

# Band keys resolved to paths.
PATH_FIELDS = ["muse.cube", "segmap.file"]
BAND_PATH_FIELDS = ["image", "filter_curve"]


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


def _validate_bands(bands, data_dir, errors):
    if not isinstance(bands, list) or not bands:
        errors.append("`bands` must be a non-empty list")
        return []
    out = []
    seen = set()
    for i, band in enumerate(bands):
        if not isinstance(band, dict):
            errors.append("bands[{}] is not a mapping".format(i))
            continue
        unknown = set(band) - BAND_KEYS
        if unknown:
            errors.append("bands[{}] has unknown keys {}".format(i, sorted(unknown)))
        b = dict(BAND_DEFAULTS)
        b.update(band)
        for req in ("key", "image", "filter_curve", "flux_method", "mag_method"):
            if b.get(req) in (None, ""):
                errors.append("bands[{}] is missing '{}'".format(i, req))
        key = b.get("key")
        if key in seen:
            errors.append("duplicate band key '{}'".format(key))
        seen.add(key)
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


class Config(Section):
    """Validated target configuration."""

    def __init__(self, data, source=None):
        Section.__init__(self, data, "")
        object.__setattr__(self, "source", None if source is None else str(source))

    # ---- raw access ----------------------------------------------------
    @property
    def raw(self):
        return copy.deepcopy(self._data)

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
        order = self._data["figure"].get("stamp_order")
        return list(order) if order else self.band_keys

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


def load_config(path):
    """Load and validate a target YAML file."""
    path = Path(path).resolve()
    defaults = _load_yaml(DEFAULTS_PATH)
    user = _load_yaml(path)
    errors = []
    data = _merge(defaults, user, "", errors)

    for dotted in REQUIRED:
        if _get_dotted(data, dotted) in (None, ""):
            errors.append("missing required key '{}'".format(dotted))

    data_dir = data["paths"].get("data_dir")
    if data_dir:
        data_dir = os.path.expanduser(str(data_dir))
        data["paths"]["data_dir"] = data_dir
        for dotted in PATH_FIELDS:
            _set_dotted(data, dotted, resolve_path(_get_dotted(data, dotted), data_dir))
        data["bands"] = _validate_bands(data["bands"], data_dir, errors)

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

    if data["muse"].get("wave_medium") not in ("air", "vacuum"):
        errors.append("muse.wave_medium must be 'air' or 'vacuum'")
    if data["spectrum"].get("extraction") not in ("segmap", "circle"):
        errors.append("spectrum.extraction must be 'segmap' or 'circle'")
    if data["spectrum"].get("extraction") == "circle" and not data["spectrum"].get("aperture_kpc"):
        errors.append("spectrum.extraction 'circle' needs spectrum.aperture_kpc")
    if data["reddening"].get("source") not in ("catalog", "table"):
        errors.append("reddening.source must be 'catalog' or 'table'")
    if data["photometry"]["peg"]["check"].get("on_fail") not in ("warn", "error"):
        errors.append("photometry.peg.check.on_fail must be 'warn' or 'error'")

    if errors:
        raise ConfigError("{}:\n  - {}".format(path, "\n  - ".join(errors)))
    return Config(data, source=path)


# ---------------------------------------------------------------------------
# machine settings
# ---------------------------------------------------------------------------

class Settings(Section):
    def __init__(self, data, source):
        Section.__init__(self, data, "settings")
        object.__setattr__(self, "source", str(source))

    def python_for(self, env):
        envs = self._data["envs"]
        if env not in envs:
            raise ConfigError("settings.yaml has no interpreter for env '{}'".format(env))
        return envs[env]

    @property
    def output_root(self):
        return Path(os.path.expanduser(self._data["output_root"])).resolve()

    @property
    def read_only_roots(self):
        return [Path(os.path.expanduser(p)).resolve() for p in self._data.get("read_only_roots", [])]

    def subprocess_env(self, base=None, python=None):
        """Environment for stage subprocesses: PYTHONPATH, PYOBS, a headless backend, and
        the conda env's lib/ first on LD_LIBRARY_PATH.

        The last one matters: without it the system libstdc++ (older than the env's) can be
        picked up depending on import order, and pymultinest needs libmultinest.so.
        """
        env = dict(os.environ if base is None else base)
        if python:
            lib = Path(python).resolve().parent.parent / "lib"
            if lib.is_dir():
                old = env.get("LD_LIBRARY_PATH")
                env["LD_LIBRARY_PATH"] = str(lib) + (os.pathsep + old if old else "")
        parts = [str(MARKHOR_ROOT)]
        pyobs = self._data.get("pyobs") or {}
        if pyobs.get("parent"):
            parts.append(str(pyobs["parent"]))
        if env.get("PYTHONPATH"):
            parts.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(parts)
        if pyobs.get("root"):
            env["PYOBS"] = str(pyobs["root"])
        env["MPLBACKEND"] = "Agg"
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


def load_settings(path=None):
    path = Path(path or SETTINGS_PATH).resolve()
    data = _load_yaml(path)
    for key in ("envs", "output_root"):
        if key not in data:
            raise ConfigError("{} is missing '{}'".format(path, key))
    return Settings(data, path)
