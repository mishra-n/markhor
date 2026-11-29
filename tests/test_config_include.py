"""Config `include:` (field files under target files) and freshness hygiene.

Include: precedence (nested too), the path forms, cycles, file-named errors, the
bands merge (update/append/drop), FREE_FORM replacement, required keys after the merge,
config hashes that follow an included file, and a regression check that a config without
includes resolves exactly as it did before includes existed.

Freshness hygiene: plots are not stage inputs, dropped inputs of old manifests are
ignored, and stage subprocesses get SOURCE_DATE_EPOCH=0 so PDFs are byte-stable.

Kept importable under Python 3.7.
"""

import os
import subprocess
import sys
import textwrap
import types

import pytest

from markhor import config
from markhor.config import MARKHOR_ROOT, ConfigError, Settings, load_config
from markhor.layout import PLOT_KEYS, PRODUCTS, Layout
from markhor.manifest import fingerprint, freshness
from markhor.registry import STAGES, get_stage, upstream_products
from markhor.stage import manifest_record


FIELD = textwrap.dedent("""
    paths: {data_dir: /data/field}
    muse: {cube: cube.fits, notch: [5800.0, 5960.0]}
    segmap: {file: seg.fits}
    bands:
      - {key: g, image: g.fits, filter_curve: markhor:filters/decam_g.txt,
         flux_method: dn_over_exptime, mag_method: zeropoint, zp: 25.9, reddening_key: G}
      - {key: r, label: 'IMACS r', image: r.fits, filter_curve: markhor:filters/decam_r.txt,
         flux_method: dn_over_exptime, mag_method: zeropoint, zp: 26.2, reddening_key: R}
      - {key: F814W_HST, image: /hst/f814w.fits, hdu: SCI, filter_curve: /abs/f814w.txt,
         space: true, flux_method: as_is, mag_method: photflam, a_lambda: 0.03}
    astrometry: {reference: r, detect_band: F814W_HST}
    photometry: {peg: {reference: F814W_HST, via: r}}
""")

TARGET_BLOCK = "target: {name: T, ra: 10.0, dec: -20.0, z: 0.3}\n"


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text))
    return path.resolve()


def _target(tmp_path, include, extra=""):
    """targets/T.yaml under tmp_path: `include` (a YAML value) + target block + extra."""
    text = "include: {}\n".format(include) + TARGET_BLOCK + textwrap.dedent(extra)
    return _write(tmp_path / "targets" / "T.yaml", text)


def _field(tmp_path, extra=""):
    """fields/F.yaml under tmp_path: FIELD + extra (top-level keys FIELD does not set)."""
    return _write(tmp_path / "fields" / "F.yaml", FIELD + textwrap.dedent(extra))


def _settings(tmp_path):
    return Settings({"envs": {"fitting": sys.executable}, "output_root": str(tmp_path / "runs"),
                     "read_only_roots": []}, tmp_path / "settings.yaml")


# ---- precedence -------------------------------------------------------------

def test_precedence_defaults_includes_nested_target(tmp_path):
    # defaults < base (included by F) < F < extra < target
    base = _write(tmp_path / "fields" / "base.yaml", """
        spectrum: {annulus_kpc: [2.0, 20.0]}
        lines: {sky_half_width: 5.0}
        figure: {stamp_size_kpc: 30.0}
        sfr: {extra_scatter_dex: 0.1}
    """)
    field = _field(tmp_path, """
    include: base.yaml
    lines: {sky_half_width: 6.0, mcmc: {nsteps: 10}}
    figure: {stamp_size_kpc: 31.0}
    """)
    extra = _write(tmp_path / "extra.yaml", """
        figure: {stamp_size_kpc: 32.0}
        sfr: {min_snr_decrement: 4.0}
    """)
    target = _write(tmp_path / "T.yaml", """
        include: [fields/F.yaml, extra.yaml]
        target: {name: T, ra: 10.0, dec: -20.0, z: 0.3}
        sfr: {min_snr_decrement: 5.0}
        lines: {mcmc: {seed: 7}}
        photometry: {peg: {check: {on_fail: error}}}
    """)
    cfg = load_config(target)
    assert cfg.spectrum.annulus_kpc == [2.0, 20.0]      # nested include over defaults
    assert cfg.lines.sky_half_width == 6.0              # including file over its include
    assert cfg.figure.stamp_size_kpc == 32.0            # include[1] over include[0]
    assert cfg.sfr.min_snr_decrement == 5.0             # target over every include
    assert cfg.sfr.extra_scatter_dex == 0.1
    assert cfg.sfr.log_c_halpha == 41.27                # untouched default
    mcmc = cfg.lines.mcmc                               # dicts deep-merge across files
    assert (mcmc.nsteps, mcmc.seed, mcmc.nwalkers) == (10, 7, 60)
    peg = cfg.photometry.peg                            # ... at any depth
    assert (peg.reference, peg.via, peg.check.on_fail) == ("F814W_HST", "r", "error")
    assert peg.check.templates == ["starburst1", "starburst2", "irregular"]
    assert cfg.raw["include"] == [str(base), str(field), str(extra)]
    assert cfg.includes == cfg.raw["include"]


def test_include_path_forms(tmp_path, monkeypatch):
    root = tmp_path / "repo"                            # stands in for the markhor repository
    monkeypatch.setattr(config, "MARKHOR_ROOT", root)
    monkeypatch.setenv("HOME", str(tmp_path / "repo"))
    field = _write(root / "fields" / "F.yaml", FIELD)
    resolved = []
    for form in ["markhor:fields/F.yaml", "../repo/fields/F.yaml", str(field), "~/fields/F.yaml"]:
        cfg = load_config(_target(tmp_path, form))
        resolved.append(cfg.raw)
        assert cfg.includes == [str(field)], form
        assert cfg.muse.cube == "/data/field/cube.fits"
    assert all(r == resolved[0] for r in resolved)
    # a single-entry list is the same as a string
    assert load_config(_target(tmp_path, "[markhor:fields/F.yaml]")).raw == resolved[0]


def test_diamond_include_is_not_a_cycle(tmp_path):
    _write(tmp_path / "c.yaml", "figure: {stamp_size_kpc: 1.0}\n")
    _write(tmp_path / "a.yaml", "include: c.yaml\nfigure: {stamp_size_kpc: 2.0}\n")
    _write(tmp_path / "b.yaml", "include: c.yaml\n")
    _field(tmp_path)
    target = _write(tmp_path / "T.yaml", "include: [fields/F.yaml, a.yaml, b.yaml]\n" + TARGET_BLOCK)
    cfg = load_config(target)
    names = [os.path.basename(p) for p in cfg.includes]
    assert names == ["F.yaml", "c.yaml", "a.yaml", "c.yaml", "b.yaml"]
    assert cfg.figure.stamp_size_kpc == 1.0             # b's own include re-applies c over a


def test_include_cycle_lists_the_chain(tmp_path):
    a = _write(tmp_path / "a.yaml", "include: sub/b.yaml\n")
    b = _write(tmp_path / "sub" / "b.yaml", "include: ../a.yaml\n")
    target = _write(tmp_path / "T.yaml", "include: a.yaml\n" + TARGET_BLOCK)
    with pytest.raises(ConfigError) as err:
        load_config(target)
    assert "include cycle: {} -> {} -> {} -> {}".format(target, a, b, a) in str(err.value)
    selfref = _write(tmp_path / "S.yaml", "include: S.yaml\n" + TARGET_BLOCK)
    with pytest.raises(ConfigError, match="include cycle"):
        load_config(selfref)


def test_missing_or_malformed_include(tmp_path):
    target = _target(tmp_path, "../fields/nope.yaml")
    with pytest.raises(ConfigError) as err:
        load_config(target)
    assert str(target) in str(err.value) and "nope.yaml" in str(err.value)
    with pytest.raises(ConfigError, match="must be a path or a list of paths"):
        load_config(_target(tmp_path, "{a: 1}"))
    _write(tmp_path / "fields" / "list.yaml", "- 1\n- 2\n")
    with pytest.raises(ConfigError, match="expected a mapping"):
        load_config(_target(tmp_path, "../fields/list.yaml"))


# ---- errors name their file -------------------------------------------------

def test_unknown_key_in_an_include_names_that_file(tmp_path):
    base = _write(tmp_path / "fields" / "base.yaml", "lines: {sky_halfwidth: 3.0}\n")
    field = _field(tmp_path, """
    include: base.yaml
    spectrum: {anulus_kpc: [1, 2]}
    """)
    target = _target(tmp_path, "../fields/F.yaml", "\n    figure: {stamp_sise_kpc: 3}\n")
    with pytest.raises(ConfigError) as err:
        load_config(target)
    msg = str(err.value)
    assert msg.startswith(str(target) + ":")
    assert "{}: unknown key 'lines.sky_halfwidth'".format(base) in msg
    assert "{}: unknown key 'spectrum.anulus_kpc'".format(field) in msg
    assert "\n  - unknown key 'figure.stamp_sise_kpc'" in msg      # the target's own: unprefixed


def test_unknown_band_key_in_an_include_names_that_file(tmp_path):
    _field(tmp_path)
    zps = _write(tmp_path / "fields" / "zps.yaml", """
        bands:
          - {key: r, zp: 26.3}
          - {key: g, zeropoint: 25.0}
    """)
    with pytest.raises(ConfigError) as err:
        load_config(_target(tmp_path, "[../fields/F.yaml, ../fields/zps.yaml]"))
    assert "{}: bands[1] has unknown keys ['zeropoint']".format(zps) in str(err.value)


# ---- bands ------------------------------------------------------------------


def test_band_drop_and_duplicate_errors(tmp_path):
    _field(tmp_path)
    target = _target(tmp_path, "../fields/F.yaml", """
    bands:
      - {key: q, drop: true}
      - {key: g, drop: true, zp: 1.0}
    """)
    with pytest.raises(ConfigError) as err:
        load_config(target)
    msg = str(err.value)
    assert "\n  - bands[0] drops band 'q', which no included file defines" in msg
    assert "\n  - bands[1] drops band 'g' but also sets ['zp']" in msg
    # a key listed twice in one included file is named with that file
    zps = _write(tmp_path / "fields" / "zps.yaml", """
        bands:
          - {key: g, zp: 25.8}
          - {key: g, zp: 25.7}
    """)
    with pytest.raises(ConfigError) as err:
        load_config(_target(tmp_path, "[../fields/F.yaml, ../fields/zps.yaml]"))
    assert "{}: duplicate band key 'g'".format(zps) in str(err.value)


def test_a_band_key_appears_once_per_file(tmp_path):
    # replacing a band is an update (null clears a field), not a drop plus a redefinition
    _field(tmp_path)
    redefine = _target(tmp_path, "../fields/F.yaml", """
    bands:
      - {key: g, drop: true}
      - {key: g, image: /new/g.fits, flux_method: as_is, mag_method: header_zp}
    """)
    with pytest.raises(ConfigError, match="\n  - duplicate band key 'g'"):
        load_config(redefine)
    cfg = load_config(_target(tmp_path, "../fields/F.yaml", """
    bands:
      - {key: g, image: /new/g.fits, flux_method: as_is, mag_method: header_zp, zp: null}
    """))
    g = cfg.band("g")
    assert (g.image, g.mag_method, g.zp, g.reddening_key) == ("/new/g.fits", "header_zp", None, "G")


# ---- FREE_FORM and lists ------------------------------------------------------

def test_free_form_sections_and_lists_are_replaced_between_files(tmp_path):
    _field(tmp_path, """
    target: {qso: {ra: 1.0, dec: 2.0}}
    bagpipes:
      n_live: 100
      fit_instructions:
        exponential: {age: [0.1, 15.0]}
        dust: {type: Calzetti, Av: [0.0, 2.0]}
    lines: {sky_lines: [5577.34, 6300.30, 6363.78]}
    """)
    _write(tmp_path / "fields" / "offsets.yaml", "astrometry: {override: {g: [0.1, 0.2]}}\n")
    target = _target(tmp_path, "[../fields/F.yaml, ../fields/offsets.yaml]", """
    astrometry: {override: {r: [0.0, 0.1]}}
    bagpipes: {fit_instructions: {delayed: {age: [0.1, 10.0]}}}
    lines: {sky_lines: [5577.34, 6300.30]}
    """)
    raw = load_config(target).raw
    assert raw["bagpipes"]["fit_instructions"] == {"delayed": {"age": [0.1, 10.0]}}
    assert raw["bagpipes"]["n_live"] == 100             # sibling of a FREE_FORM section kept
    assert raw["astrometry"]["override"] == {"r": [0.0, 0.1]}
    assert raw["astrometry"]["detect_band"] == "F814W_HST"
    assert raw["lines"]["sky_lines"] == [5577.34, 6300.30]
    assert raw["target"]["qso"] == {"ra": 1.0, "dec": 2.0}   # set only in the field file
    assert raw["target"]["name"] == "T"
    qso = _write(tmp_path / "targets" / "Q.yaml", """
        include: ../fields/F.yaml
        target: {name: T, ra: 10.0, dec: -20.0, z: 0.3, qso: {ra: 3.0}}
    """)
    assert load_config(qso).raw["target"]["qso"] == {"ra": 3.0}


# ---- required keys and paths after the merge ---------------------------------

def test_required_keys_are_checked_after_the_merge(tmp_path):
    field = _field(tmp_path)
    with pytest.raises(ConfigError) as err:
        load_config(field)                              # a field file alone is not a target
    msg = str(err.value)
    for key in ("target.name", "target.ra", "target.dec", "target.z"):
        assert "missing required key '{}'".format(key) in msg
    assert "unknown key" not in msg and "paths.data_dir" not in msg
    cfg = load_config(_target(tmp_path, "../fields/F.yaml"))
    assert (cfg.name, cfg.z) == ("T", 0.3)
    assert cfg.segmap.file == "/data/field/seg.fits"


# ---- provenance and freshness ---------------------------------------------------

def test_section_hash_follows_an_included_file(tmp_path):
    field = _field(tmp_path)
    target = _target(tmp_path, "../fields/F.yaml")
    keys = get_stage("photometry").config_keys
    before = load_config(target)
    manifest = {"status": "ok", "config_hash": before.section_hash(keys), "inputs": [], "outputs": []}

    _write(field, "# a comment only\n" + FIELD)
    same = load_config(target)
    assert same.section_hash(keys) == before.section_hash(keys)
    assert freshness(manifest, same.section_hash(keys), []) == (True, "fresh")

    _write(field, FIELD.replace("zp: 26.2", "zp: 26.3"))
    after = load_config(target)
    assert after.section_hash(["bands"]) != before.section_hash(["bands"])
    assert after.section_hash(["spectrum"]) == before.section_hash(["spectrum"])
    assert freshness(manifest, after.section_hash(keys), []) == (False, "config changed")


# ---- a config without includes resolves exactly as before -----------------------
#
# The loader below is load_config and its helpers copied verbatim from markhor/config.py
# as it was before `include:` support (file sha1 061b011559326e53d72947ec1d6ee47b7a9b239d),
# except that it returns the resolved dict instead of a Config. Both loaders read the same
# defaults.yaml, so the comparison isolates the loader change and stays valid when
# defaults change.

_PRE_INCLUDE_LOADER = r'''
import copy
import hashlib
import json
import os
from pathlib import Path

import yaml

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
    return data
'''


def _pre_include_loader():
    mod = types.ModuleType("markhor_config_pre_include")
    mod.MARKHOR_ROOT = config.MARKHOR_ROOT
    mod.DEFAULTS_PATH = config.DEFAULTS_PATH
    exec(compile(_PRE_INCLUDE_LOADER, "<markhor/config.py before include>", "exec"), mod.__dict__)
    return mod


MINIMAL = """
    target: {name: T, ra: 10.0, dec: -20.0, z: 0.3, qso: {ra: 10.1, dec: -20.1}}
    paths: {data_dir: ~/data}
    muse: {cube: cube.fits}
    segmap: {file: seg.fits}
    bands:
      - {key: g, image: g.fits, filter_curve: markhor:filters/decam_g.txt,
         flux_method: dn_over_exptime, mag_method: zeropoint, zp: 25.0}
      - {key: F814W_HST, image: f.fits, filter_curve: /abs/f814w.txt, space: true,
         flux_method: as_is, mag_method: photflam}
    bagpipes: {fit_instructions: {delayed: {age: [0.1, 10]}}}
    astrometry: {override: {g: [0.1, 0.0]}}
    sfr: {extra_scatter_dex: 0.2}
"""


def test_minimal_config_resolves_as_before(tmp_path):
    path = _write(tmp_path / "t.yaml", MINIMAL)
    assert load_config(path).raw == _pre_include_loader().load_config(path)


@pytest.mark.parametrize("extra", [       # top-level keys MINIMAL does not set
    "\n    spectrum: {anulus_kpc: [1, 2]}\n",
    "\n    figure: {stamp_reference: q}\n",
    "\n    figure: {stamp_order: [g, q]}\n",
    "\n    reddening: {source: sfd}\n",
    "\n    lines: {mcmc: {seeds: 1}}\n    environment: {dv: 1}\n",
])
def test_invalid_config_errors_are_kept(tmp_path, extra):
    path = _write(tmp_path / "t.yaml", MINIMAL + extra)
    pre = _pre_include_loader()
    with pytest.raises(pre.ConfigError) as old:
        pre.load_config(path)
    with pytest.raises(ConfigError) as new:
        load_config(path)
    assert str(new.value) == str(old.value)


def test_invalid_band_errors_are_kept(tmp_path):
    bad = MINIMAL.replace(", zp: 25.0}", ", zp: 25.0, zeropoint: 1}").replace(
        "mag_method: photflam}", "mag_method: photflam}\n      - {key: g, image: g.fits}")
    path = _write(tmp_path / "t.yaml", bad)
    pre = _pre_include_loader()
    with pytest.raises(pre.ConfigError) as old:
        pre.load_config(path)
    with pytest.raises(ConfigError) as new:
        load_config(path)
    old_lines = set(str(old.value).splitlines())
    new_lines = set(str(new.value).splitlines())
    assert "  - bands[0] has unknown keys ['zeropoint']" in new_lines
    assert "  - duplicate band key 'g'" in new_lines
    # no message is new or reworded; the repeated band is no longer validated field by field
    assert new_lines <= old_lines
    assert all("bands[2]" in l or "band 'g':" in l for l in old_lines - new_lines)


# ---- plots are not inputs ------------------------------------------------------

def test_plot_keys_are_exactly_the_pdf_products():
    for stage, products in PRODUCTS.items():
        for key, filename in products.items():
            assert ((stage, key) in PLOT_KEYS) == filename.endswith(".pdf"), (stage, key)
    for pair in [("astrometry", "plot"), ("spectrum", "masks_plot"), ("linefit", "corner"),
                 ("sed_fit", "plot_fit"), ("figure", "summary")]:
        assert pair in PLOT_KEYS


def test_upstream_products_skip_plots(tmp_path):
    settings = _settings(tmp_path)
    cfg = load_config(_write(tmp_path / "t.yaml", MINIMAL))
    layout = Layout(cfg, settings)
    for stage, products in PRODUCTS.items():
        for key in products:
            p = layout.product(stage, key)
            if key != "pipes":                          # a directory, never an input
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("x")
    for name in STAGES:
        got = upstream_products(name, layout)
        want = [layout.product(dep, key) for dep in get_stage(name).deps
                for key in sorted(PRODUCTS[dep]) if (dep, key) not in PLOT_KEYS and key != "pipes"]
        assert got == want, name
        assert not any(p.suffix == ".pdf" for p in got), name
    assert layout.product("linefit", "chain") in upstream_products("calib_lines", layout)


def test_freshness_ignores_inputs_that_are_no_longer_listed(tmp_path):
    # manifests written before PLOT_KEYS list upstream plots among their inputs
    data = _write(tmp_path / "chain.npz", "data")
    plot = _write(tmp_path / "corner.pdf", "plot")
    manifest = {"status": "ok", "config_hash": "h", "outputs": [],
                "inputs": [fingerprint(data), fingerprint(plot)]}
    assert freshness(manifest, "h", [str(data)]) == (True, "fresh")
    plot.write_text("redrawn")
    assert freshness(manifest, "h", [str(data)]) == (True, "fresh")
    data.write_text("changed")
    assert freshness(manifest, "h", [str(data)]) == (False, "input changed: chain.npz")


# ---- byte-stable PDFs ------------------------------------------------------------

def test_subprocess_env_pins_source_date_epoch(tmp_path):
    env = _settings(tmp_path).subprocess_env(base={"SOURCE_DATE_EPOCH": "12345"})
    assert env["SOURCE_DATE_EPOCH"] == "0"
    assert env["MPLBACKEND"] == "Agg"


def test_stage_pdfs_are_byte_stable(tmp_path):
    script = textwrap.dedent("""
        import sys
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        ax.plot([0, 1, 2], [1, 0, 2], label="line")
        ax.set_title("markhor")
        ax.legend()
        fig.savefig(sys.argv[1])
    """)
    settings = _settings(tmp_path)
    env = settings.subprocess_env(python=sys.executable)
    outs = []
    for i in range(2):
        out = tmp_path / "p{}.pdf".format(i)
        subprocess.check_call([sys.executable, "-c", script, str(out)], env=env)
        outs.append(out.read_bytes())
    assert outs[0] == outs[1]
    assert b"D:19700101000000Z" in outs[0]
