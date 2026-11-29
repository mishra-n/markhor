"""Per-target stage config keys and applicability (registry.config_keys / applicable), and how the
runner treats n/a stages and failed dependencies."""

import json
import sys
import textwrap

import pytest

from markhor import registry, runner
from markhor.config import ConfigError, Settings, load_config
from markhor.layout import Layout
from markhor.registry import STAGES, applicable, config_keys, get_stage

TARGET = """
    target: {name: T, ra: 10.0, dec: -20.0, z: 0.3}
    paths: {data_dir: /nonexistent-markhor-test}
    muse: {cube: cube.fits}
    segmap: {file: seg.fits}
    bands:
      - {key: g, image: g.fits, filter_curve: markhor:filters/decam_g.txt,
         flux_method: dn_over_exptime, mag_method: zeropoint, zp: 25.0}
"""
SLIT = """
    spectrum_source: slit
    slit: {file: /nonexistent-markhor-test/0154L1_spec1D/0154L1_3_J1.fits, format: spec1d, instrument: LDSS3}
    bagpipes: {use_spectrum: false}
"""
NONE = """
    spectrum_source: none
    bagpipes: {use_spectrum: false}
"""


def _cfg(tmp_path, extra=""):
    p = tmp_path / "T.yaml"
    p.write_text(textwrap.dedent(TARGET) + textwrap.dedent(extra))
    return load_config(p)


def _settings(tmp_path):
    return Settings({"envs": {"fitting": sys.executable, "bagpipes": sys.executable},
                     "output_root": str(tmp_path / "runs"), "read_only_roots": []}, tmp_path / "settings.yaml")


def test_muse_targets_hash_exactly_the_static_keys(tmp_path):
    cfg = _cfg(tmp_path)
    for name in STAGES:
        assert config_keys(name, cfg) == get_stage(name).config_keys
        assert applicable(name, cfg)


def test_slit_targets_hash_the_slit_sections(tmp_path):
    cfg = _cfg(tmp_path, SLIT)
    assert config_keys("spectrum", cfg) == get_stage("spectrum").config_keys + ["spectrum_source", "slit"]
    assert config_keys("sed_products", cfg)[-2:] == ["spectrum_source", "slit_calib"]
    assert config_keys("photometry", cfg) == get_stage("photometry").config_keys + ["spectrum_source"]
    assert all(applicable(n, cfg) for n in STAGES)
    # a slit setting changes the spectrum stage's hash, not photometry's
    other = _cfg(tmp_path, SLIT.replace("LDSS3", "IMACS_150l"))
    assert cfg.section_hash(config_keys("spectrum", cfg)) != other.section_hash(config_keys("spectrum", other))
    assert cfg.section_hash(config_keys("photometry", cfg)) == other.section_hash(config_keys("photometry", other))


def test_photometry_only_targets_skip_the_spectrum_stages(tmp_path):
    cfg = _cfg(tmp_path, NONE)
    na = [n for n in STAGES if not applicable(n, cfg)]
    assert na == ["spectrum", "linefit", "calib_lines", "sfr", "ism"]


def test_non_muse_targets_must_not_fit_a_spectrum(tmp_path):
    with pytest.raises(ConfigError) as err:
        _cfg(tmp_path, "spectrum_source: none\n")
    assert "bagpipes.use_spectrum: false" in str(err.value)
    with pytest.raises(ConfigError) as err:
        _cfg(tmp_path, "spectrum_source: slit\nbagpipes: {use_spectrum: false}\n")
    assert "needs slit.file" in str(err.value)
    with pytest.raises(ConfigError):
        _cfg(tmp_path, "spectrum_source: muse2\n")


def test_keep_going_blocks_everything_after_a_failure(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    settings = _settings(tmp_path)
    layout = Layout(cfg, settings)
    launched = []

    def launch(name, *a):
        launched.append(name)
        return 1 if name == "spectrum" else 0
    monkeypatch.setattr(runner, "_launch", launch)
    assert runner._run_stages(list(STAGES), cfg, settings, layout, False, False, True) == 1
    # linefit needs spectrum; sed_fit, calib_lines, ... need linefit, so only the photometry
    # branch and astrometry run
    assert launched == ["astrometry", "photometry", "spectrum"]
