"""Core: config, layout guard, registry, filters, lines, calib polynomial, no target literals."""

import re
import textwrap
from pathlib import Path

import numpy as np
import pytest

from markhor import filters, lines
from markhor.config import ConfigError, MARKHOR_ROOT, load_config, load_settings
from markhor.layout import Layout, LayoutError
from markhor.registry import STAGES, downstream_closure, upstream_closure
from markhor.sed.calib import calib_factor


def _write(tmp_path, text):
    p = tmp_path / "t.yaml"
    p.write_text(textwrap.dedent(text))
    return p


MINIMAL = """
    target: {name: T, ra: 10.0, dec: -20.0, z: 0.3}
    paths: {data_dir: /data}
    muse: {cube: cube.fits}
    segmap: {file: seg.fits}
    bands:
      - {key: g, image: g.fits, filter_curve: markhor:filters/decam_g.txt,
         flux_method: dn_over_exptime, mag_method: zeropoint, zp: 25.0}
      - {key: F814W_HST, image: f.fits, filter_curve: /abs/f814w.txt, space: true,
         flux_method: as_is, mag_method: photflam}
"""


def test_unknown_and_missing_keys_are_errors(tmp_path):
    bad = MINIMAL + "\n    spectrum: {anulus_kpc: [1, 2]}\n"
    with pytest.raises(ConfigError, match="unknown key 'spectrum.anulus_kpc'"):
        load_config(_write(tmp_path, bad))
    with pytest.raises(ConfigError, match="needs `zp`"):
        load_config(_write(tmp_path, MINIMAL.replace(", zp: 25.0", "")))
    with pytest.raises(ConfigError, match="not a band key"):
        load_config(_write(tmp_path, MINIMAL + "\n    astrometry: {reference: q}\n"))


def test_free_form_sections_accept_any_keys(tmp_path):
    extra = MINIMAL + "\n    bagpipes: {fit_instructions: {delayed: {age: [0.1, 10]}}}\n"
    cfg = load_config(_write(tmp_path, extra))
    assert "delayed" in cfg.bagpipes.fit_instructions
    assert "exponential" not in cfg.bagpipes.fit_instructions


def test_section_hash_tracks_only_listed_sections(tmp_path):
    a = load_config(_write(tmp_path, MINIMAL))
    b = load_config(_write(tmp_path, MINIMAL + "\n    figure: {stamp_size_kpc: 40}\n"))
    assert a.section_hash(["spectrum"]) == b.section_hash(["spectrum"])
    assert a.section_hash(["figure"]) != b.section_hash(["figure"])


def test_registry_is_a_dag_in_order():
    names = list(STAGES)
    for s in STAGES.values():
        for d in s.deps:
            assert names.index(d) < names.index(s.name)
    assert upstream_closure(["phot_correct"]) == ["astrometry", "photometry", "spectrum", "linefit", "phot_correct"]
    assert "figure" in downstream_closure(["spectrum"])


# ---- filters ----------------------------------------------------------------


# ---- lines -----------------------------------------------------------------

def test_air_vacuum_round_trip():
    w = np.array([3727.09, 4862.721, 5008.239, 6564.61, 9000.0])
    assert np.allclose(lines.air_to_vac(lines.vac_to_air(w)), w, atol=1e-3)
    assert abs(lines.vac_to_air(5008.239) - 5006.843) < 0.01     # [OIII] air wavelength


def test_bagpipes_model_frame():
    z = 0.5717
    w = np.linspace(4750.0, 9350.0, 4001)
    assert np.allclose(lines.model_to_vac(lines.vac_to_model(w, z), z), w, atol=1e-6, rtol=0)
    # bagpipes' grids are air (BC03-MILES Halpha absorption at 6562.80): x (1 + z) lands on
    # the observed vacuum Halpha
    assert abs(lines.model_to_vac(6562.80 * (1 + z), z) - 6564.61 * (1 + z)) < 0.05
    assert lines.vac_to_model(6564.61 * (1 + z), z) < 6564.61 * (1 + z) - 2.5


def test_sky_lines_are_air_and_follow_the_medium():
    sky = [5577.34, 6300.30]
    assert lines.sky_in_medium(sky, "air") == sky
    assert np.allclose(lines.sky_in_medium(sky, "vacuum"), lines.air_to_vac(np.array(sky)))
    assert lines.sky_in_medium(None, "vacuum") == []
    # Hgamma at z = 0.2836 sits on the vacuum [OI] 5578.9 sky line, 1.6 A from its air value
    z = 5578.89 / 4341.68 - 1.0
    wave, flux, err = _flat_spectrum()
    kw = dict(candidates=["Hgamma"], sky_half_width=1.0)
    assert lines.select_lines(wave, flux, err, z, "vacuum", sky_lines=lines.sky_in_medium(sky, "vacuum"),
                              **kw)[0] == []
    assert lines.select_lines(wave, flux, err, z, "vacuum", sky_lines=sky, **kw)[0] == ["Hgamma"]


def _flat_spectrum(lo=4750.0, hi=9350.0, notch=None):
    wave = np.arange(lo, hi, 1.25)
    flux = np.ones_like(wave)
    if notch:
        flux[(wave >= notch[0]) & (wave <= notch[1])] = 0.0
    return wave, flux, np.full_like(wave, 0.1)


def test_auto_selection_at_z_0p57():
    notch = [5804.6, 5965.9]
    wave, flux, err = _flat_spectrum(notch=notch)
    fit, dropped = lines.select_lines(
        wave, flux, err, 0.5717, "air",
        candidates=["OII_3727", "OII_3729", "NeIII_3869", "Hdelta", "Hgamma", "Hbeta",
                    "OIII_4960", "OIII_5008", "Halpha"],
        notch=notch, sky_lines=[5577.34, 6300.30, 6830.0, 7914.0], sky_half_width=10.0)
    assert fit == ["NeIII_3869", "Hdelta", "Hbeta", "OIII_4960", "OIII_5008"]
    assert "notch" in dropped["OII_3727"] and "sky" in dropped["Hgamma"]
    assert "outside" in dropped["Halpha"]


def test_auto_selection_keeps_halpha_at_low_z():
    wave, flux, err = _flat_spectrum()
    fit, _ = lines.select_lines(wave, flux, err, 0.35, "air",
                                candidates=["Hbeta", "OIII_5008", "Halpha", "NII_6585"])
    assert "Halpha" in fit and "NII_6585" in fit


def test_emission_mask_covers_oii():
    wave = np.arange(5800.0, 5900.0, 1.25)
    m = lines.emission_mask(wave, 0.5717, "vacuum", half_width=12.0, names=["OII_3727"])
    assert m[np.argmin(np.abs(wave - 3727.09 * 1.5717))]


# ---- calibration polynomial ------------------------------------------------

def test_calib_factor_matches_bagpipes_convention():
    from numpy.polynomial.chebyshev import chebval
    spec_wave = np.linspace(4750.0, 9000.0, 101)
    coefs = np.array([[1.05, -0.08], [0.95, 0.02, 0.01]], dtype=object)
    for c in coefs:
        c = np.asarray(c, dtype=float)
        # bagpipes fitting/calibration.py: x = 2(x - (x0 + (x1 - x0)/2)) / (x1 - x0)
        x = 2.0 * (spec_wave - (spec_wave[0] + (spec_wave[-1] - spec_wave[0]) / 2.0)) / (
            spec_wave[-1] - spec_wave[0])
        want = chebval(x, c)
        got = calib_factor(c, [spec_wave[0], spec_wave[-1]], spec_wave)[0]
        assert np.allclose(got, want)


def test_calib_factor_in_bagpipes_frame():
    # bagpipes fitted on model-frame wavelengths; calib_factor takes vacuum ones and moves them
    z = 0.5717
    model_wave = np.linspace(4750.0, 9000.0, 101)
    vac = lines.model_to_vac(model_wave, z)
    c = np.array([1.05, -0.08, 0.02])
    want = calib_factor(c, [model_wave[0], model_wave[-1]], model_wave)
    got = calib_factor(c, [model_wave[0], model_wave[-1]], vac, frame="air_rest", z=z)
    assert np.max(np.abs(got - want)) < 1e-9
    with pytest.raises(ValueError, match="frame"):
        calib_factor(c, [model_wave[0], model_wave[-1]], vac, frame="helio", z=z)


# ---- no target-specific literals in the package ------------------------------
