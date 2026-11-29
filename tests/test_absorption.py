"""markhor.sed.absorption: the emission-line flux linefit misses under the stellar continuum."""

import json

import numpy as np
import pytest

from markhor import lines as L
from markhor.linefit.model import LineModel, build_spec
from markhor.sed import absorption as A

Z = 0.3
FIT = ["Hbeta", "OIII_4960", "OIII_5008"]


def _model():
    spec = build_spec(FIT, Z, "air", "muse_udf", 50.0, True, [10.0, 500.0], 0.002, 1e-17)
    theta = np.array([60.0 if k == "sigma_v" else (1e-18 if k.endswith("_level") else 0.0)
                      for k in spec["labels"]])
    return spec, LineModel(spec), theta


def _stellar(wave_vac):
    """A sloped continuum with a 15 A-wide Hbeta absorption trough (EW ~ 11 A observed)."""
    hb = L.observed_wavelength("Hbeta", Z, "vacuum")
    cont = 2e-18 * (1.0 + 1e-4 * (wave_vac - 6000.0))
    return cont * (1.0 - 0.3 * np.exp(-0.5 * ((wave_vac - hb) / 15.0) ** 2))


def test_the_missed_flux_restores_the_true_line_flux():
    spec, lm, theta = _model()
    wave = np.arange(4750.0, 9350.0, 1.25)                          # MUSE-like grid, air
    err = np.full(wave.shape, 2e-20)
    grid = np.arange(4700.0, 9400.0, 0.05)                          # the "bagpipes" model, vacuum
    stellar = _stellar(grid)
    # the data: stellar continuum plus the emission lines of known flux
    true = theta.copy()
    for name, f in (("flux_Hbeta", 3e-17), ("flux_OIII_5008", 9e-17)):
        true[lm.index[name]] = f
    data = _stellar(np.asarray(L.air_to_vac(wave))) + lm.lines_only(true, wave)
    out = A.missed_flux(lm, theta, wave, data, err, grid, stellar[None, :], "air")
    # linefit's least-squares fit of the data (same design, same pixels)
    pix = A.fit_pixels(lm, wave, data, err, None, [], 0.0)
    D, flux_labels, cont_labels = A.design_matrix(lm, theta, wave, pix)
    x = np.linalg.lstsq(D / err[pix][:, None], data[pix] / err[pix], rcond=None)[0]
    measured = dict(zip(cont_labels + flux_labels, x))
    hb = lm.lines.index("Hbeta")
    assert measured["flux_Hbeta"] < 3e-17 * 0.97                     # the trough hides a few per cent
    assert measured["flux_Hbeta"] + out["flux_missed"][0, hb] == pytest.approx(3e-17, rel=1e-4)
    o3 = lm.lines.index("OIII_5008")
    assert abs(out["flux_missed"][0, o3]) < 1e-3 * 9e-17          # no trough there
    ew = out["ew_obs"][0, hb]
    assert 0.0 < ew < 11.0                                          # part of the trough only
    assert out["n_pix"] == pix.sum()


def test_samples_are_rows_and_scale_linearly():
    spec, lm, theta = _model()
    wave = np.arange(4750.0, 9350.0, 1.25)
    err = np.full(wave.shape, 2e-20)
    grid = np.arange(4700.0, 9400.0, 0.05)
    rows = np.vstack([_stellar(grid), 2.0 * _stellar(grid), np.zeros(grid.size)])
    out = A.missed_flux(lm, theta, wave, np.ones(wave.size), err, grid, rows, "air")
    hb = lm.lines.index("Hbeta")
    assert out["flux_missed"].shape == (3, len(lm.lines))
    assert out["flux_missed"][1, hb] == pytest.approx(2.0 * out["flux_missed"][0, hb])
    assert out["flux_missed"][2, hb] == 0.0
    assert out["ew_obs"][1, hb] == pytest.approx(out["ew_obs"][0, hb])


def test_from_chain_uses_the_chain_sky_lines_and_flags_balmer_lines():
    spec, lm, theta = _model()
    wave = np.arange(4750.0, 9350.0, 1.25)
    err = np.full(wave.shape, 2e-20)
    grid = np.arange(4700.0, 9400.0, 0.05)
    sky = L.observed_wavelength("Hbeta", Z, "air") + 30.0          # a sky line inside the window
    chain = {"samples": np.tile(theta, (4, 1)), "model_json": np.array(json.dumps(spec)),
             "medium": np.array("air"),
             "config_json": np.array(json.dumps({"sky_lines": [sky], "sky_half_width": 10.0}))}
    with_sky = A.from_chain(chain, (wave, np.ones(wave.size), err), grid, _stellar(grid)[None, :])
    chain["config_json"] = np.array("{}")
    without = A.from_chain(chain, (wave, np.ones(wave.size), err), grid, _stellar(grid)[None, :])
    assert with_sky["n_pix"] == without["n_pix"] - 16               # 20 A of 1.25 A pixels
    assert with_sky["lines"] == lm.lines
    assert list(with_sky["balmer"]) == [n == "Hbeta" for n in lm.lines]


def test_the_model_must_cover_the_windows():
    spec, lm, theta = _model()
    wave = np.arange(4750.0, 9350.0, 1.25)
    grid = np.arange(7000.0, 9400.0, 0.5)
    with pytest.raises(ValueError, match="does not cover"):
        A.missed_flux(lm, theta, wave, np.ones(wave.size), np.ones(wave.size), grid,
                      np.ones((1, grid.size)), "air")
