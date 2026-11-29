"""sed_fit / sed_products: data preparation, bagpipes plumbing, posterior reductions.

Tests that need bagpipes skip where it is not installed; the numpy-only ones run anywhere.
"""

import ast
import json
import shutil
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pytest

from markhor import filters, lines
from markhor.config import MARKHOR_ROOT, load_config, load_settings
from markhor.context import Context
from markhor.layout import Layout
from markhor.sed import fit as sedfit
from markhor.sed import products as prod
from markhor.sed.calib import calib_factor, load_calib


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# fit instructions
# ---------------------------------------------------------------------------


def test_calib_order_and_tuplify():
    c = sedfit.calib_instructions({"order": 3, "c0": [-3, 3], "c0_mu": 1, "c0_sigma": 8,
                                   "cn": [-10, 10], "cn_mu": 0, "cn_sigma": 8})
    assert [k for k in c if k.isdigit()] == ["0", "1", "2", "3"]
    assert c["3_prior_sigma"] == 8.0 and c["2"] == (-10.0, 10.0)
    t = sedfit.tuplify({"a": [1, 2], "b": {"edges": [0.0, 10.0, 100.0]}, "c": "x", "d": [True, False]})
    assert t == {"a": (1, 2), "b": {"edges": [0.0, 10.0, 100.0]}, "c": "x", "d": [True, False]}
    assert sedfit.same_instructions({"a": (0.0, 2)}, {"a": [0, 2.0]})
    assert not sedfit.same_instructions({"a": (0.0, 2)}, {"a": (0.0, 3)})


# ---------------------------------------------------------------------------
# photometry and spectrum
# ---------------------------------------------------------------------------


def test_data_digest_detects_changes():
    a = np.arange(12.0).reshape(4, 3)
    p = np.ones((6, 2))
    d = sedfit.data_sha1(a, p)
    assert d == sedfit.data_sha1(a.copy(), p.copy())
    b = a.copy()
    b[2, 1] += 1e-12
    assert d != sedfit.data_sha1(b, p) and d != sedfit.data_sha1(None, p)
    with pytest.raises(RuntimeError, match="data_sha1"):
        sedfit.check_data({"data_sha1": d, "inputs": {}, "filter_curves": [],
                           "photometry_csv": "/nonexistent"}, b, p)


# ---------------------------------------------------------------------------
# flux-space photometry (bagpipes.photometry: flux)
# ---------------------------------------------------------------------------


def test_validate_photometry_allow_nonpositive():
    phot = np.array([[1e-19, 1e-20], [-2e-20, 1e-20]])
    with pytest.raises(ValueError, match="Non-positive flux values"):
        sedfit.validate_photometry(phot, ["a.txt", "b.txt"])
    with pytest.warns(UserWarning, match=r"b \(S/N -2\.00\)"):
        sedfit.validate_photometry(phot, ["a.txt", "b.txt"], allow_nonpositive=True, names=["a", "b"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sedfit.validate_photometry(phot[:1], ["a.txt"], allow_nonpositive=True)     # S/N 10
    with pytest.raises(ValueError, match="Non-positive flux errors"):
        sedfit.validate_photometry(np.array([[1e-19, 0.0]]), ["a"], allow_nonpositive=True)
    with pytest.raises(ValueError, match="Non-finite"):
        sedfit.validate_photometry(np.array([[np.inf, 1e-20]]), ["a"], allow_nonpositive=True)
    assert sedfit.photometry_mode(None) == "mag" and sedfit.photometry_mode(" Flux") == "flux"
    with pytest.raises(ValueError):
        sedfit.photometry_mode("fluxes")


def test_sed_panel_draws_low_snr_photometry_as_upper_limits():
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.markers as mmarkers
    import matplotlib.pyplot as plt
    from markhor.plots import sed as psed
    wave = np.linspace(3800.0, 25000.0, 500)
    x = np.array([4800.0, 6200.0, 7600.0, 16500.0])
    y = np.array([2e-18, 1.8e-18, 1.2e-18, -0.6e-18])
    err = np.array([0.1e-18, 0.1e-18, 0.7e-18, 0.3e-18])          # S/N 20, 18, 1.7, -2
    d = {"model_wave": wave, "model_flux": np.full(wave.size, 1.5e-18), "phot_x": x,
         "phot_y": y, "phot_err": err, "phot_idx": np.arange(4),
         "model_at_phot": np.full(4, 1.5e-18)}
    is_limit, ul = psed.photometry_limits(d)
    assert list(is_limit) == [False, False, True, True]
    np.testing.assert_allclose(ul, [2e-18, 1.8e-18, 1.2e-18 + 1.4e-18, 0.6e-18], rtol=1e-12)
    assert list(psed.photometry_limits(dict(d, phot_snr=np.array([1.0, 5, 5, 5])))[0]) == \
        [True, False, False, False]
    def drawn(d):
        fig, ax = plt.subplots()
        psed.draw_sed_panel(ax, d, xlim=(3800.0, 20000.0))
        limits, heads, points = {}, {}, {}
        for c in ax.containers:
            data_line, caps = c.lines[0], c.lines[1]
            if data_line is None:
                continue
            xs = tuple(np.atleast_1d(data_line.get_xdata()))
            carets = [cap for cap in caps if cap.get_marker() == mmarkers.CARETDOWNBASE]
            if carets:
                limits[xs] = np.atleast_1d(data_line.get_ydata())
                heads[xs] = np.atleast_1d(carets[0].get_ydata())
            elif data_line.get_marker() == "o" and len(xs) == 1:
                points[xs] = np.atleast_1d(data_line.get_ydata())
        ylim = ax.get_ylim()
        plt.close(fig)
        return limits, heads, points, ylim

    limits, heads, points, ylim = drawn(d)
    assert set(limits) == {(7600.0,), (16500.0,)}
    assert np.isclose(limits[(16500.0,)][0], 0.6) and np.isclose(limits[(7600.0,)][0], 2.6)
    assert (4800.0,) in points and (16500.0,) not in points      # no point at the negative flux
    assert ylim[0] >= 0.0                                        # the axis is not stretched below 0
    assert all(ylim[0] < heads[k][0] < limits[k][0] for k in limits)
    # a limit just above the bottom of the panel keeps its arrow head inside it
    limits, heads, _, ylim = drawn(dict(d, phot_err=np.array([0.1e-18, 0.1e-18, 0.7e-18, 0.04e-18])))
    assert np.isclose(limits[(16500.0,)][0], 0.08)
    assert all(ylim[0] < heads[k][0] < limits[k][0] for k in limits)


# ---------------------------------------------------------------------------
# posterior reductions
# ---------------------------------------------------------------------------

def test_bin_spectrum_matches_definition():
    wave = np.concatenate([np.arange(5000.0, 5300.0), np.arange(5600.0, 5900.0)])
    flux = np.linspace(1.0, 2.0, wave.size)
    err = np.where(wave < 5300, 0.1, 0.2)
    flux[(wave > 5620) & (wave < 5680)] = np.nan
    bw, bf, be = prod.bin_spectrum(wave, flux, err, 300.0)
    assert np.allclose(bw, [5150.0, 5450.0, 5750.0])              # nominal centres
    assert np.isclose(bf[0], flux[:300].mean()) and np.isclose(be[0], 0.1 / np.sqrt(300))
    assert np.isnan(bf[1]) and np.isnan(be[1])                     # empty bin
    good = (wave >= 5600) & np.isfinite(flux)
    assert np.isclose(bf[2], flux[good].mean()) and np.isclose(be[2], 0.2 / np.sqrt(good.sum()))


def test_mean_sfr_is_bagpipes_definition():
    bagpipes = pytest.importorskip("bagpipes")
    from bagpipes.models.star_formation_history import star_formation_history
    comps = {"redshift": 0.3, "exponential": {"age": 2.0, "tau": 0.5, "massformed": 9.0,
                                              "metallicity": 0.5}}
    sfh = star_formation_history(comps)
    got = prod.mean_sfr(sfh.sfh, sfh.ages, sfh.age_widths, bagpipes.config.sfr_timescale)
    assert np.isclose(got[0], sfh.sfr, rtol=1e-12)
    # SFR declines with cosmic time, so the last 10 Myr average sits below the 100 Myr one
    assert prod.mean_sfr(sfh.sfh, sfh.ages, sfh.age_widths, 1e7)[0] < got[0]


def test_bolometric_luminosity_inverts_the_flux_scaling():
    wave = np.linspace(1.0, 1e5, 1001)
    lum_lambda = np.full(wave.size, 2.0)                       # erg/s/A
    lum_flux, z = 4 * np.pi * (1e27) ** 2, 0.5
    flux = lum_lambda / (lum_flux * (1 + z))
    assert np.isclose(prod.bolometric_luminosity(flux[None, :], wave, lum_flux, z)[0], 2.0 * (1e5 - 1.0))
    with pytest.raises(ValueError):
        prod.bolometric_luminosity(flux, wave, 1.0, 0.0)


def test_percentiles_and_best_index():
    p = prod.percentiles(np.array([np.nan] + list(range(101))))
    assert p == {"p16": 16.0, "p50": 50.0, "p84": 84.0}
    assert prod.percentiles([np.nan]) is None and prod.percentiles(None) is None
    assert prod.best_index({"chisq_phot": np.array([3.0, np.nan, 1.0, 2.0])}) == 2


# ---------------------------------------------------------------------------
# bagpipes plumbing
# ---------------------------------------------------------------------------

def test_fit_sampler_needs_the_multinest_library(monkeypatch):
    """pymultinest imports without the MultiNest library (pip installs it with bagpipes); the fit
    must then go to nautilus instead of failing at pymultinest's first call."""
    import sys
    import types
    pytest.importorskip("bagpipes")
    module = sys.modules["bagpipes.fitting.fit"]
    monkeypatch.setattr(module, "multinest_available", True, raising=False)
    monkeypatch.setattr(module, "nautilus_available", True, raising=False)
    monkeypatch.setitem(sys.modules, "pymultinest.run", types.SimpleNamespace(lib=object()))
    assert not sedfit.multinest_usable() and sedfit.fit_sampler() == "nautilus"
    monkeypatch.setitem(sys.modules, "pymultinest.run",
                        types.SimpleNamespace(lib=types.SimpleNamespace(run=lambda *a: None)))
    assert sedfit.multinest_usable() and sedfit.fit_sampler() == "multinest"
    monkeypatch.setattr(module, "multinest_available", False, raising=False)
    assert sedfit.fit_sampler() == "nautilus"
    monkeypatch.setattr(module, "nautilus_available", False, raising=False)
    with pytest.raises(RuntimeError):
        sedfit.fit_sampler()


def test_seeded_multinest_patch_is_scoped():
    import sys
    pytest.importorskip("bagpipes")
    module = sys.modules["bagpipes.fitting.fit"]
    # the seed goes to whichever sampler the fit will use
    multinest = sedfit.fit_sampler() == "multinest"
    name = "pmn" if multinest else "Sampler"
    before = getattr(module, name)
    with sedfit.seeded_multinest(7):
        call = module.pmn.run if multinest else module.Sampler
        assert call.keywords == {"seed": 7}
        assert call.func is (before.run if multinest else before)
    assert getattr(module, name) is before


def test_bagpipes_workdir_scopes_cwd(tmp_path):
    pytest.importorskip("bagpipes")
    import os
    import sys
    cwd = os.getcwd()
    with sedfit.bagpipes_workdir(tmp_path / "stage") as d:
        assert os.getcwd() == str(d) and sys.modules["bagpipes.utils"].working_dir == str(d)
        assert (d / "pipes" / "posterior").is_dir()
    assert os.getcwd() == cwd and sys.modules["bagpipes.utils"].working_dir != str(d)
    with pytest.raises(IOError):
        with sedfit.bagpipes_workdir(tmp_path / "missing", create=False):
            pass


def test_the_panel_model_is_binned_like_the_data():
    rng = np.random.default_rng(2)
    wave = np.arange(4750.0, 9350.0, 1.25)
    flux = rng.normal(1.0, 0.1, wave.size)
    err = np.where(np.arange(wave.size) % 7, 0.1, 0.2)
    flux[300:340] = np.nan                                            # a masked stretch
    B = prod.bin_weights(wave, flux, err, 300.0)
    bw, bf, be = prod.bin_spectrum(wave, flux, err, 300.0)
    assert B.shape == (len(bw), wave.size)
    assert np.allclose(B.dot(np.nan_to_num(flux)), bf)                 # the data's own means
    assert np.allclose(np.nansum(B, axis=1), 1.0)
    grid = np.linspace(4000.0, 10000.0, 4001)
    rows = rng.normal(size=(4, grid.size))
    K = prod.interp_bin_matrix(grid, wave, B)
    assert np.allclose(rows.dot(K), [B.dot(np.interp(wave, grid, r)) for r in rows])
    # a narrow absorption line at a bin centre no longer drags the binned model down
    model = 1.0 - 0.5 * np.exp(-0.5 * ((grid - bw[3]) / 3.0) ** 2)
    assert np.interp(bw[3], grid, model) == pytest.approx(0.5, abs=0.01)
    assert B.dot(np.interp(wave, grid, model))[3] > 0.97
