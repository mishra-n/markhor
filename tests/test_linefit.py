"""Tests of markhor.linefit (model, fitter, products) and the linefit stage."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from astropy.io import fits
from scipy.ndimage import convolve1d

from markhor import lines as L
from markhor.config import Config, Settings, load_config
from markhor.context import Context
from markhor.layout import Layout
from markhor.linefit import outputs
from markhor.linefit.fitter import fit_mask, fit_spectrum
from markhor.linefit.model import (PROFILE, LineModel, build_spec, convolve_per_window, evaluate,
                                   pixel_integrated_lines)

Z = 0.3
C_KMS = L.C_KMS


def spec_for(lines, z=Z, medium="air", tie=True, hw=50.0, fs=1e-17, profile=PROFILE):
    return build_spec(lines, z, medium, "muse_udf", hw, tie, [10.0, 500.0], 0.002, fs, profile=profile)


def theta_for(model, cont=1e-18, slope=0.0, sigma=60.0, flux=None, dz=0.0, ratio=None):
    t = np.zeros(model.ndim)
    for i, lab in enumerate(model.labels):
        if lab.endswith("_level"):
            t[i] = cont
        elif lab.endswith("_slope"):
            t[i] = slope
        elif lab.startswith("sigma_v"):
            t[i] = sigma
        elif lab.startswith("flux_"):
            t[i] = (flux or {}).get(lab[5:], 1e-17)
        elif lab.startswith("ratio_"):
            t[i] = ratio if ratio is not None else 1.0
        elif lab == "dz":
            t[i] = dz
    return t


# ---------------------------------------------------------------------------
# parameterisation
# ---------------------------------------------------------------------------

def test_spec_at_z_0p57():
    lines = ["NeIII_3869", "Hdelta", "Hbeta", "OIII_4960", "OIII_5008"]
    spec = spec_for(lines, z=0.5717)
    assert spec["labels"] == [
        "cont_NeIII_slope", "cont_NeIII_level", "cont_Hdelta_slope", "cont_Hdelta_level",
        "cont_Hbeta_slope", "cont_Hbeta_level", "cont_OIII_slope", "cont_OIII_level",
        "sigma_v", "flux_NeIII_3869", "flux_Hdelta", "flux_Hbeta", "flux_OIII_5008", "dz"]
    assert spec["tied"] == {"OIII_4960": ["OIII_5008", 2.98]}
    b = dict(zip(spec["labels"], spec["bounds"]))
    assert b["sigma_v"] == [10.0, 500.0] and b["dz"] == [-0.002, 0.002]
    np.testing.assert_allclose(b["flux_Hbeta"], [0.0, 1e-14], rtol=1e-12)
    np.testing.assert_allclose(b["cont_OIII_level"], [-1e-16, 1e-16], rtol=1e-12)
    oiii = spec["windows"][-1]
    lo = L.observed_wavelength("OIII_4960", 0.5717, "air") - 50.0
    hi = L.observed_wavelength("OIII_5008", 0.5717, "air") + 50.0
    assert np.isclose(oiii["lo"], lo) and np.isclose(oiii["hi"], hi)
    m = LineModel(spec)
    t = theta_for(m, flux={"OIII_5008": 3e-17})
    f = dict(zip(m.lines, m.line_fluxes(t)))
    assert np.isclose(f["OIII_4960"], 3e-17 / 2.98)


def test_spec_untied_widths_free_ratio_and_merged_windows():
    spec = spec_for(["OII_3727", "OII_3729", "NeIII_3869", "Hzeta", "Hbeta"], tie=False)
    labels = spec["labels"]
    assert "ratio_OII_3729_OII_3727" in labels and "flux_OII_3729" not in labels
    assert dict(zip(labels, spec["bounds"]))["ratio_OII_3729_OII_3727"] == [0.35, 1.5]
    assert {"sigma_v_OII", "sigma_v_NeIII", "sigma_v_Hzeta", "sigma_v_Hbeta"} <= set(labels)
    names = [w["name"] for w in spec["windows"]]
    assert names == ["OII", "NeIII+Hzeta", "Hbeta"]            # 3869/3890 windows overlap
    m = LineModel(spec)
    t = theta_for(m, flux={"OII_3727": 2e-17}, ratio=1.3)
    f = dict(zip(m.lines, m.line_fluxes(t)))
    assert np.isclose(f["OII_3729"], 1.3 * 2e-17)
    s = dict(zip(m.lines, m.line_sigmas(t)))
    assert s["OII_3727"] == s["OII_3729"] == 60.0


def test_line_centres_use_vacuum_rest_and_medium():
    for medium in ("air", "vacuum"):
        m = LineModel(spec_for(["Hbeta", "OIII_5008"], medium=medium))
        t = theta_for(m, dz=3e-4)
        for n, c in zip(m.lines, m.line_centres(t)):
            assert np.isclose(c, L.observed_wavelength(n, Z + 3e-4, medium), rtol=1e-12)


# ---------------------------------------------------------------------------
# the model against an independent point-sample-and-convolve implementation
# ---------------------------------------------------------------------------

def legacy_lines(wave, fluxes, sigma_v, centres, lsf_sigma):
    """fitting.py get_emission_model + models.py convolve_model_per_window, transcribed."""
    model = np.zeros_like(wave)
    for f, c in zip(fluxes, centres):
        sw = max(sigma_v / C_KMS * c, 1e-6)
        amp = f / (sw * np.sqrt(2 * np.pi))
        m = np.abs(wave - c) < 5 * sw
        model[m] += amp * np.exp(-0.5 * ((wave[m] - c) / sw) ** 2)
    tot = np.zeros_like(model)
    n = np.zeros(len(wave))
    for c in centres:
        win = (wave >= c - 24.0) & (wave <= c + 24.0)
        ww = wave[win]
        sp = lsf_sigma(c) / np.median(np.diff(ww))
        k = int(np.ceil(4 * sp))
        x = np.arange(-k, k + 1)
        ker = np.exp(-0.5 * (x / sp) ** 2)
        conv = convolve1d(model[win], ker / ker.sum(), mode="reflect")
        core = (wave >= c - 20.0) & (wave <= c + 20.0)
        tot[core] += conv[(ww >= c - 20.0) & (ww <= c + 20.0)]
        n[core] += 1
    out = model.copy()
    out[n > 0] = tot[n > 0] / n[n > 0]
    return out


@pytest.mark.parametrize("step", [1.25, 0.125])
def test_lines_match_legacy_implementation(step):
    # a spec without ``profile`` (chains from before the pixel-integrated profile) rebuilds the
    # legacy point-sampled + numerically convolved lines exactly
    m = LineModel(spec_for(["Hbeta", "OIII_4960", "OIII_5008"], medium="vacuum", profile=None))
    assert "profile" not in m.spec
    t = theta_for(m, sigma=45.0, flux={"Hbeta": 2.5e-17, "OIII_5008": 1e-16}, dz=-2e-4)
    wave = np.arange(6000.0, 6700.0, step)
    fluxes = m.line_fluxes(t)
    centres = [L.rest_wavelength(n) * (1 + Z - 2e-4) for n in m.lines]    # reference placement
    ref = legacy_lines(wave, fluxes, 45.0, centres, L.lsf_sigma)
    np.testing.assert_allclose(m.lines_only(t, wave), ref, rtol=1e-9, atol=1e-12 * ref.max())


def test_convolution_matches_scipy_reflect_near_edges():
    wave = np.arange(5000.0, 5060.0, 1.25)
    model = np.random.RandomState(1).rand(wave.size)
    out = convolve_per_window(wave, model, [5004.0, 5040.0])     # windows clipped by the edges
    lo, hi = np.searchsorted(wave, [5004.0 - 24, 5004.0 + 24], side="left")
    hi = np.searchsorted(wave, 5004.0 + 24, side="right")
    sp = float(L.lsf_sigma(5004.0)) / 1.25
    k = int(np.ceil(4 * sp))
    ker = np.exp(-0.5 * (np.arange(-k, k + 1) / sp) ** 2)
    ref = convolve1d(model[lo:hi], ker / ker.sum(), mode="reflect")
    only_first = (wave <= 5004.0 + 20) & (wave < 5040.0 - 20)
    np.testing.assert_allclose(out[lo:hi][only_first[lo:hi]], ref[only_first[lo:hi]], rtol=1e-12)


def test_line_flux_is_conserved():
    m = LineModel(spec_for(["Hbeta", "OIII_4960", "OIII_5008"]))
    t = theta_for(m, sigma=80.0, flux={"Hbeta": 2e-17, "OIII_5008": 6e-17})
    wave = np.arange(6200.0, 6600.0, 0.05)
    total = np.trapz(m.lines_only(t, wave), wave)
    assert np.isclose(total, 2e-17 + 6e-17 * (1 + 1 / 2.98), rtol=1e-4)


@pytest.mark.parametrize("sigma_v", [10.0, 15.0, 20.0, 30.0, 50.0, 200.0])
def test_pixel_integrated_profile_conserves_flux_at_any_phase(sigma_v):
    wave = 6000.0 + 1.25 * np.arange(400)
    for phase in np.linspace(0.0, 1.0, 11):
        c = 6250.0 + 1.25 * phase
        m = pixel_integrated_lines(wave, [3e-17], [sigma_v], [c])
        assert np.sum(m * 1.25) == pytest.approx(3e-17, rel=1e-6)


def test_pixel_integrated_profile_on_finer_grids_and_against_legacy():
    wave = 6000.0 + 1.25 * np.arange(400)
    fine = 6000.0 + 0.125 * np.arange(4000)
    for sv in (15.0, 60.0):
        coarse = np.sum(pixel_integrated_lines(wave, [1.0], [sv], [6250.4]) * 1.25)
        finer = np.sum(pixel_integrated_lines(fine, [1.0], [sv], [6250.4]) * 0.125)
        assert coarse == pytest.approx(finer, rel=1e-6) == pytest.approx(1.0, rel=1e-6)
    # broad lines: same profile as the point-sample + convolution reference
    new = LineModel(spec_for(["Hbeta", "OIII_5008"], medium="vacuum"))
    old = LineModel(spec_for(["Hbeta", "OIII_5008"], medium="vacuum", profile=None))
    t = theta_for(new, sigma=60.0, flux={"Hbeta": 2e-17, "OIII_5008": 6e-17})
    lo = L.observed_wavelength("Hbeta", Z, "vacuum") - 60.0
    w = lo + 1.25 * np.arange(int((L.observed_wavelength("OIII_5008", Z, "vacuum") + 60.0 - lo) / 1.25))
    a, b = new.lines_only(t, w), old.lines_only(t, w)
    assert a.sum() > 0
    assert abs(a.sum() / b.sum() - 1) < 0.005
    # point sampling skips the pixel's own boxcar (Δλ²/12), a few per cent of the peak here
    assert np.max(np.abs(a - b)) < 0.03 * a.max()


def test_narrow_line_flux_recovered_at_half_pixel_offset():
    # a 15 km/s line half-way between two pixels: the point-sampled profile misreads its flux, the
    # pixel-integrated one does not
    spec = spec_for(["Hbeta"], medium="vacuum")
    new = LineModel(spec)
    old = LineModel(spec_for(["Hbeta"], medium="vacuum", profile=None))
    lam = L.observed_wavelength("Hbeta", Z, "vacuum")
    wave = np.round(lam / 1.25) * 1.25 + 0.625 + 1.25 * np.arange(-60, 61)   # line at a pixel edge
    t = theta_for(new, cont=0.0, sigma=15.0, flux={"Hbeta": 1e-16})
    data = new.lines_only(t, wave)
    for m, ok in ((new, True), (old, False)):
        A = m.lines_only(t, wave) / 1e-16                   # unit-flux profile at the true centre
        f = np.sum(A * data) / np.sum(A * A)                # least-squares flux
        assert (abs(f / 1e-16 - 1) < 1e-6) == ok


def test_model_nan_outside_windows_and_unsorted_input():
    m = LineModel(spec_for(["Hbeta"]))
    t = theta_for(m, cont=2e-18, slope=1e-21)
    w = m.windows[0]
    wave = np.array([w["lo"] - 1.0, w["ref"], w["hi"] + 1.0])
    model, cont = m(t, wave)
    assert np.isnan(model[0]) and np.isnan(model[2]) and np.isclose(cont[1], 2e-18)
    grid = np.arange(w["lo"], w["hi"], 1.25)
    order = np.random.RandomState(0).permutation(grid.size)
    a, _ = m(t, grid)
    b, _ = m(t, grid[order])
    np.testing.assert_allclose(b, a[order], rtol=1e-14)


# ---------------------------------------------------------------------------
# fitting a synthetic spectrum
# ---------------------------------------------------------------------------

TRUTH = {"Hbeta": 3e-17, "OIII_5008": 9e-17, "sigma_v": 55.0, "dz": 1.5e-4, "cont": 8e-19,
         "slope": 2e-22}
LINES = ["Hbeta", "OIII_4960", "OIII_5008"]


def synthetic_spectrum(seed=3, noise=4e-19, z=Z):
    """Linear continuum plus Gaussian lines of width sqrt(sigma_int^2 + sigma_LSF^2),
    integrated analytically over each 1.25 A pixel (air wavelengths)."""
    from scipy.special import erf

    wave = np.arange(4750.0, 9350.0, 1.25)
    flux = TRUTH["cont"] + TRUTH["slope"] * (wave - 6400.0)
    for name, f in (("Hbeta", TRUTH["Hbeta"]), ("OIII_5008", TRUTH["OIII_5008"]),
                    ("OIII_4960", TRUTH["OIII_5008"] / 2.98)):
        c = L.observed_wavelength(name, z + TRUTH["dz"], "air")
        s = np.hypot(TRUTH["sigma_v"] / C_KMS * c, L.lsf_sigma(c))
        e = lambda x: erf((x - c) / (np.sqrt(2) * s))
        flux = flux + f * 0.5 * (e(wave + 0.625) - e(wave - 0.625)) / 1.25
    err = np.full(wave.size, noise)
    flux = flux + np.random.RandomState(seed).normal(0.0, noise, wave.size)
    return wave, flux, err


def make_cfg(tmp_path, name="SYNL", **lines):
    target = {
        "target": {"name": name, "ra": 150.0, "dec": 2.0, "z": Z},
        "paths": {"data_dir": str(tmp_path)},
        "muse": {"cube": "cube.fits", "wave_medium": "air", "notch": [5800.0, 5960.0]},
        "segmap": {"file": "seg.fits"},
        "bands": [{"key": "r", "image": "r.fits", "filter_curve": "r.txt",
                   "flux_method": "as_is", "mag_method": "photflam"}],
        "lines": dict({"fit": list(LINES), "mcmc": {"nwalkers": 24, "nsteps": 300,
                                                    "burnin": 150, "thin": 1, "seed": 5}},
                      **lines),
    }
    path = tmp_path / (name + ".yaml")
    path.write_text(yaml.safe_dump(target))
    return load_config(path)


def with_mcmc(cfg, **kw):
    data = cfg.raw
    data["lines"]["mcmc"].update(kw)
    return Config(data, source=cfg.source)


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("linefit")
    cfg = make_cfg(tmp)
    wave, flux, err = synthetic_spectrum()
    return cfg, fit_spectrum(cfg, wave, flux, err)


def test_fit_recovers_truth(fitted):
    cfg, res = fitted
    lm, s = res["model"], res["samples"]
    assert res["selected"] == LINES
    assert len(s) == 24 * 150
    lf = lm.line_fluxes(s)
    got = {n: lf[:, j] for j, n in enumerate(lm.lines)}
    got["sigma_v"] = s[:, lm.index["sigma_v"]]
    got["dz"] = s[:, lm.index["dz"]]
    for key, truth in (("Hbeta", TRUTH["Hbeta"]), ("OIII_5008", TRUTH["OIII_5008"]),
                       ("OIII_4960", TRUTH["OIII_5008"] / 2.98), ("sigma_v", TRUTH["sigma_v"]),
                       ("dz", TRUTH["dz"])):
        p16, p50, p84 = np.percentile(got[key], [16, 50, 84])
        assert abs(p50 - truth) < 3 * 0.5 * (p84 - p16), key
    assert 0.15 < np.mean(res["acceptance"]) < 0.7
    assert res["chi2_ml"] / (res["n_pix"] - lm.ndim) < 1.5


def test_pixel_mask(fitted):
    cfg, res = fitted
    wave, mask = res["wave"], res["fit_mask"]
    sky = np.abs(wave - 6300.30) <= 10.0          # default sky line inside the Hbeta window
    assert res["masks"]["window"][sky].all() and not mask[sky].any()
    assert not mask[~res["masks"]["window"]].any()
    assert mask.sum() == res["n_pix"]
    notch = (wave >= 5800) & (wave <= 5960)
    assert not mask[notch].any()


def test_ews_and_products(fitted, tmp_path):
    cfg, res = fitted
    rows = outputs.ew_table(res)
    assert [r["line"] for r in rows] == LINES
    by = {r["line"]: r for r in rows}
    assert by["OIII_4960"]["tied_to"] == "OIII_5008" and by["Hbeta"]["tied_to"] == ""
    cont_at = TRUTH["cont"] + TRUTH["slope"] * (by["Hbeta"]["wave_obs"] - 6400.0)
    ew_true = TRUTH["Hbeta"] / cont_at
    assert abs(by["Hbeta"]["ew_obs"] - ew_true) < 3 * max(by["Hbeta"]["ew_obs_err_lo"],
                                                          by["Hbeta"]["ew_obs_err_hi"])
    assert np.isclose(by["Hbeta"]["wave_obs"],
                      L.observed_wavelength("Hbeta", Z + TRUTH["dz"], "air"), atol=0.2)
    assert by["OIII_5008"]["snr"] > 20

    path = tmp_path / "ews.csv"
    outputs.write_ews(path, rows)
    back = outputs.read_ews(path)
    assert list(back[0]) == outputs.EW_COLUMNS
    assert np.isclose(back[2]["flux"], rows[2]["flux"], rtol=1e-15)

    chain = tmp_path / "chain.npz"
    outputs.write_chain(chain, res, cfg)
    d = dict(np.load(str(chain)))
    for key in ("samples", "labels", "lines", "line_flux", "sigma_v", "dz", "z", "medium", "lsf",
                "config_json", "tied_json", "model_json"):
        assert key in d, key
    n = len(res["samples"])
    assert d["line_flux"].shape == (n, 3) and d["sigma_v"].shape == (n,) and d["dz"].shape == (n,)
    assert list(d["lines"]) == LINES and str(d["medium"]) == "air" and float(d["z"]) == Z
    assert json.loads(str(d["tied_json"])) == {"OIII_4960": ["OIII_5008", 2.98]}
    assert json.loads(str(d["config_json"]))["fit"] == LINES
    np.testing.assert_allclose(d["line_flux"][:, 1] * 2.98, d["line_flux"][:, 2], rtol=1e-15)

    summ = outputs.summary(res, cfg)
    json.dumps(summ)
    assert summ["maximum_likelihood"]["dof"] == res["n_pix"] - res["model"].ndim
    assert set(summ["mcmc"]["autocorr_time"]) == set(res["model"].labels)


def test_evaluate_from_chain(fitted, tmp_path):
    cfg, res = fitted
    chain = tmp_path / "chain.npz"
    outputs.write_chain(chain, res, cfg)
    d = dict(np.load(str(chain)))
    wave = np.linspace(6250.0, 6600.0, 3000)
    model, cont = evaluate(d, wave)
    ref_m, ref_c = res["model"](np.median(res["samples"], axis=0), wave)
    np.testing.assert_array_equal(np.isnan(model), np.isnan(ref_m))
    ok = np.isfinite(ref_m)
    np.testing.assert_allclose(model[ok], ref_m[ok], rtol=1e-12)
    np.testing.assert_allclose(cont[ok], ref_c[ok], rtol=1e-12)
    theta = d["samples"][:4]
    m2, c2 = evaluate(np.load(str(chain)), wave, theta)          # NpzFile works too
    assert m2.shape == (4, wave.size)
    np.testing.assert_allclose(m2[1][ok], res["model"](theta[1], wave)[0][ok], rtol=1e-12)
    # the median model reproduces the data where the fit was made
    mod_pix, _ = evaluate(d, res["wave"])
    fit = res["fit_mask"]
    chi2 = np.sum(((res["flux"][fit] - mod_pix[fit]) / res["err"][fit]) ** 2)
    assert np.isclose(chi2, res["chi2_median"], rtol=1e-10)


def test_seeded_and_deterministic(tmp_path):
    cfg = with_mcmc(make_cfg(tmp_path, name="DET"), nsteps=40, burnin=20)
    wave, flux, err = synthetic_spectrum()
    a = fit_spectrum(cfg, wave, flux, err)
    b = fit_spectrum(cfg, wave, flux, err)
    np.testing.assert_array_equal(a["samples"], b["samples"])
    c = fit_spectrum(with_mcmc(cfg, seed=6), wave, flux, err)
    assert not np.array_equal(a["samples"], c["samples"])


def test_auto_selection_and_nwalkers(tmp_path):
    cfg = make_cfg(tmp_path, name="AUTO", fit="auto",
                   exclude=["OII_3727", "OII_3729", "NeIII_3869", "Hdelta", "Hgamma", "OI_6302", "NII_6549",
                            "Halpha", "NII_6585", "SII_6718", "SII_6732"],
                   mcmc={"nwalkers": 4, "nsteps": 20, "burnin": 10, "thin": 1, "seed": 1})
    wave, flux, err = synthetic_spectrum()
    res = fit_spectrum(cfg, wave, flux, err)
    assert res["selected"] == LINES
    assert res["dropped"]["Halpha"] == "excluded in config"
    assert res["nwalkers"] == 2 * res["model"].ndim + 2


# ---------------------------------------------------------------------------
# the stage
# ---------------------------------------------------------------------------

def test_linefit_stage(tmp_path):
    from markhor.stages import linefit

    cfg = with_mcmc(make_cfg(tmp_path, name="STAGE"), nsteps=60, burnin=30)
    settings = Settings({"envs": {"fitting": "python"}, "output_root": str(tmp_path / "runs"),
                         "read_only_roots": []}, tmp_path / "settings.yaml")
    layout = Layout(cfg, settings)
    wave, flux, err = synthetic_spectrum()
    cols = [fits.Column(name=n, format="D", array=a) for n, a in
            (("WAVE", wave), ("FLUX", flux), ("ERR", err), ("ERR_MUSE", err),
             ("ERR_BG", 0 * err), ("BKG", 0 * err))]
    hdu = fits.BinTableHDU.from_columns(cols, name="SPECTRUM")
    hdu.header["AIRORVAC"] = "air"
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(str(layout.product("spectrum", "spectrum")))
    ctx = Context(cfg, settings, layout, "linefit")
    summary = linefit.run(ctx)
    json.dumps(summary)
    for key in ("chain", "ews", "summary", "plot", "corner"):
        assert ctx.product(key).is_file(), key
    assert summary["lines"] == LINES
    rows = outputs.read_ews(ctx.product("ews"))
    assert [r["line"] for r in rows] == LINES

