"""markhor.ism (metallicity, indices, limits, classification) and the ism stage."""

import json
import textwrap
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pytest

from markhor import ism as I
from markhor.config import load_config, load_settings
from markhor.context import Context, MissingInput
from markhor.layout import Layout
from markhor.sfr import calzetti_k


TARGET = """
    target: {name: T, ra: 10.0, dec: -20.0, z: 0.1}
    paths: {data_dir: /data}
    muse: {cube: cube.fits}
    segmap: {file: seg.fits}
    bands:
      - {key: g, image: g.fits, filter_curve: markhor:filters/decam_g.txt,
         flux_method: dn_over_exptime, mag_method: zeropoint, zp: 25.0}
"""

HB = 1e-16


def true_fluxes(oh12=8.30, nii_scale=1.0):
    """Line fluxes whose R2, R3, N2 and S2 sit exactly on the Curti et al. (2020) curves."""
    r = {k: 10 ** float(I.curti_log_ratio(k, oh12)) for k in ("R2", "R3", "N2", "S2")}
    ha = 2.86 * HB
    return OrderedDict([
        ("OII_3727", r["R2"] * HB / 2.3), ("OII_3729", r["R2"] * HB * 1.3 / 2.3),
        ("NeIII_3869", 0.08 * HB), ("Hbeta", HB),
        ("OIII_4960", r["R3"] * HB / 2.98), ("OIII_5008", r["R3"] * HB),
        ("OI_6302", 0.02 * ha), ("NII_6549", nii_scale * r["N2"] * ha / 2.96), ("Halpha", ha),
        ("NII_6585", nii_scale * r["N2"] * ha),
        ("SII_6718", 0.55 * r["S2"] * ha), ("SII_6732", 0.45 * r["S2"] * ha),
    ])


def noisy(true, names, n=4000, snr=40.0, sigma=None, seed=1):
    """(names, (n, n_line) draws) with Gaussian noise of true/snr (or ``sigma`` per line)."""
    rng = np.random.default_rng(seed)
    sigma = sigma or {}
    cols = [true[k] + sigma.get(k, true[k] / snr) * rng.standard_normal(n) for k in names]
    return list(names), np.column_stack(cols)


# ---------------------------------------------------------------------------
# Curti et al. 2020
# ---------------------------------------------------------------------------

def test_curti_table_transcription():
    """Spot checks against Curti et al. 2020 Table 2 (arXiv:1910.00597)."""
    assert I.ZSUN_OH12 == 8.69 and I.CURTI2020_RANGE == (7.6, 8.9)
    assert I.CURTI2020["R3"]["coef"] == (-0.277, -3.549, -3.593, -0.981)
    assert I.CURTI2020["N2"]["coef"] == (-0.489, 1.513, -2.554, -5.293, -2.867)
    assert I.CURTI2020["R2"]["coef"][-1] == 0.736 and I.CURTI2020["O3S2"]["coef"][-1] == 0.332
    table = {k: (v["rms"], v["sigma"]) for k, v in I.CURTI2020.items()}
    assert table == {"R2": (0.11, 0.10), "R3": (0.09, 0.07), "O32": (0.15, 0.14),
                     "R23": (0.06, 0.12), "N2": (0.16, 0.10), "O3N2": (0.21, 0.09),
                     "S2": (0.11, 0.06), "RS32": (0.07, 0.08), "O3S2": (0.17, 0.11)}
    # x = 12 + log(O/H) - 8.69: at solar the curve is c0
    for k, v in I.CURTI2020.items():
        assert I.curti_log_ratio(k, 8.69) == pytest.approx(v["coef"][0])


def test_curti_shapes():
    grid = np.arange(7.0, 9.3001, 0.001)
    r3 = I.curti_log_ratio("R3", grid)
    peak = grid[np.argmax(r3)]
    assert 7.98 < peak < 8.02                                   # R3 turns over at ~8.0
    crossings = np.flatnonzero(np.diff(np.sign(r3 - 0.6)))       # double-valued
    assert len(crossings) == 2
    lo, hi = grid[crossings]
    assert lo < peak < hi and 7.5 < lo < 7.7 and 8.25 < hi < 8.4
    r23 = I.curti_log_ratio("R23", grid)
    assert 8.0 <= grid[np.argmax(r23)] <= 8.1                    # R23 turns over at 8.0-8.1
    n2 = I.curti_log_ratio("N2", grid[grid <= 8.85])
    assert np.all(np.diff(n2) > 0)                               # N2 monotonic
    assert I.curti_log_ratio("O3N2", 8.3) == pytest.approx(
        I.curti_log_ratio("O3N2", 8.3))                          # evaluates


def test_log_ndtr_matches_scipy():
    special = pytest.importorskip("scipy.special")
    z = np.linspace(-38.0, 9.0, 4001)
    assert np.allclose(I.log_ndtr(z), special.log_ndtr(z), rtol=0, atol=2e-7)
    assert np.isnan(I.log_ndtr(np.nan))


def test_curti_round_trip_recovers_8p30():
    names, flux = noisy(true_fluxes(8.30), true_fluxes(8.30).keys(), snr=50.0)
    res = I.analyse(names, flux, rng=np.random.default_rng(0))
    m = res["metallicity"]
    assert m["indices_used"] == ["R2", "R3", "N2", "S2"] and m["limits_used"] == []
    assert abs(m["oh12"]["p50"] - 8.30) < 0.02
    assert not m["bimodal"] and m["in_calibration_range"]
    assert len(m["branches"]) == 1 and abs(m["branches"][0]["oh12"] - 8.30) < 0.02
    assert res["arrays"]["oh12"].shape == (4000,)
    post = res["arrays"]["oh12_posterior"]
    assert post.sum() == pytest.approx(1.0)


def test_r3_only_is_bimodal():
    true = true_fluxes(8.30)
    names, flux = noisy(true, ["Hbeta", "OIII_4960", "OIII_5008"], snr=40.0)
    m = I.analyse(names, flux, rng=np.random.default_rng(0))["metallicity"]
    assert m["indices_used"] == ["R3"] and m["bimodal"]
    peaks = sorted(b["oh12"] for b in m["branches"])
    assert len(peaks) == 2 and peaks[0] < 8.0 < peaks[1] and abs(peaks[1] - 8.30) < 0.05
    assert sum(b["weight"] for b in m["branches"]) == pytest.approx(1.0)
    assert any("plateau" in f for f in m["flags"])               # log R3 > 0.5


def test_n2_upper_limit_pulls_the_posterior_low():
    true = true_fluxes(7.65)
    base = ["Hbeta", "OIII_4960", "OIII_5008"]
    names, flux = noisy(true, base, snr=40.0)
    free = I.analyse(names, flux, rng=np.random.default_rng(0))["metallicity"]
    # [NII] far below its noise: an upper limit on N2 (Halpha detected)
    names, flux = noisy(true, base + ["Halpha", "NII_6585"], snr=40.0,
                        sigma={"NII_6585": 2e-18})
    res = I.analyse(names, flux, rng=np.random.default_rng(0))
    lim = res["metallicity"]
    assert not res["lines"]["NII_6585"]["detected"]
    assert res["indices"]["N2"]["kind"] == "upper" and lim["limits_used"] == ["N2"]
    assert lim["indices_used"] == ["R3", "N2"]
    assert lim["oh12"]["p50"] < free["oh12"]["p50"] - 0.05
    high = [b["weight"] for b in lim["branches"] if b["oh12"] > 8.0]
    assert not high or high[0] < 0.1
    assert not lim["bimodal"] and abs(lim["oh12"]["p50"] - 7.65) < 0.15


# ---------------------------------------------------------------------------
# PP04, species, indices, limits
# ---------------------------------------------------------------------------

def test_pp04_values():
    assert float(I.pp04_n2(-1.0)) == pytest.approx(8.33)
    assert float(I.pp04_o3n2(1.0)) == pytest.approx(8.41)
    # through the indices: N2 = -1 and R3 = 0 -> O3N2 = 1
    n = 50
    lines = ["Hbeta", "OIII_5008", "Halpha", "NII_6585"]
    flux = np.tile([HB, HB, 2.86 * HB, 0.286 * HB], (n, 1))
    ixs = I.compute_indices(I.build_species(lines, flux))
    pp = I.pp04(ixs)
    assert pp["n2"]["oh12"]["p50"] == pytest.approx(8.33)
    assert pp["o3n2"]["oh12"]["p50"] == pytest.approx(8.41)
    assert pp["n2"]["frac_in_valid_range"] == 1.0 and pp["n2"]["kind"] == "measured"


def test_species_composites_tied_and_dust():
    n = 200
    rng = np.random.default_rng(3)
    o3 = 3e-16 * (1 + 0.02 * rng.standard_normal(n))
    hb = HB * (1 + 0.02 * rng.standard_normal(n))
    # [OIII]4960 not fitted: the total adds it through the fixed ratio
    sp = I.build_species(["Hbeta", "OIII_5008"], np.column_stack([hb, o3]))
    assert np.allclose(sp["OIII_4960+5008"].obs, o3 * (1 + 1 / 2.98))
    assert "OIII_4960" not in sp and "OII_3727+3729" not in sp
    # tied 4960 (already expanded in line_posteriors) is summed as is
    sp = I.build_species(["Hbeta", "OIII_4960", "OIII_5008"],
                         np.column_stack([hb, o3 / 2.98, o3]))
    assert np.allclose(sp["OIII_4960+5008"].obs, o3 * (1 + 1 / 2.98))
    # [OII] needs both members
    sp = I.build_species(["OII_3727", "Hbeta"], np.column_stack([hb, hb]))
    assert "OII_3727+3729" not in sp and "OII_3727" in sp
    # dust: A_V = 1 multiplies Hbeta by 10^(0.4 k(Hbeta)/4.05)
    sp = I.build_species(["Hbeta"], hb[:, None], av=np.ones(n))
    assert np.allclose(sp["Hbeta"].corr, hb * 10 ** (0.4 * calzetti_k(4862.721) / 4.05))
    # stellar absorption is added before the dust correction
    sp = I.build_species(["Hbeta"], hb[:, None], av=np.ones(n), absorption={"Hbeta": 0.1 * hb})
    assert np.allclose(sp["Hbeta"].corr, 1.1 * hb * 10 ** (0.4 * calzetti_k(4862.721) / 4.05))
    assert sp["Hbeta"].snr == pytest.approx(I.snr(hb))           # S/N of the emission only


def test_limits_and_index_kinds():
    n = 3000
    rng = np.random.default_rng(5)
    good = lambda f: f * (1 + 0.03 * rng.standard_normal(n))     # noqa: E731
    faint = lambda s: 0.5 * s + s * rng.standard_normal(n)       # noqa: E731  S/N ~ 0.5
    lines = ["Hbeta", "OIII_5008", "Halpha", "NII_6585"]
    flux = np.column_stack([good(HB), good(3 * HB), good(2.86 * HB), faint(1e-18)])
    sp = I.build_species(lines, flux)
    nii = sp["NII_6585"]
    assert not nii.detected
    p16, p84 = np.percentile(flux[:, 3], [16, 84])
    assert nii.f_lim == pytest.approx(3.0 * 0.5 * (p84 - p16))
    ixs = I.compute_indices(sp)
    assert ixs["N2"]["kind"] == "upper" and ixs["N2"]["limits"] == ["NII_6585"]
    assert np.allclose(ixs["N2"]["values"], np.log10(nii.f_lim / flux[:, 2]))
    assert ixs["O3N2"]["kind"] == "lower"                        # NII in the denominator
    assert ixs["R3"]["kind"] == "measured"
    assert ixs["S2"]["kind"] == "unavailable" and "SII" in ixs["S2"]["reason"]
    # limits in numerator and denominator: unconstrained
    flux2 = np.column_stack([good(HB), good(3 * HB), faint(1e-17), faint(1e-18)])
    ixs2 = I.compute_indices(I.build_species(lines, flux2))
    assert ixs2["N2"]["kind"] == "unconstrained" and ixs2["N2"]["values"] is None
    rec, cl = I.classify("nii_bpt", ixs2)
    assert rec["available"] is False and cl is None


def test_classification_with_limits_agree_or_ambiguous():
    f = I.classify_nii_bpt
    # far to the left: SF at the limit and 1 dex below -> SF
    out = I.classify_with_limits(f, np.array([-1.5, -0.2]), np.array([0.0, 0.1]), "upper")
    assert list(out) == ["SF", "ambiguous"]                     # -0.2: Composite vs SF at -1.2
    out = I.classify_with_limits(f, np.array([0.3]), np.array([2.0]), "lower")
    assert list(out) == ["Seyfert"]                             # still Seyfert at +1 dex
    out = I.classify_with_limits(f, np.array([0.3]), np.array([1.0]), "lower")
    assert list(out) == ["ambiguous"]                           # Seyfert, then LINER at 1.3
    out = I.classify_with_limits(f, np.array([np.nan]), np.array([0.0]), "upper")
    assert list(out) == [""]
    # a limit diagram through classify(): the limit flag and the fractions
    n = 2000
    rng = np.random.default_rng(2)
    lines = ["Hbeta", "OIII_5008", "Halpha", "NII_6585"]
    flux = np.column_stack([HB * (1 + 0.02 * rng.standard_normal(n)),
                            HB * (1 + 0.02 * rng.standard_normal(n)),
                            2.86 * HB * (1 + 0.02 * rng.standard_normal(n)),
                            1e-18 * rng.standard_normal(n)])
    rec, cl = I.classify("nii_bpt", I.compute_indices(I.build_species(lines, flux)))
    assert rec["available"] and rec["class"] == "SF" and rec["fraction"] == 1.0
    assert "limit" in rec["flags"] and rec["limits"][0]["index"] == "N2"
    assert rec["limits"][0]["kind"] == "upper" and cl.shape == (n,)


def test_bpt_boundary_points():
    x = np.array([-1.0, -0.5, -0.5, -0.3, 0.0, 0.2, 0.6])
    y = np.array([0.0, 0.18, 0.20, 0.3, 1.0, 0.0, 0.0])
    assert list(I.classify_nii_bpt(x, y)) == ["SF", "SF", "Composite", "Composite", "Seyfert",
                                              "LINER", "LINER"]
    assert I.kauffmann03(-0.5) == pytest.approx(0.61 / -0.55 + 1.30)
    assert I.kewley01_nii(0.0) == pytest.approx(0.61 / -0.47 + 1.19)
    assert I.schawinski07(0.0) == pytest.approx(0.45)
    x = np.array([-0.5, -0.2, 0.0, 0.4])
    y = np.array([0.3, 0.8, 0.0, 1.0])
    assert list(I.classify_sii_bpt(x, y)) == ["SF", "Seyfert", "LINER", "LINER"]
    assert I.kewley01_sii(-0.5) == pytest.approx(0.72 / -0.82 + 1.30)
    assert I.kewley06_sii(0.0) == pytest.approx(0.76)
    x = np.array([-1.5, -1.0, -0.5])
    y = np.array([0.0, 1.0, 0.0])
    assert list(I.classify_oi_bpt(x, y)) == ["SF", "Seyfert", "LINER"]
    assert I.kewley01_oi(-1.5) == pytest.approx(0.73 / -0.91 + 1.33)
    assert I.kewley06_oi(-1.0) == pytest.approx(0.12)


def test_find_branches_merges_shallow_dips():
    g = np.linspace(7.0, 9.3, 461)
    one = np.exp(-0.5 * ((g - 8.0) / 0.1) ** 2) * (1 + 0.01 * np.sin(200 * g))  # ripples
    assert len(I.find_branches(g, one / one.sum())) == 1
    two = np.exp(-0.5 * ((g - 7.6) / 0.08) ** 2) + 0.5 * np.exp(-0.5 * ((g - 8.4) / 0.08) ** 2)
    br = I.find_branches(g, two / two.sum())
    assert [round(b["oh12"], 2) for b in br] == [7.6, 8.4]
    assert br[0]["weight"] == pytest.approx(2 / 3, abs=0.01)


def test_no_usable_index():
    res = I.analyse(["Hbeta", "Hdelta"], np.tile([HB, 0.26 * HB], (100, 1)),
                    rng=np.random.default_rng(0))
    m = res["metallicity"]
    assert m["available"] is False and "no usable index" in m["reason"]
    assert m["oh12"] is None and m["branches"] == [] and m["bimodal"] is False
    assert all(not v["available"] for v in res["classification"].values())
    assert res["arrays"]["oh12"].shape == (100,)


# ---------------------------------------------------------------------------
# the stage
# ---------------------------------------------------------------------------

def make_context(tmp_path, extra=""):
    settings = tmp_path / "settings.yaml"
    settings.write_text("envs: {{fitting: python}}\noutput_root: {}\n".format(tmp_path / "runs"))
    tfile = tmp_path / "t.yaml"
    tfile.write_text(textwrap.dedent(TARGET) + textwrap.dedent(extra))
    cfg = load_config(tfile)
    st = load_settings(settings)
    return Context(cfg, st, Layout(cfg, st), "ism")


@pytest.fixture
def no_tex(monkeypatch):
    from markhor.stages import ism as stage
    real = stage.plot_diagnostics

    def plot(path, res, logm, usetex=True, **kw):
        return real(path, res, logm, usetex=False, **kw)
    monkeypatch.setattr(stage, "plot_diagnostics", plot)
    return stage


def write_products(ctx, names, flux, av=None, n_calib=200, seed=0, sfr_draws=True,
                   logm=None):
    rng = np.random.default_rng(seed)
    n = flux.shape[0]
    calib_index = rng.integers(0, n_calib, n)
    chain_index = rng.integers(0, 5000, n)
    np.savez(ctx.product("posteriors", stage="calib_lines"), lines=np.array(names), flux=flux,
             calib=np.ones_like(flux), calib_index=calib_index, chain_index=chain_index,
             n_calib=n_calib, tied_to=np.array([""] * len(names)))
    json.dump({"logmstar": {"p16": 7.9, "p50": 8.0, "p84": 8.1}},
              open(str(ctx.product("summary", stage="sed_products")), "w"))
    if sfr_draws:
        np.savez(ctx.product("draws", stage="sfr"),
                 av_gas=np.zeros(n) if av is None else av,
                 logmstar=np.full(n, 8.0) if logm is None else logm,
                 calib_index=calib_index, chain_index=chain_index, method=np.array("balmer"))
    return calib_index


def test_stage_writes_the_schema(tmp_path, no_tex):
    ctx = make_context(tmp_path)
    true = true_fluxes(8.35)
    names, flux = noisy(true, ["Hbeta", "OIII_4960", "OIII_5008", "NII_6549", "Halpha",
                               "NII_6585", "SII_6718", "SII_6732"], n=3000, snr=30.0)
    av = np.full(3000, 0.5)
    write_products(ctx, names, flux, av=av)
    summary = no_tex.run(ctx)
    out = json.load(open(str(ctx.product("summary"))))
    assert list(out) == ["dust", "balmer_absorption", "min_snr", "limit_nsigma", "logmstar",
                         "lines", "indices", "metallicity", "classification", "n_draws", "seed",
                         "references"]
    assert out["dust"]["source"] == "sfr" and out["dust"]["method"] == "balmer"
    assert out["dust"]["av_gas"]["p50"] == pytest.approx(0.5)
    hb = out["lines"]["Hbeta"]
    assert set(["snr", "detected", "flux_corr", "limit"]) <= set(hb) and hb["limit"] is None
    assert hb["flux_corr"]["p50"] == pytest.approx(
        np.median(flux[:, 0]) * 10 ** (0.4 * calzetti_k(4862.721) / 4.05 * 0.5), rel=1e-3)
    assert set(["pct", "lines", "kind"]) <= set(out["indices"]["N2"])
    m = out["metallicity"]
    for key in ("calibration", "indices_used", "limits_used", "oh12", "branches", "bimodal",
                "in_calibration_range", "pp04_n2", "pp04_o3n2", "zsun_oh12"):
        assert key in m
    assert m["zsun_oh12"] == 8.69 and m["indices_used"] == ["R3", "N2", "S2"]
    assert abs(m["oh12"]["p50"] - 8.35) < 0.05                   # dust-corrected ratios
    for name in ("nii_bpt", "sii_bpt", "oi_bpt", "mex", "blue"):
        rec = out["classification"][name]                          # same keys either way
        assert set(["available", "fractions", "class", "n", "limits", "flags"]) <= set(rec)
        assert bool(rec["reason"]) != rec["available"]
    assert out["classification"]["oi_bpt"]["available"] is False
    assert out["classification"]["mex"]["class"] == "SF"
    assert out["logmstar"]["source"] == "sfr_draws"
    assert out["n_draws"] == 3000 and out["seed"] == 7
    with np.load(str(ctx.product("draws"))) as d:
        for key in ("oh12", "oh12_grid", "oh12_posterior", "index_names", "index_values",
                    "species", "flux_corr", "classes", "diagrams", "av_gas", "calib_index"):
            assert key in d.files
        assert d["oh12"].shape == (3000,) and d["index_values"].shape[0] == 3000
    assert Path(str(ctx.product("plot"))).stat().st_size > 1000
    json.dumps(summary)
    # the same seed gives the same answer
    first = m["oh12"]
    no_tex.run(ctx)
    assert json.load(open(str(ctx.product("summary"))))["metallicity"]["oh12"] == first


def test_stage_dust_none_and_missing_inputs(tmp_path, no_tex):
    true = true_fluxes(8.3)
    names, flux = noisy(true, ["Hbeta", "OIII_4960", "OIII_5008"], n=1000)
    ctx = make_context(tmp_path, "\nism: {dust: none}\n")
    write_products(ctx, names, flux, sfr_draws=False)
    no_tex.run(ctx)
    out = json.load(open(str(ctx.product("summary"))))
    assert out["dust"]["source"] == "none" and out["dust"]["av_gas"] is None
    assert out["logmstar"]["source"].startswith("sed_products")   # summary fallback
    assert out["classification"]["mex"]["available"]

    (tmp_path / "b").mkdir()
    ctx2 = make_context(tmp_path / "b")
    write_products(ctx2, names, flux, sfr_draws=False)
    with pytest.raises(MissingInput):
        no_tex.run(ctx2)                                          # ism.dust: sfr needs it

    (tmp_path / "c").mkdir()
    ctx3 = make_context(tmp_path / "c")
    write_products(ctx3, names, flux)
    with np.load(str(ctx3.product("draws", stage="sfr"))) as d:
        stale = {k: d[k] for k in d.files}
    stale["calib_index"] = stale["calib_index"][::-1]
    np.savez(ctx3.product("draws", stage="sfr"), **stale)
    with pytest.raises(RuntimeError, match="rerun the sfr stage"):
        no_tex.run(ctx3)


def test_stage_balmer_absorption_from_the_linefit_continuum(tmp_path, no_tex):
    model = pytest.importorskip("markhor.linefit.model")
    if not hasattr(model, "build_spec"):
        pytest.skip("markhor.linefit.model has no build_spec")
    z = 0.1
    fit = ["Hbeta", "OIII_4960", "OIII_5008"]
    spec = model.build_spec(fit, z, "air", "muse_udf", 50.0, True, [10.0, 500.0], 0.002, 1e-17)
    level = 2e-18
    theta = np.array([level if k.endswith("_level") else (50.0 if k == "sigma_v" else 0.0)
                      for k in spec["labels"]])
    samples = np.tile(theta, (5000, 1))
    ctx = make_context(tmp_path, "\nism: {balmer_absorption_ew: 2.0, dust: none}\n")
    np.savez(ctx.product("chain", stage="linefit"), samples=samples,
             labels=np.array(spec["labels"]), lines=np.array(fit),
             model_json=np.array(json.dumps(spec)), z=np.array(z), medium=np.array("air"))
    true = true_fluxes(8.3)
    names, flux = noisy(true, fit, n=1000)
    write_products(ctx, names, flux, sfr_draws=False)
    no_tex.run(ctx)
    out = json.load(open(str(ctx.product("summary"))))
    ba = out["balmer_absorption"]
    assert ba["lines"] == ["Hbeta"] and ba["ew_rest"] == 2.0
    added = 2.0 * (1 + z) * level                                  # calib = 1 in write_products
    assert ba["flux_added"]["Hbeta"]["p50"] == pytest.approx(added)
    assert out["lines"]["Hbeta"]["flux_corr"]["p50"] == pytest.approx(
        np.median(flux[:, 0] + added), rel=1e-6)
    assert out["lines"]["Hbeta"]["snr"] == pytest.approx(I.snr(flux[:, 0]))


def test_stage_refuses_to_add_absorption_twice(tmp_path, no_tex):
    names, flux = noisy(true_fluxes(8.3), ["Hbeta", "OIII_4960", "OIII_5008"], n=500)
    ctx = make_context(tmp_path, "\nism: {balmer_absorption_ew: 2.0, dust: none}\n")
    write_products(ctx, names, flux, sfr_draws=False)
    p = ctx.product("posteriors", stage="calib_lines")
    with np.load(str(p)) as d:
        post = {k: d[k] for k in d.files}
    post["balmer_absorption"] = np.array("sed")             # calib_lines already corrected
    np.savez(p, **post)
    with pytest.raises(ValueError, match="already added the stellar Balmer absorption"):
        no_tex.run(ctx)


def test_stage_decides_detections_on_the_measured_flux(tmp_path, no_tex):
    """calib_lines' absorption is added to the values, not to the S/N: a line that is only
    absorption stays undetected."""
    true = dict(true_fluxes(8.3))
    true["Hgamma"] = 0.468 * true["Hbeta"]
    names, flux = noisy(true, ["Hbeta", "OIII_4960", "OIII_5008", "Hgamma"], n=1000,
                        sigma={"Hgamma": true["Hbeta"] * 0.2})
    flux[:, 3] -= np.median(flux[:, 3])                     # Hgamma measured at zero
    ctx = make_context(tmp_path, "\nism: {dust: none}\n")
    write_products(ctx, names, flux, sfr_draws=False)
    p = ctx.product("posteriors", stage="calib_lines")
    with np.load(str(p)) as d:
        post = {k: d[k] for k in d.files}
    added = np.zeros_like(flux)
    added[:, 0] = 0.1 * true["Hbeta"]
    added[:, 3] = 2.0 * true["Hbeta"]                       # far above Hgamma's noise
    post.update(flux_uncorrected=flux, flux_absorption=added, flux=flux + added,
                balmer_absorption=np.array("sed"))
    np.savez(p, **post)
    no_tex.run(ctx)
    out = json.load(open(str(ctx.product("summary"))))
    assert out["balmer_absorption"]["lines"] == ["Hbeta", "Hgamma"]
    assert out["lines"]["Hgamma"]["detected"] is False
    assert out["lines"]["Hbeta"]["flux_corr"]["p50"] == pytest.approx(
        np.median(flux[:, 0] + added[:, 0]), rel=1e-6)
    assert out["lines"]["Hbeta"]["snr"] == pytest.approx(I.snr(flux[:, 0]))


def test_without_dust_correction_r2_is_a_lower_limit_and_o32_an_upper_limit():
    assert I.dust_sensitivity("R2")[0] > 1.0 > 0.5 > abs(I.dust_sensitivity("R3")[0])
    assert I.dust_sensitivity("O32")[0] < -1.0
    assert all(abs(v) < 0.5 for n in ("N2", "S2", "O3N2") for v in I.dust_sensitivity(n))
    true = true_fluxes(8.30)
    names, flux = noisy(true, true.keys(), snr=50.0)
    known = I.analyse(names, flux, rng=np.random.default_rng(0))
    unknown = I.analyse(names, flux, rng=np.random.default_rng(0), dust_known=False)
    k = {n: unknown["indices"][n]["kind"] for n in ("R2", "R3", "N2", "S2", "O32", "R23")}
    assert k == {"R2": "lower", "R3": "measured", "N2": "measured", "S2": "measured",
                 "O32": "upper", "R23": "lower"}
    assert "uncorrected" in unknown["indices"]["R2"]["dust"]
    assert known["indices"]["R2"]["kind"] == "measured"
    m = unknown["metallicity"]
    assert "R2" in m["indices_used"] and "R2" in m["limits_used"]
    # these fluxes carry no dust, so the true R2 sits on the limit: the answer barely moves
    assert abs(m["oh12"]["p50"] - known["metallicity"]["oh12"]["p50"]) < 0.05


def test_without_dust_correction_a_limit_the_other_way_is_unconstrained():
    true = true_fluxes(8.30)
    # [OII] far below its noise: R2 is an upper limit, which dust cannot make one-sided
    names, flux = noisy(true, true.keys(), snr=50.0, sigma={"OII_3727": 5e-16, "OII_3729": 5e-16})
    res = I.analyse(names, flux, rng=np.random.default_rng(0), dust_known=False)
    r2 = res["indices"]["R2"]
    assert r2["kind"] == "unconstrained" and "already a limit the other way" in r2["reason"]
    assert "R2" not in res["metallicity"]["indices_used"]
