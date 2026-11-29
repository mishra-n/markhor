"""SFR conversions, Calzetti dust, Balmer decrement, main sequence and the sfr stage."""

import json
import textwrap

import numpy as np
import pytest

from markhor import sfr as S
from markhor.config import load_config, load_settings
from markhor.context import Context
from markhor.layout import Layout
from markhor.lines import CASE_B
from markhor.stages import sfr as stage

TARGET = """
    target: {name: T, ra: 10.0, dec: -20.0, z: 0.3}
    paths: {data_dir: /data}
    muse: {cube: cube.fits}
    segmap: {file: seg.fits}
    bands:
      - {key: g, image: g.fits, filter_curve: markhor:filters/decam_g.txt,
         flux_method: dn_over_exptime, mag_method: zeropoint, zp: 25.0}
"""


# ---- conversions ----------------------------------------------------------------

def test_calzetti_k_matches_the_published_values():
    # Calzetti et al. (2000): k(Halpha) = 3.33, k(Hbeta) = 4.60 for R_V = 4.05
    assert abs(S.calzetti_k(6564.61) - 3.33) < 0.01
    assert abs(S.calzetti_k(4862.72) - 4.60) < 0.01
    assert abs(S.calzetti_k(5500.0) - 4.05) < 0.07          # k(V) ~ R_V
    assert abs(S.line_attenuation("Hbeta", 1.0) - S.calzetti_k(4862.721) / 4.05) < 1e-12
    with pytest.raises(ValueError):
        S.calzetti_k(1000.0)


def test_line_sfr_constants():
    assert S.log_c_line("Halpha", 41.27) == 41.27
    assert np.isclose(S.log_c_line("Hbeta", 41.27), 41.27 - np.log10(2.86))
    assert abs(S.log_c_line("Hbeta", 41.27) - 40.82) < 0.01    # SFR_relation.py's rounded value
    assert np.isclose(S.log_sfr(41.27, "Halpha", 41.27), 0.0)
    assert np.isclose(S.log_sfr(40.0, "Halpha", 41.27, a_line=1.0), 40.4 - 41.27)


def test_balmer_decrement_recovers_the_injected_reddening():
    ebv_true = np.array([0.0, 0.1, 0.35])
    k_a, k_b = S.calzetti_k(6564.61), S.calzetti_k(4862.721)
    f_hb = 1e-16 * 10 ** (-0.4 * k_b * ebv_true)
    f_ha = CASE_B["Halpha"] * 1e-16 * 10 ** (-0.4 * k_a * ebv_true)
    ebv, ratio = S.ebv_from_decrement(f_ha, f_hb, "Halpha", "Hbeta")
    assert np.allclose(ebv, ebv_true)
    ebv2, _ = S.ebv_from_decrement(f_hb, f_ha, "Hbeta", "Halpha")     # order does not matter
    assert np.allclose(ebv2, ebv_true)
    ebv3, _ = S.ebv_from_decrement([1.0, -1.0], [0.0, 1.0], "Halpha", "Hbeta")
    assert np.isnan(ebv3).all()


def test_recipe_and_decrement_choice():
    assert S.choose_recipe(["Hbeta", "Halpha"]) == "Halpha"
    assert S.choose_recipe(["Hdelta", "Hbeta"]) == "Hbeta"
    with pytest.raises(ValueError):
        S.choose_recipe(["Hbeta"], "halpha")
    lines = ["Hdelta", "Hgamma", "Hbeta", "Halpha"]
    assert S.decrement_candidates("Hbeta", lines) == ["Halpha", "Hgamma", "Hdelta"]
    assert S.decrement_candidates("Halpha", lines) == ["Hbeta", "Hgamma", "Hdelta"]
    assert S.decrement_candidates("Hbeta", lines, {"Hgamma": "Hbeta", "Halpha": ""}) == ["Halpha", "Hdelta"]


def test_inflate_adds_in_quadrature():
    p = S.inflate({"p16": -0.27, "p50": -0.24, "p84": -0.20}, 0.28)
    assert np.isclose(p["p50"] - p["p16"], np.hypot(0.03, 0.28))
    assert np.isclose(p["p84"] - p["p50"], np.hypot(0.04, 0.28))
    assert S.inflate(None, 0.3) is None


def test_boogaard2018_main_sequence():
    ms, sigma = S.main_sequence(8.5, 0.55)
    assert np.isclose(ms, -0.83) and sigma == 0.44
    # slope 0.83 and (1 + z)^1.74, Eq. (11)
    assert np.isclose(S.main_sequence(9.5, 0.55)[0] - ms, 0.83)
    assert np.isclose(S.main_sequence(8.5, 1.0)[0] - ms, 1.74 * np.log10(2.0 / 1.55))
    # Eq. (13), the log M* < 9.5 fit the pre-markhor utils.py boogaard_ms used
    low, sig_low = S.main_sequence(8.48, 0.5717, "boogaard2018_lowmass")
    assert np.isclose(low, 0.83 * (8.48 - 8.5) + 2.22 * np.log10(1.5717 / 1.55) - 0.79)
    assert sig_low == 0.47
    assert np.allclose(S.main_sequence(np.array([8.0, 9.0]), 0.55)[0], [-1.245, -0.415])
    with pytest.raises(KeyError):
        S.main_sequence(8.5, 0.5, "speagle2014")


# ---- the stage ------------------------------------------------------------------

def make_context(tmp_path, sfr_cfg=""):
    settings = tmp_path / "settings.yaml"
    settings.write_text("envs: {{fitting: python}}\noutput_root: {}\n".format(tmp_path / "runs"))
    tfile = tmp_path / "t.yaml"
    tfile.write_text(textwrap.dedent(TARGET) + textwrap.dedent(sfr_cfg))
    cfg = load_config(tfile)
    st = load_settings(settings)
    return Context(cfg, st, Layout(cfg, st), "sfr")


def write_inputs(ctx, lines, flux, n_calib=300, av_sed=None, tied=None, seed=0):
    rng = np.random.default_rng(seed)
    n = flux.shape[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        loglum = np.log10(flux) + 55.0
    np.savez(ctx.product("posteriors", stage="calib_lines"), lines=np.array(lines), flux=flux,
             loglum=loglum, calib_index=rng.integers(0, n_calib, n), n_calib=n_calib,
             tied_to=np.array([(tied or {}).get(l, "") for l in lines]))
    summary = {"logmstar": {"p16": 8.9, "p50": 9.0, "p84": 9.1},
               "logsfr": {"p16": -0.5, "p50": -0.4, "p84": -0.3},
               "av": {"p16": 0.1, "p50": 0.3, "p84": 0.5}}
    json.dump(summary, open(str(ctx.product("summary", stage="sed_products")), "w"))
    if av_sed is not None:
        np.savez(ctx.product("posteriors", stage="sed_products"), av=av_sed)
    return loglum


def reddened_lines(ebv, n=4000, snr_hb=20.0, snr_2=20.0, second="Halpha", seed=1):
    rng = np.random.default_rng(seed)
    f_hb = 1e-16 * 10 ** (-0.4 * S.calzetti_k(4862.721) * ebv)
    lam2 = {"Halpha": 6564.61, "Hgamma": 4341.68, "Hdelta": 4102.892}[second]
    f_2 = CASE_B[second] * 1e-16 * 10 ** (-0.4 * S.calzetti_k(lam2) * ebv)
    hb = f_hb * (1 + rng.normal(0, 1 / snr_hb, n))
    f2 = f_2 * (1 + rng.normal(0, 1 / snr_2, n))
    return hb, f2


def test_auto_uses_the_balmer_decrement_and_halpha(tmp_path):
    ctx = make_context(tmp_path)
    hb, ha = reddened_lines(0.2)
    loglum = write_inputs(ctx, ["Hbeta", "Halpha"], np.column_stack([hb, ha]))
    stage.run(ctx)
    out = json.load(open(str(ctx.product("summary"))))
    assert out["recipe"] == "halpha" and out["dust"]["method"] == "balmer"
    assert out["dust"]["decrement"]["lines"] == ["Halpha", "Hbeta"]
    assert abs(out["dust"]["av_gas"]["p50"] - 4.05 * 0.2) < 0.05
    want = np.median(loglum[:, 1]) + 0.4 * S.calzetti_k(6564.61) * 0.2 - 41.27
    assert abs(out["logsfr_line"]["p50"] - want) < 0.02
    for key in ["recipe", "line", "dust", "logsfr_line", "logsfr_sed", "logmstar", "main_sequence"]:
        assert key in out
    for key in ["relation", "coefficients", "sigma", "logsfr_ms", "delta_ms"]:
        assert key in out["main_sequence"]
    assert out["main_sequence"]["logsfr_ms"] == S.main_sequence(9.0, 0.3)[0]


def test_negative_reddening_is_floored_per_draw(tmp_path):
    ctx = make_context(tmp_path)
    hb, ha = reddened_lines(0.0, snr_hb=8.0, snr_2=8.0)
    write_inputs(ctx, ["Hbeta", "Halpha"], np.column_stack([hb, ha]))
    stage.run(ctx)
    dec = json.load(open(str(ctx.product("summary"))))["dust"]
    assert 0.3 < dec["decrement"]["frac_floored"] < 0.7
    assert dec["av_gas"]["p16"] == 0.0 and dec["decrement"]["av_unfloored"]["p16"] < 0


def test_auto_without_a_decrement_is_an_uncorrected_lower_limit(tmp_path):
    ctx = make_context(tmp_path)
    hb, hd = reddened_lines(0.1, second="Hdelta", snr_2=2.0)
    loglum = write_inputs(ctx, ["Hdelta", "Hbeta"], np.column_stack([hd, hb]), n_calib=300,
                          av_sed=np.linspace(0.0, 0.6, 300))
    summ = stage.run(ctx)
    out = json.load(open(str(ctx.product("summary"))))
    assert out["dust"]["method"] == "none" and out["dust"]["requested"] == "auto"
    assert "lower limit" in out["dust"]["note"] and out["dust"]["av_gas"] is None
    assert out["logsfr_line_kind"] == out["main_sequence"]["delta_ms_kind"] == "lower_limit"
    assert summ["logsfr_line_kind"] == "lower_limit"
    # no attenuation at all: the SED A_V is not used
    assert np.isclose(out["logsfr_line"]["p50"], np.median(loglum[:, 1]) - (41.27 - np.log10(2.86)))


def test_explicit_sed_dust_paired_by_calib_index(tmp_path):
    ctx = make_context(tmp_path, "\nsfr: {dust: sed, extra_scatter_dex: 0.28}\n")
    hb, hd = reddened_lines(0.1, second="Hdelta", snr_2=2.0)
    n_calib = 300
    av_sed = np.linspace(0.0, 0.6, n_calib)
    write_inputs(ctx, ["Hdelta", "Hbeta"], np.column_stack([hd, hb]), n_calib=n_calib, av_sed=av_sed)
    stage.run(ctx)
    out = json.load(open(str(ctx.product("summary"))))
    assert out["recipe"] == "hbeta" and out["dust"]["method"] == "sed"
    assert out["logsfr_line_kind"] == "value"
    assert out["dust"]["av_sed_pairing"] == "calib_index"
    with np.load(str(ctx.product("posteriors", stage="calib_lines"))) as d:
        av_used = av_sed[d["calib_index"]]
    assert np.isclose(out["dust"]["av_gas"]["p50"], np.median(av_used))
    meas, full = out["logsfr_line_meas"], out["logsfr_line"]
    assert np.isclose(full["p50"] - full["p16"], np.hypot(meas["p50"] - meas["p16"], 0.28))


def test_tied_lines_and_dust_none(tmp_path):
    ctx = make_context(tmp_path, "\nsfr: {dust: none}\n")
    hb, hg = reddened_lines(0.3, second="Hgamma")
    loglum = write_inputs(ctx, ["Hgamma", "Hbeta"], np.column_stack([hg, hb]), tied={"Hgamma": "Hbeta"})
    stage.run(ctx)
    out = json.load(open(str(ctx.product("summary"))))
    assert out["dust"]["method"] == "none" and out["dust"]["snr_candidates"] == {}
    assert out["logsfr_line_kind"] == "lower_limit"
    assert np.isclose(out["logsfr_line"]["p50"],
                      np.median(loglum[:, 1]) - (41.27 - np.log10(2.86)))

    (tmp_path / "b").mkdir()
    ctx2 = make_context(tmp_path / "b")
    write_inputs(ctx2, ["Hgamma", "Hbeta"], np.column_stack([hg, hb]), tied={"Hgamma": "Hbeta"})
    stage.run(ctx2)
    # tied Hgamma is no decrement: no dust correction (auto never takes the SED A_V)
    dust = json.load(open(str(ctx2.product("summary"))))["dust"]
    assert dust["method"] == "none" and dust["av_gas"] is None

    # explicit sed without sed_posteriors -> the summary A_V (two-piece normal)
    (tmp_path / "c").mkdir()
    ctx3 = make_context(tmp_path / "c", "\nsfr: {dust: sed}\n")
    write_inputs(ctx3, ["Hgamma", "Hbeta"], np.column_stack([hg, hb]), tied={"Hgamma": "Hbeta"})
    stage.run(ctx3)
    dust = json.load(open(str(ctx3.product("summary"))))["dust"]
    assert dust["method"] == "sed" and dust["av_sed_pairing"] == "summary"
    assert abs(dust["av_gas"]["p50"] - 0.3) < 0.02


def test_an_undetected_recipe_line_gives_an_upper_limit(tmp_path):
    ctx = make_context(tmp_path, "\nsfr: {dust: sed}\n")
    rng = np.random.default_rng(3)
    n = 4000
    hb = rng.normal(0.2e-17, 1e-17, n)                   # S/N 0.2: not detected
    hg = rng.normal(0.1e-17, 1e-17, n)
    loglum = write_inputs(ctx, ["Hgamma", "Hbeta"], np.column_stack([hg, hb]))
    summ = stage.run(ctx)
    out = json.load(open(str(ctx.product("summary"))))
    assert out["logsfr_line"] is None and out["main_sequence"]["delta_ms"] is None
    lim = out["logsfr_line_limit"]
    assert lim["nsigma"] == 3.0 and abs(lim["line_snr"]) < 2
    f_lim = max(np.median(hb), 0) + 3 * 0.5 * np.diff(np.percentile(hb, [16, 84]))[0]
    assert lim["flux"] == pytest.approx(f_lim, rel=1e-6)
    # log L = log F + 55 in write_inputs; SED A_V dereddens Hbeta; Hbeta -> Halpha by Case B
    a_hb = np.median(S.line_attenuation("Hbeta", np.full(10, 0.3)))
    want = np.log10(f_lim) + 55.0 + np.log10(2.86) - 41.27 + 0.4 * a_hb
    assert lim["logsfr"] == pytest.approx(want, abs=0.01)
    assert out["main_sequence"]["delta_ms_limit"] == pytest.approx(lim["logsfr"] - S.main_sequence(9.0, 0.3)[0],
                                                                     abs=0.05)
    assert summ["logsfr_line_limit"] == lim["logsfr"]
    assert out["logsfr_line_kind"] == "upper_limit" and "not_a_limit" not in lim

    # without a dust correction an undetected line bounds nothing
    (tmp_path / "auto").mkdir()
    ctx2 = make_context(tmp_path / "auto")
    write_inputs(ctx2, ["Hgamma", "Hbeta"], np.column_stack([hg, hb]))
    stage.run(ctx2)
    out2 = json.load(open(str(ctx2.product("summary"))))
    assert out2["dust"]["method"] == "none" and out2["logsfr_line_kind"] == "unconstrained"
    assert out2["logsfr_line"] is None and out2["logsfr_line_limit"]["not_a_limit"] is True


def test_the_sfms_panel_draws_a_limit_arrow(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from markhor.plots import sfms
    ms = S.main_sequence_params("boogaard2018")
    sfr = {"logmstar": {"p16": 7.9, "p50": 8.0, "p84": 8.1},
           "logsfr_sed": {"p16": -2.1, "p50": -2.0, "p84": -1.9},
           "logsfr_line": None, "line": "Hbeta",
           "logsfr_line_limit": {"nsigma": 3.0, "logsfr": -2.3},
           "main_sequence": {"relation": "boogaard2018", "delta_ms": None, "sigma": 0.44,
                             "coefficients": {k: ms[k] for k in ("a", "b", "c", "logm0", "z0")}}}
    with plt.rc_context({"text.usetex": False}):
        fig, ax = plt.subplots()
        sfms.draw_sfms_panel(ax, sfr, 0.3)
        labels = ax.get_legend_handles_labels()[1]
        plt.close(fig)
    assert any("3" in l and "sigma" in l for l in labels)
    # a dust-uncorrected detection is a lower limit; an undetected one draws nothing
    for kind, line, want in (("lower_limit", {"p16": -2.3, "p50": -2.2, "p84": -2.1}, "lower limit"),
                             ("unconstrained", None, None)):
        s2 = dict(sfr, logsfr_line=line, logsfr_line_kind=kind,
                  logsfr_line_limit=None if line else {"nsigma": 3.0, "logsfr": -2.3, "not_a_limit": True})
        with plt.rc_context({"text.usetex": False}):
            fig, ax = plt.subplots()
            sfms.draw_sfms_panel(ax, s2, 0.3)
            labels = ax.get_legend_handles_labels()[1]
            plt.close(fig)
        if want:
            assert any(want in l for l in labels)
        else:
            assert not any("sigma" in l or "lower limit" in l for l in labels)


def test_recipe_falls_back_to_hgamma_then_hdelta():
    assert S.choose_recipe(["OII_3727", "Hgamma", "Hdelta", "OIII_5008"]) == "Hgamma"
    assert S.choose_recipe(["Hdelta", "OIII_5008"]) == "Hdelta"
    assert S.choose_recipe(["Hgamma", "Hbeta"]) == "Hbeta"
    assert S.choose_recipe(["Hgamma", "Hbeta"], "hgamma") == "Hgamma"
    with pytest.raises(ValueError, match="Balmer line"):
        S.choose_recipe(["OII_3727", "OIII_5008"])
    # Case B: Hgamma's constant is log C(Halpha) + log(2.86 / 0.468)
    assert np.isclose(S.log_c_line("Hgamma", 41.27), 41.27 - np.log10(2.86 / 0.468))


# ---- Halpha/Hbeta reddening (sfr.json reddening) --------------------------------

def test_reddening_recovers_the_injected_ebv_and_flags():
    hb, ha = reddened_lines(0.25, snr_hb=30.0, snr_2=30.0)
    red = stage.reddening(["Hbeta", "Halpha"], np.column_stack([hb, ha]), {}, 3.0)
    assert red["lines"] == ["Halpha", "Hbeta"] and red["flag"] == "ok"
    assert red["ebv"]["p50"] == pytest.approx(0.25, abs=0.02)
    assert red["av"]["p50"] == pytest.approx(4.05 * red["ebv"]["p50"])
    assert red["ratio_case_b"] == pytest.approx(2.86) and red["p_below_case_b"] < 0.01
    hb, ha = reddened_lines(0.25, snr_hb=2.0)
    assert stage.reddening(["Hbeta", "Halpha"], np.column_stack([hb, ha]), {}, 3.0)["flag"] == "low_snr"
    hb, ha = reddened_lines(-0.3, snr_hb=40.0, snr_2=40.0)                 # ratio well below Case B
    low = stage.reddening(["Hbeta", "Halpha"], np.column_stack([hb, ha]), {}, 3.0)
    assert low["flag"] == "unphysical" and low["ebv"]["p50"] < 0          # unfloored
    assert stage.reddening(["Hbeta", "Hgamma"], np.column_stack([hb, ha]), {}, 3.0) is None
    assert stage.reddening(["Hbeta", "Halpha"], np.column_stack([hb, ha]), {"Hbeta": "Halpha"}, 3.0) is None


def test_the_stage_reports_reddening_even_with_sed_dust(tmp_path):
    ctx = make_context(tmp_path, "\nsfr: {dust: sed}\n")
    hb, ha = reddened_lines(0.2)
    write_inputs(ctx, ["Hbeta", "Halpha"], np.column_stack([hb, ha]))
    summary = stage.run(ctx)
    out = json.load(open(str(ctx.product("summary"))))
    assert out["dust"]["method"] == "sed"
    assert out["reddening"]["ebv"]["p50"] == pytest.approx(0.2, abs=0.03)
    assert summary["ebv_flag"] == "ok"
    (tmp_path / "b").mkdir()
    ctx2 = make_context(tmp_path / "b")
    write_inputs(ctx2, ["Hbeta", "OIII_5008"], np.column_stack([hb, 3 * hb]))
    stage.run(ctx2)
    assert json.load(open(str(ctx2.product("summary"))))["reddening"] is None


def test_snr_decisions_use_the_measured_flux(tmp_path):
    """Absorption added by calib_lines must not lift a weak line past a S/N threshold."""
    ctx = make_context(tmp_path)
    hb, hg = reddened_lines(0.1, snr_hb=20.0, snr_2=2.0, second="Hgamma")
    flux = np.column_stack([hb, hg])
    write_inputs(ctx, ["Hbeta", "Hgamma"], flux)
    p = ctx.product("posteriors", stage="calib_lines")
    with np.load(str(p)) as d:
        post = {k: d[k] for k in d.files}
    added = np.zeros_like(flux)
    added[:, 1] = 2.0 * np.median(hg)                      # Hgamma "S/N" would be ~6
    post.update(flux_uncorrected=flux, flux_absorption=added, flux=flux + added)
    np.savez(p, **post)
    stage.run(ctx)
    out = json.load(open(str(ctx.product("summary"))))
    assert out["dust"]["snr_candidates"]["Hgamma"] == pytest.approx(S.snr(hg))
    assert out["dust"]["method"] == "none"                 # Hgamma's measured S/N is ~2 < 3


def test_reddening_flags_an_extrapolated_calibration():
    hb, ha = reddened_lines(0.25, snr_hb=30.0, snr_2=30.0)
    flux = np.column_stack([hb, ha])
    red = stage.reddening(["Hbeta", "Halpha"], flux, {}, 3.0, extrapolated=["Halpha", "OIII_5008"])
    assert red["flag"] == "ok+extrapolated" and red["calib_extrapolated"] == ["Halpha"]
    post = {"domain": np.array([5000.0, 9000.0]), "wave_obs_vac": np.array([6400.0, 9183.0]),
            "calib": np.full((3, 2), 0.9)}
    assert stage.calib_extrapolated(post, ["Hbeta", "Halpha"]) == ["Halpha"]
    post["calib"] = np.ones((3, 2))                                   # identity calibration
    assert stage.calib_extrapolated(post, ["Hbeta", "Halpha"]) == []


def test_upper_limit_with_no_positive_flux_draw_uses_the_distance_factor():
    """An undetected line whose draws are all <= 0 still gets a limit (3 x half the 16-84 range),
    with the luminosity scale from ``dist``; with positive draws the draws set it, as before."""
    import numpy as np
    from markhor import sfr as S
    rng = np.random.default_rng(0)
    dist = 41.0                                       # log10 L of a unit flux
    neg = -np.abs(rng.normal(1e-17, 2e-18, 4000))     # every draw negative
    logl = np.full(neg.size, np.nan)
    a = np.zeros(neg.size)
    with pytest.raises(ValueError):
        S.sfr_upper_limit(neg, logl, "Halpha", -41.27, a)
    lim = S.sfr_upper_limit(neg, logl, "Halpha", -41.27, a, dist=dist)
    width = 0.5 * (np.percentile(neg, 84) - np.percentile(neg, 16))
    assert np.isclose(lim["flux"], 3.0 * width)
    assert np.isclose(lim["loglum"], np.log10(3.0 * width) + dist)
    pos = rng.normal(1e-17, 2e-17, 4000)
    lp = np.where(pos > 0, np.log10(np.where(pos > 0, pos, 1.0)) + dist, np.nan)
    a1 = S.sfr_upper_limit(pos, lp, "Halpha", -41.27, a)
    a2 = S.sfr_upper_limit(pos, lp, "Halpha", -41.27, a, dist=dist + 5.0)   # draws win
    assert np.isclose(a1["loglum"], a2["loglum"])
