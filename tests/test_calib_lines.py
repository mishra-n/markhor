"""calib_lines: legacy pairing, calibration factor, luminosities and the stage products."""

import json
import textwrap
from pathlib import Path

import numpy as np
import pytest

from markhor.config import MARKHOR_ROOT, load_config, load_settings
from markhor.context import Context
from markhor.cosmo import flux_to_luminosity, get_cosmology
from markhor.layout import Layout
from markhor.lines import observed_wavelength
from markhor.stages import calib_lines as CL

DOMAIN = (4750.0, 9000.0)
TARGET = """
    target: {name: T, ra: 10.0, dec: -20.0, z: 0.5}
    paths: {data_dir: /data}
    muse: {cube: cube.fits, wave_medium: air}
    segmap: {file: seg.fits}
    bands:
      - {key: g, image: g.fits, filter_curve: markhor:filters/decam_g.txt,
         flux_method: dn_over_exptime, mag_method: zeropoint, zp: 25.0}
    calib_lines: {balmer_absorption: none}
"""


def legacy_chebyshev(wave, coeffs, wave_min, wave_max):
    """calibrate_emission_lines.py:37-56, verbatim algorithm."""
    x = 2.0 * (wave - wave_min) / (wave_max - wave_min) - 1.0
    t_prev, result = 1.0, coeffs[0]
    t_curr = x
    if len(coeffs) > 1:
        result = result + coeffs[1] * t_curr
    for n in range(2, len(coeffs)):
        t_next = 2.0 * x * t_curr - t_prev
        result = result + coeffs[n] * t_next
        t_prev, t_curr = t_curr, t_next
    return result


def synthetic_inputs(n_chain=400, n_calib=150, order=1, seed=3):
    rng = np.random.default_rng(seed)
    lines = ["Hdelta", "Hbeta", "OIII_4960", "OIII_5008"]
    flux = np.column_stack([rng.normal(5e-18, 1e-18, n_chain), rng.normal(2.5e-17, 1.5e-18, n_chain),
                            np.zeros(n_chain), rng.normal(1e-16, 4e-18, n_chain)])
    flux[:, 2] = flux[:, 3] / 2.98
    coefs = np.zeros((n_calib, order + 1))
    coefs[:, 0] = rng.normal(1.0, 0.03, n_calib)
    coefs[:, 1:] = rng.normal(0.0, 0.02, (n_calib, order))
    return lines, flux, coefs


def test_draw_pairs_follow_the_legacy_order():
    rng = np.random.default_rng(42)
    want_chain = rng.integers(0, 3000, size=500)
    want_calib = rng.integers(0, 250, size=500)
    got_chain, got_calib = CL.draw_pairs(3000, 250, 500, 42)
    assert np.array_equal(got_chain, want_chain) and np.array_equal(got_calib, want_calib)


@pytest.mark.parametrize("order", [1, 3])
def test_calibrate_matches_the_legacy_loop(order):
    lines, flux, coefs = synthetic_inputs(order=order)
    wave = np.array([observed_wavelength(n, 0.5, "vacuum") for n in lines])
    d = CL.calibrate(flux, coefs, DOMAIN, wave, n_draws=300, seed=7)
    for i in range(0, 300, 37):
        c = coefs[d["calib_index"][i]]
        for j in range(len(lines)):
            want = flux[d["chain_index"][i], j] * legacy_chebyshev(wave[j], c, *DOMAIN)
            assert np.isclose(d["flux"][i, j], want, rtol=1e-12)
    assert np.array_equal(d["flux_raw"], flux[d["chain_index"]])


def test_identity_calibration_and_reproducibility():
    lines, flux, _ = synthetic_inputs()
    wave = np.array([observed_wavelength(n, 0.5, "vacuum") for n in lines])
    d = CL.calibrate(flux, [[1.0, 0.0]], DOMAIN, wave, n_draws=200, seed=1)
    assert np.array_equal(d["flux"], d["flux_raw"])
    _, _, coefs = synthetic_inputs()
    a = CL.calibrate(flux, coefs, DOMAIN, wave, n_draws=200, seed=5)
    b = CL.calibrate(flux, coefs, DOMAIN, wave, n_draws=200, seed=5)
    assert np.array_equal(a["flux"], b["flux"])


def test_log_luminosity_is_nan_for_non_positive_flux():
    out = CL.log_luminosity(np.array([1e40, 0.0, -1e39]))
    assert np.isclose(out[0], 40.0) and np.isnan(out[1:]).all()


# ---- the stage ------------------------------------------------------------------

def make_context(tmp_path, stage, target=TARGET, extra_settings=""):
    settings = tmp_path / "settings.yaml"
    settings.write_text(textwrap.dedent("""
        envs: {{fitting: python}}
        output_root: {}
        read_only_roots: [/nonexistent/raw]
    """.format(tmp_path / "runs")) + textwrap.dedent(extra_settings))
    tfile = tmp_path / "t.yaml"
    tfile.write_text(textwrap.dedent(target))
    cfg = load_config(tfile)
    st = load_settings(settings)
    return Context(cfg, st, Layout(cfg, st), stage)


def write_upstream(ctx, lines, flux, coefs, tied=None, domain=DOMAIN):
    np.savez(ctx.product("chain", stage="linefit"), samples=flux, labels=np.array(lines),
             lines=np.array(lines), line_flux=flux, sigma_v=np.full(len(flux), 50.0),
             dz=np.zeros(len(flux)), z=ctx.cfg.z, medium="air", lsf="muse_udf", config_json="{}",
             tied_json=json.dumps(tied or {}))
    np.savez(ctx.product("calib", stage="sed_products"), coefs=coefs, domain=np.asarray(domain),
             medium="vacuum")


def read_table(path):
    # Imported late: in the fitting env without LD_LIBRARY_PATH, pandas imported before
    # astropy/scipy loads the too-old system libstdc++ and breaks later imports.
    import pandas as pd
    return pd.read_csv(path)


def test_stage_writes_the_products_md_schema(tmp_path):
    ctx = make_context(tmp_path, "calib_lines")
    lines, flux, coefs = synthetic_inputs()
    write_upstream(ctx, lines, flux, coefs, tied={"OIII_4960": ["OIII_5008", 1 / 2.98]})
    summary = CL.run(ctx)

    table = read_table(ctx.product("table"))
    for col in ["line", "wave_obs", "calib_p50", "flux_p16", "flux_p50", "flux_p84",
                "loglum_p16", "loglum_p50", "loglum_p84", "snr"]:
        assert col in table.columns
    assert list(table["line"]) == lines
    assert np.allclose(table["wave_obs"], [observed_wavelength(n, 0.5, "air") for n in lines])
    assert table.set_index("line").loc["OIII_4960", "tied_to"] == "OIII_5008"

    with np.load(ctx.product("posteriors"), allow_pickle=False) as d:
        assert [str(x) for x in d["lines"]] == lines
        assert d["flux"].shape == d["loglum"].shape == (CL.N_DRAWS, len(lines))
        assert int(d["n_calib"]) == len(coefs) and d["calib_index"].max() < len(coefs)
        lum = flux_to_luminosity(get_cosmology(ctx.cfg.cosmology), 0.5, d["flux"])
        assert np.allclose(d["loglum"], np.log10(lum))
        assert np.allclose(d["flux"], d["flux_raw"] * d["calib"])
        # percentiles in the table come from these draws
        j = lines.index("Hbeta")
        assert np.isclose(table.loc[j, "flux_p50"], np.percentile(d["flux"][:, j], 50))
        assert np.isclose(table.loc[j, "loglum_p50"], np.log10(np.percentile(lum[:, j], 50)))
    assert summary["n_calib"] == len(coefs) and summary["extrapolated"] == []


def test_stage_flags_lines_outside_the_calib_domain(tmp_path):
    ctx = make_context(tmp_path, "calib_lines")
    lines, flux, coefs = synthetic_inputs()
    write_upstream(ctx, lines, flux, coefs, domain=(7000.0, 9000.0))
    summary = CL.run(ctx)
    table = read_table(ctx.product("table")).set_index("line")
    assert bool(table.loc["Hdelta", "calib_extrapolated"])
    assert not bool(table.loc["OIII_5008", "calib_extrapolated"])
    assert "Hdelta" in summary["extrapolated"]


def test_constant_calibration_is_never_extrapolated(tmp_path):
    ctx = make_context(tmp_path, "calib_lines")
    lines, flux, _ = synthetic_inputs()
    write_upstream(ctx, lines, flux, np.ones((20, 1)), domain=(0.0, 1.0))
    assert CL.run(ctx)["extrapolated"] == []
    with np.load(ctx.product("posteriors")) as d:
        assert np.array_equal(d["flux"], d["flux_raw"])


# ---- stellar Balmer absorption (calib_lines.balmer_absorption: sed) --------------

def write_absorption(ctx, n_calib, names=("Hdelta", "Hbeta", "OIII_5008"), balmer=(True, True, False)):
    """A synthetic sed_products/stellar_absorption.npz: row k misses k x 1e-19 (x 1, 2, 3 per line)."""
    rows = np.arange(n_calib, dtype=float)[:, None] * 1e-19 * np.array([1.0, 2.0, 3.0])
    np.savez(ctx.product("absorption", stage="sed_products"), lines=np.array(names),
             balmer=np.array(balmer), flux_missed=rows, ew_obs=np.full(rows.shape, 1.5),
             continuum=np.full(rows.shape, 1e-18), chain_index=np.arange(n_calib), z=np.float64(0.5))


def test_stage_adds_the_stellar_absorption_to_balmer_lines(tmp_path):
    ctx = make_context(tmp_path, "calib_lines", target=TARGET.replace(
        "calib_lines: {balmer_absorption: none}", "calib_lines: {balmer_absorption: sed}"))
    lines, flux, coefs = synthetic_inputs()
    write_upstream(ctx, lines, flux, coefs, tied={"OIII_4960": ["OIII_5008", 1 / 2.98]})
    with pytest.raises(Exception, match="absorption"):
        CL.run(ctx)                                   # sed needs the product: rerun sed_products
    write_absorption(ctx, len(coefs))
    summary = CL.run(ctx)
    assert summary["balmer_absorption"] == "sed"
    assert summary["ew_abs_rest"]["Hbeta"][1] == pytest.approx(1.5 / 1.5)
    with np.load(ctx.product("posteriors"), allow_pickle=False) as d:
        k = d["calib_index"]
        add = d["flux_absorption"]
        assert np.allclose(add[:, lines.index("Hdelta")], k * 1e-19)
        assert np.allclose(add[:, lines.index("Hbeta")], k * 2e-19)
        assert np.all(add[:, lines.index("OIII_5008")] == 0)       # not a Balmer line
        assert np.all(add[:, lines.index("OIII_4960")] == 0)       # not in the product
        assert np.allclose(d["flux"], d["flux_uncorrected"] + add)
        assert np.allclose(d["flux_uncorrected"], d["flux_raw"] * d["calib"])
        assert str(d["balmer_absorption"]) == "sed"
    table = read_table(ctx.product("table")).set_index("line")
    assert table.loc["Hbeta", "ew_abs_rest_p50"] == pytest.approx(1.0)
    assert table.loc["OIII_5008", "absorption_p50"] == 0.0


def test_absorption_rows_must_match_the_calibration_samples(tmp_path):
    ctx = make_context(tmp_path, "calib_lines")
    write_absorption(ctx, 10)
    with pytest.raises(ValueError, match="rerun sed_products"):
        CL.stellar_absorption(ctx.product("absorption", stage="sed_products"), ["Hbeta"],
                              np.array([0, 1]), 11)


def test_no_fitted_spectrum_means_no_absorption(tmp_path):
    ctx = make_context(tmp_path, "calib_lines", target=TARGET.replace(
        "calib_lines: {balmer_absorption: none}", "calib_lines: {balmer_absorption: sed}"))
    lines, flux, _ = synthetic_inputs()
    write_upstream(ctx, lines, flux, np.ones((20, 1)), domain=(0.0, 1.0))
    assert CL.run(ctx)["balmer_absorption"] == "none"


FIXED = "\n    muse_calib: {mode: fixed, fixed: 1.275}\n"


def test_fixed_calibration_config_checks_and_hash(tmp_path):
    from markhor.config import ConfigError
    from markhor.registry import config_keys
    for sub in "abc":
        (tmp_path / sub).mkdir()
    base = make_context(tmp_path / "a", "calib_lines").cfg
    fixed = make_context(tmp_path / "b", "calib_lines", target=TARGET + FIXED).cfg
    assert "muse_calib" not in config_keys("calib_lines", base)   # the default changes no hash
    assert "muse_calib" in config_keys("calib_lines", fixed)
    assert "muse_calib" not in config_keys("sfr", fixed)
    with pytest.raises(ConfigError, match="muse_calib"):
        make_context(tmp_path / "c", "calib_lines", target=TARGET + "\n    muse_calib: {mode: fixed}\n")
