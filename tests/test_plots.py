"""markhor.plots and the figure stage.

The tests use synthetic products and render without LaTeX. The environment panel is drawn where
its module is part of the distribution.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt       # the Agg backend comes from conftest (MPLBACKEND)
import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from markhor.config import MARKHOR_ROOT, load_config, load_settings
from markhor.context import Context
from markhor.cosmo import get_cosmology
from markhor.layout import Layout
from markhor.lines import LINES, lsf_sigma, observed_wavelength
from markhor import optional
from markhor.plots import cutouts, lines_panel, sed, sfms, style, summary

# the environment panel belongs to the environment stage, which is not in every distribution
environment = optional.maybe("markhor.plots.environment")

C_KMS = 299792.458

RA, DEC, Z = 150.0, 2.0, 0.3


# ---------------------------------------------------------------------------
# synthetic target and products
# ---------------------------------------------------------------------------

def _wcs(ra, dec, scale_arcsec, n):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [ra, dec]
    w.wcs.crpix = [n / 2.0 + 0.5, n / 2.0 + 0.5]
    w.wcs.cdelt = [-scale_arcsec / 3600.0, scale_arcsec / 3600.0]
    return w


def _blob_image(n, scale, fwhm_arcsec=1.0, seed=0):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n] - (n - 1) / 2.0
    sig = fwhm_arcsec / 2.355 / scale
    return 50.0 * np.exp(-0.5 * (x ** 2 + y ** 2) / sig ** 2) + rng.normal(0, 1, (n, n))


TARGET_YAML = """
    target: {{name: T, ra: {ra}, dec: {dec}, z: {z}}}
    paths: {{data_dir: {data}}}
    muse: {{cube: cube.fits}}
    segmap: {{file: seg.fits}}
    bands:
      - {{key: g, label: 'Cam $g$', image: g.fits, filter_curve: markhor:filters/decam_g.txt,
         flux_method: dn_over_exptime, mag_method: zeropoint, zp: 25.0}}
      - {{key: r, label: 'Cam $r$', image: r.fits, filter_curve: markhor:filters/decam_r.txt,
         flux_method: dn_over_exptime, mag_method: zeropoint, zp: 25.0}}
      - {{key: F814W_HST, label: 'HST $F814W$', image: f.fits, hdu: SCI, space: true,
         filter_curve: markhor:filters/acs_wfc_f814w.txt, flux_method: as_is,
         mag_method: photflam}}
    astrometry: {{reference: r}}
"""


@pytest.fixture
def target(tmp_path):
    """A three-band synthetic target: config plus images on different grids."""
    data = tmp_path / "data"
    data.mkdir()
    for key, scale, n in (("g", 0.25, 100), ("r", 0.2, 120)):
        ra = RA + (0.3 / 3600.0 if key == "g" else 0.0)       # g on a slightly shifted grid
        w = _wcs(ra, DEC, scale, n)
        fits.PrimaryHDU(_blob_image(n, scale), header=w.to_header()).writeto(data / (key + ".fits"))
    w = _wcs(RA, DEC, 0.05, 300)
    fits.HDUList([fits.PrimaryHDU(),
                  fits.ImageHDU(_blob_image(300, 0.05, 0.3), header=w.to_header(), name="SCI")]
                 ).writeto(data / "f.fits")
    p = tmp_path / "T.yaml"
    p.write_text(textwrap.dedent(TARGET_YAML.format(ra=RA, dec=DEC, z=Z, data=data)))
    return load_config(p)


OFFSETS = {"reference": "r", "detect_band": "F814W_HST", "muse": None, "offsets": {
    "g": {"dra_arcsec": 0.3, "ddec_arcsec": -0.2, "dra_err": 0.01, "ddec_err": 0.01,
          "n_sources": 40, "source": "measured"},
    "r": {"dra_arcsec": 0.0, "ddec_arcsec": 0.0, "dra_err": 0.0, "ddec_err": 0.0,
          "n_sources": 40, "source": "reference"},
    "F814W_HST": {"dra_arcsec": 0.06, "ddec_arcsec": -0.14, "dra_err": 0.01, "ddec_err": 0.01,
                  "n_sources": 40, "source": "measured"}}}


def _sed_panel(cfg, keys=None):
    keys = keys or cfg.sed_band_keys
    wave = np.linspace(3800.0, 25000.0, 3000)
    flux = 1e-18 * (wave / 5000.0) ** -1.5
    bw = np.arange(4900.0, 9200.0, 300.0)
    bf = 1e-18 * (bw / 5000.0) ** -1.5 * (1 + 0.05 * np.sin(bw))
    piv = np.array([sed.load_filter(cfg.band(k).filter_curve).pivot for k in keys])
    phot_y = 1e-18 * (piv / 5000.0) ** -1.5
    return {
        "model_wave": wave, "model_flux": flux, "bin_width": np.float64(300.0),
        "band_wave": wave, "band_p16": 0.95 * flux, "band_p84": 1.05 * flux,
        "bw": bw, "bf": bf, "be": 0.05 * bf, "model_at_bw": np.interp(bw, wave, flux),
        "model_bw_err_lo": 0.02 * bf, "model_bw_err_hi": -0.001 * bf,
        "phot_x": piv, "phot_y": phot_y, "phot_err": 0.05 * phot_y,
        "phot_idx": np.arange(len(keys)), "model_at_phot": 1.01 * phot_y,
        "model_phot_err_lo": 0.03 * phot_y, "model_phot_err_hi": 0.03 * phot_y,
    }


CHAIN_LINES = ["Hbeta", "OIII_4960", "OIII_5008"]
TRUTH = {"cont": 0.5e-18, "sigma_v": 50.0, "dz": 1e-5, "flux_Hbeta": 4e-17,
         "flux_OIII_5008": 1.2e-16}


def fake_evaluate(chain, wave, theta=None):
    """A stand-in for markhor.linefit.model.evaluate on the synthetic chain."""
    labels = [str(x) for x in np.atleast_1d(chain["labels"])]
    if theta is None:
        theta = np.median(np.asarray(chain["samples"]), axis=0)
    p = dict(zip(labels, np.asarray(theta, dtype=float)))
    tied = json.loads(str(chain["tied_json"]))
    wave = np.asarray(wave, dtype=float)
    cont = np.full_like(wave, p["cont"])
    model = cont.copy()
    for name in [str(x) for x in np.atleast_1d(chain["lines"])]:
        flux = p["flux_" + tied[name][0]] * tied[name][1] if name in tied else p["flux_" + name]
        mu = observed_wavelength(name, float(chain["z"]) + p["dz"], str(chain["medium"]))
        s = np.hypot(p["sigma_v"] / C_KMS * mu, lsf_sigma(mu))
        model = model + flux / (s * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((wave - mu) / s) ** 2)
    return model, cont


def _chain(n=400, seed=1):
    rng = np.random.default_rng(seed)
    labels = list(TRUTH)
    samples = np.column_stack([TRUTH[k] * (1 + 0.05 * rng.standard_normal(n)) if k != "dz"
                               else TRUTH[k] + 2e-6 * rng.standard_normal(n) for k in labels])
    tied = {"OIII_4960": ["OIII_5008", 1.0 / 2.98]}
    return {"samples": samples, "labels": np.array(labels), "lines": np.array(CHAIN_LINES),
            "line_flux": np.column_stack([samples[:, 3], samples[:, 4] / 2.98, samples[:, 4]]),
            "sigma_v": samples[:, 1], "dz": samples[:, 2], "z": np.float64(Z),
            "medium": np.array("air"), "lsf": np.array("muse_udf"),
            "config_json": np.array("{}"), "tied_json": np.array(json.dumps(tied))}


def _spectrum(chain, seed=2):
    wave = np.arange(4750.0, 9350.0, 1.25)
    truth = np.array([TRUTH[k] for k in np.atleast_1d(chain["labels"])])
    model, _ = fake_evaluate(chain, wave, truth)
    err = np.full_like(wave, 0.3e-18)
    return wave, model + np.random.default_rng(seed).normal(0, 0.3e-18, wave.size), err


def _environment():
    """A synthetic environment product (arrays, meta), or (None, None) without the environment module."""
    if environment is None:
        return None, None
    arrays = {"dra_outer_kpc": np.array([-0.8, 197.7, -151.1, -284.6, 1200.0]),
              "ddec_outer_kpc": np.array([0.9, 483.6, -695.3, 613.8, 30.0]),
              "dv_outer": np.array([0.0, 123.9, 44.4, 27.6, -300.0]),
              "logmstar_outer": np.array([8.4, 10.6, np.nan, 9.1, 9.0]),
              "rvir_outer": np.array([80.0, 180.0, np.nan, 100.0, 90.0])}
    arrays["size_mass_outer"] = environment.marker_areas(arrays)
    meta = {"qso_dx_kpc": -3.9, "qso_dy_kpc": -94.7, "target_field": "X"}
    return arrays, meta


def _sfr():
    pct = lambda lo, mid, hi: {"p16": lo, "p50": mid, "p84": hi}  # noqa: E731
    return {"recipe": "hbeta", "line": "Hbeta",
            "logsfr_line": pct(-0.52, -0.24, 0.04), "logsfr_sed": pct(-0.22, -0.13, 0.04),
            "logmstar": pct(8.3, 8.4, 8.5),
            "main_sequence": {"relation": "custom", "sigma": 0.47,
                              "coefficients": {"a": 0.83, "b": -0.79, "c": 2.22,
                                               "logm0": 8.5, "z0": 0.55}}}


def _write_products(ctx, cfg):
    """Every product the figure stage reads, written where the layout puts them."""
    with open(str(ctx.product("offsets", "astrometry")), "w") as fh:
        json.dump(OFFSETS, fh)
    np.savez(str(ctx.product("panel", "sed_products")), **_sed_panel(cfg))
    chain = _chain()
    np.savez(str(ctx.product("chain", "linefit")), **chain)
    wave, flux, err = _spectrum(chain)
    cols = [fits.Column(name=n, format="D", array=a) for n, a in
            (("WAVE", wave), ("FLUX", flux), ("ERR", err))]
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols, name="SPECTRUM")]
                 ).writeto(str(ctx.product("spectrum", "spectrum")))
    arrays, meta = _environment()
    if arrays is not None:
        np.savez(str(ctx.product("data", "environment")), meta_json=np.array(json.dumps(meta)),
                 **arrays)
    with open(str(ctx.product("summary", "sfr")), "w") as fh:
        json.dump(_sfr(), fh)


def _context(cfg, tmp_path, stage="figure"):
    s = tmp_path / "settings.yaml"
    s.write_text("envs: {{fitting: {py}}}\noutput_root: {out}\n"
                 "read_only_roots: [/nonexistent/raw]\n"
                 .format(py=sys.executable, out=tmp_path / "runs"))
    settings = load_settings(s)
    return Context(cfg, settings, Layout(cfg, settings), stage)


def _media_box(path):
    m = re.search(rb"/MediaBox \[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\]",
                  Path(path).read_bytes())
    return tuple(float(v) for v in m.groups())


@pytest.fixture
def no_tex(monkeypatch):
    """Render the summary without LaTeX (fast); the layout and every artist are the same."""
    real = summary.render_summary
    def render(data, out, usetex=True, dpi=300):
        return real(data, out, usetex=False, dpi=72)
    monkeypatch.setattr(summary, "render_summary", render)


# ---------------------------------------------------------------------------
# style
# ---------------------------------------------------------------------------


def test_apj_style_is_scoped_and_scaled():
    before = plt.rcParams["font.size"], plt.rcParams["text.usetex"]
    with style.apj_style(usetex=False):
        assert plt.rcParams["font.size"] == style.pt(6) == 12.0
        assert plt.rcParams["text.usetex"] is False
    assert (plt.rcParams["font.size"], plt.rcParams["text.usetex"]) == before
    assert style.FIG_W == 14.2 and style.FIG_H == 12.0
    assert style.area(0.5) == 2.0


def test_interior_ticks_and_tex_escape():
    fig, ax = plt.subplots()
    style.interior_ticks(ax, labelsize=7)
    t = ax.xaxis.get_major_ticks()[0]
    assert t.tick2line.get_visible() and t.label1.get_fontsize() == 7
    plt.close(fig)
    assert style.tex_escape("H_FOURSTAR 50%") == r"H\_FOURSTAR 50\%"


# ---------------------------------------------------------------------------
# labels and data reductions
# ---------------------------------------------------------------------------

def test_filter_letters_reproduce_legacy_labels():
    legacy = {"LDSS3 $g$": "$g$", "IMACS $r$": "$r$", "LDSS3 $i$": "$i$", "LDSS3 $z$": "$z$",
              "FourStar $H$": "$H$", "HST ACS $F814W$": "$F814W$"}
    for label, want in legacy.items():
        assert sed.short_band_label(label, "x") == want
    assert sed.short_band_label("Ks", "K_s") == r"$\mathrm{Ks}$"
    assert sed.short_band_label(None, "K_s") == r"$\mathrm{K\_s}$"


def test_line_labels():
    legacy = {"NeIII_3869": r"$[ \rm{Ne III} ] \, \lambda3869$",
              "OIII_4960": r"$[ \rm{O III} ] \,  \lambda4960$",
              "OIII_5008": r"$[ \rm{O III} ]\, \lambda5008$",
              "Hbeta": r"$ \rm{H}\beta$", "Hdelta": r"$ \rm{H}\delta$"}
    for name, want in legacy.items():
        assert lines_panel.line_label(name) == want
    for name in LINES:
        lab = lines_panel.line_label(name)
        assert lab.startswith("$") and lab.endswith("$") and lab.count("$") == 2
    assert lines_panel.line_label("FeII_2600") == r"$\rm{FeII} \, \lambda2600$"


def test_panel_lines_bluest_first_or_as_configured():
    chain = {"lines": np.array(["OIII_5008", "Halpha", "Hbeta", "OIII_4960", "NII_6585",
                                "Hdelta", "SII_6718"])}
    assert lines_panel.panel_lines(chain) == ["Hdelta", "Hbeta", "OIII_4960", "OIII_5008", "Halpha"]
    assert lines_panel.panel_lines(chain, ["Halpha", "Hbeta"]) == ["Halpha", "Hbeta"]


def test_oii_doublet_panel_label_and_centre():
    fitted = ["OII_3727", "OII_3729", "Hbeta"]
    assert lines_panel.panel_members("OII_3727", fitted) == ["OII_3727", "OII_3729"]
    assert lines_panel.panel_label("OII_3727", fitted) == \
        r"$[ \rm{O II} ] \, \lambda\lambda3727,3729$"
    assert lines_panel.panel_label("OII_3727", ["OII_3727"]) == lines_panel.line_label("OII_3727")
    assert lines_panel.panel_label("Hbeta", fitted) == lines_panel.line_label("Hbeta")
    chain = {"samples": np.zeros((10, 2)), "lines": np.array(fitted), "z": np.float64(Z),
             "dz": np.zeros(10), "medium": np.array("air")}
    wave = np.arange(4700.0, 5000.0, 1.25)
    flat = lambda ch, w, theta=None: (np.zeros_like(w), np.zeros_like(w))   # noqa: E731
    d = lines_panel.compute_emission_line_panel_data(
        wave, np.zeros_like(wave), np.ones_like(wave), chain, ["OII_3727"], evaluate=flat,
        n_samples=5)[0]
    want = 0.5 * (observed_wavelength("OII_3727", Z, "air")
                  + observed_wavelength("OII_3729", Z, "air"))
    assert d["center"] == pytest.approx(want) and "3727,3729" in d["label"]


def _ism(bimodal=False, limit=False):
    pct = lambda lo, mid, hi: {"p16": lo, "p50": mid, "p84": hi}  # noqa: E731
    met = {"available": True, "indices_used": ["R3", "N2", "S2"],
           "limits_used": ["N2"] if limit else [], "oh12": pct(8.00, 8.12, 8.22),
           "bimodal": bimodal,
           "branches": ([{"oh12": 7.61, "weight": 0.61}, {"oh12": 8.31, "weight": 0.39}]
                        if bimodal else [{"oh12": 8.12, "weight": 1.0}])}
    cls = {"nii_bpt": {"available": True, "class": "SF", "fraction": 0.98,
                       "flags": ["limit"] if limit else []},
           "sii_bpt": {"available": False, "reason": "no [SII]"},
           "mex": {"available": True, "class": "SF", "fraction": 0.91, "flags": []}}
    return {"metallicity": met, "classification": cls}


def test_ism_annotation_text():
    lines = sfms.ism_annotation_lines(_ism())
    assert lines == [r"$12+\log(\mathrm{O/H}) = 8.12^{+0.10}_{-0.12}$ (R3, N2, S2)",
                     r"[NII]-BPT: SF $0.98$ $\cdot$ MEx: SF $0.91$"]
    lines = sfms.ism_annotation_lines(_ism(bimodal=True, limit=True))
    assert lines[0] == r"$12+\log(\mathrm{O/H})$ (R3, N2 lim., S2, bimodal):"
    assert lines[1] == "$7.61$ (w $= 0.61$) or $8.31$ (w $= 0.39$)"
    assert lines[2].startswith("[NII]-BPT: SF $0.98$ (lim.)")
    assert sfms.ism_annotation_lines({"metallicity": {"available": False},
                                      "classification": {}}) == []
    assert sfms.ism_annotation_lines(None) == []


def test_ism_annotation_on_the_sfms_panel():
    fig, ax = plt.subplots(figsize=(4.4, 3.5))
    sfms.draw_sfms_panel(ax, _sfr(), 0.57)
    lo, hi = ax.get_ylim()
    t = sfms.draw_ism_annotation(ax, _ism(bimodal=True), fontsize=8)
    assert t is not None and t.get_text().count("\n") == 2
    lo2, hi2 = ax.get_ylim()
    assert lo2 == lo and hi2 > hi                                # room made above the data
    assert sfms.draw_ism_annotation(ax, {}) is None
    plt.close(fig)


def test_sfms_mass_range_follows_the_target():
    assert sfms.auto_logm_range((7.0, 9.5), {"p16": 8.36, "p50": 8.43, "p84": 8.52}) == (7.0, 9.5)
    lo, hi = sfms.auto_logm_range((7.0, 9.5), {"p16": 6.7, "p50": 6.8, "p84": 6.95})
    assert lo == pytest.approx(6.4) and hi == 9.5
    assert sfms.auto_logm_range((7.0, 9.5), {"p16": 9.6, "p50": 9.7, "p84": 9.9})[1] == \
        pytest.approx(10.2)
    assert sfms.auto_logm_range((7.0, 9.5), None) == (7.0, 9.5)
    low = dict(_sfr(), logmstar={"p16": 6.7, "p50": 6.8, "p84": 6.95})
    fig, ax = plt.subplots()
    sfms.draw_sfms_panel(ax, low, 0.08, logm_range=(7.0, 9.5))
    assert ax.get_xlim() == pytest.approx((6.4, 9.5))
    plt.close(fig)


def test_line_panel_data_is_centred_seeded_and_brackets_the_fit():
    chain = _chain()
    wave, flux, err = _spectrum(chain)
    kw = dict(half_width=10.0, evaluate=fake_evaluate, n_samples=50)
    a = lines_panel.compute_emission_line_panel_data(wave, flux, err, chain, CHAIN_LINES, **kw)
    b = lines_panel.compute_emission_line_panel_data(wave, flux, err, chain, CHAIN_LINES, **kw)
    for d, e, name in zip(a, b, CHAIN_LINES):
        z_eff = Z + np.median(chain["dz"])
        assert d["center"] == pytest.approx(observed_wavelength(name, z_eff, "air"))
        assert np.array_equal(d["p155"], e["p155"])                    # seeded
        assert d["wave_smooth"].size == 200 and d["wave_win"].size == 16
        assert np.all(np.abs(d["wave_win"] - d["center"]) <= 10.0)
        assert np.all(d["p155"] <= d["p845"])
        peak = np.argmax(d["best_fit"])
        assert d["p155"][peak] <= d["best_fit"][peak] <= d["p845"][peak]
    vac = lines_panel.compute_emission_line_panel_data(wave, flux, err, chain, ["Hbeta"],
                                                       medium="vacuum", **kw)
    assert vac[0]["center"] - a[0]["center"] == pytest.approx(1.74, abs=0.05)   # air shift


def test_line_panels_through_the_linefit_model():
    """The panels on a chain in markhor.linefit's own format, with its evaluate()."""
    model = pytest.importorskip("markhor.linefit.model")
    if not hasattr(model, "build_spec"):
        pytest.skip("markhor.linefit.model has no build_spec")
    fit = ["Hbeta", "OIII_4960", "OIII_5008"]
    spec = model.build_spec(fit, Z, "air", "muse_udf", 50.0, True, [10.0, 500.0], 0.002, 1e-17)
    truth = {"sigma_v": 50.0, "flux_Hbeta": 4e-17, "flux_OIII_5008": 1.2e-16, "dz": 1e-5}
    theta = np.array([truth.get(k, 0.5e-18 if k.endswith("_level") else 0.0)
                      for k in spec["labels"]])
    rng = np.random.default_rng(3)
    samples = theta * (1 + 0.03 * rng.standard_normal((300, theta.size)))
    chain = {"samples": samples, "labels": np.array(spec["labels"]), "lines": np.array(fit),
             "dz": samples[:, spec["labels"].index("dz")], "z": np.array(Z),
             "medium": np.array("air"), "model_json": np.array(json.dumps(spec))}
    wave = np.arange(4750.0, 9350.0, 1.25)
    flux = model.evaluate(chain, wave, theta)[0]
    good = np.isfinite(flux)                       # NaN outside the fitted windows
    wave, flux = wave[good], flux[good]
    panels = lines_panel.compute_emission_line_panel_data(
        wave, flux, np.full_like(wave, 1e-19), chain, fit, n_samples=40)
    for d, name in zip(panels, fit):
        assert d["center"] == pytest.approx(
            observed_wavelength(name, Z + np.median(chain["dz"]), "air"))
        assert np.all(np.isfinite(d["best_fit"]))
        assert np.max(d["best_fit"]) == pytest.approx(np.max(d["flux_win"]), rel=0.1)
    assert lines_panel.auto_ylim(panels)[1] >= np.max(panels[-1]["p845"]) * 1e18


def test_auto_ylim_reproduces_the_legacy_range():
    x = np.linspace(-10, 10, 200)
    panel = {"flux_win": np.array([0.5, 25.0, 0.4]) * 1e-18, "err_win": np.full(3, 1.0e-18),
             "p155": (0.5 + 24.0 * np.exp(-x ** 2 / 2)) * 1e-18,
             "p845": (0.6 + 26.0 * np.exp(-x ** 2 / 2)) * 1e-18,
             "best_fit": (0.55 + 25.0 * np.exp(-x ** 2 / 2)) * 1e-18}
    assert lines_panel.auto_ylim([panel]) == (-2.0, 30.0)
    faint = {k: v * 0.01 for k, v in panel.items()}
    lo, hi = lines_panel.auto_ylim([faint])
    assert hi == pytest.approx(0.3) and lo == pytest.approx(-0.02)
    deep = dict(panel, best_fit=panel["best_fit"] - 5e-18)
    assert lines_panel.auto_ylim([deep])[0] < -4.5


def test_main_sequence_from_coefficients_matches_legacy_boogaard():
    logm, z = np.array([7.0, 8.4, 9.5]), 0.5717
    got, sigma = sfms.main_sequence_curve(logm, z, _sfr()["main_sequence"])
    want = 0.83 * (logm - 8.5) + 2.22 * np.log10((1 + z) / 1.55) - 0.79   # utils.boogaard_ms
    assert np.allclose(got, want) and sigma == 0.47
    sfr_mod = pytest.importorskip("markhor.sfr")
    if hasattr(sfr_mod, "main_sequence"):
        ms = {"relation": "boogaard2018", "coefficients": {}, "sigma": None}
        got, sigma = sfms.main_sequence_curve(logm, 0.4, ms)
        want, want_sigma = sfr_mod.main_sequence(logm, 0.4, "boogaard2018")
        assert np.allclose(got, want) and sigma == want_sigma


def test_sed_band_order(target):
    cfg = target
    d = _sed_panel(cfg)
    assert sed.sed_band_order(d, cfg) == ["g", "r", "F814W_HST"]
    swapped = _sed_panel(cfg, ["g", "F814W_HST", "r"])        # a fit in another order
    assert sed.sed_band_order(swapped, cfg) == ["g", "F814W_HST", "r"]
    swapped["bands"] = np.array(["g", "F814W_HST", "r"])
    assert sed.sed_band_order(swapped, cfg) == ["g", "F814W_HST", "r"]
    # sed_products records the band of each photometric point; a dropped point's band
    # keeps its config-order slot
    recorded = {k: v for k, v in _sed_panel(cfg, ["F814W_HST", "g", "r"]).items() if k != "bands"}
    keep = np.array([0, 2])
    for k in ("phot_x", "phot_y", "phot_err", "phot_idx", "model_at_phot"):
        recorded[k] = recorded[k][keep]
    recorded["phot_bands"] = np.array(["F814W_HST", "r"])
    assert sed.sed_band_order(recorded, cfg) == ["F814W_HST", "g", "r"]
    curves = sed.filter_curves(cfg, sed.sed_band_order(swapped, cfg))
    assert sed.band_order_mismatch(swapped, curves) < 1e-9
    assert sed.band_order_mismatch(swapped, sed.filter_curves(cfg, cfg.sed_band_keys)) > 0.1
    assert [c["space"] for c in curves] == [False, True, False]
    assert curves[1]["label"] == "$F814W$"


# ---------------------------------------------------------------------------
# drawing
# ---------------------------------------------------------------------------

def test_layout_keeps_the_legacy_inch_budget():
    fig = plt.figure(figsize=(style.FIG_W, style.FIG_H))
    gs_cut, gs_sed, gs_env, gs_cb, gs_line, gs_sfms = summary.build_layout(fig)

    def box(gs, i=0):
        b = gs[i].get_position(fig)
        return (b.x0 * style.FINAL_W, (1 - b.y1) * style.FINAL_H,
                b.width * style.FINAL_W, b.height * style.FINAL_H)

    x, y, w, h = box(gs_env)
    assert (w, h) == pytest.approx((2.11, 2.11)) and y == pytest.approx(1.49)
    assert x + w == pytest.approx(style.FINAL_W - summary.R_MARGIN - summary.CBAR_ROOM)
    x, y, w, h = box(gs_cut, 0)
    assert y == pytest.approx(0.22) and h == pytest.approx(1.17)
    assert box(gs_line, 0)[0] == pytest.approx(summary.LINE_LEFT)
    assert box(gs_sfms)[0] == pytest.approx(summary.SFMS_LEFT)
    sed_bottom = box(gs_sed, 1)[1] + box(gs_sed, 1)[3]
    assert sed_bottom == pytest.approx(0.22 + 1.17 + 0.10 + 0.57 + 0.04 + 1.50, abs=0.01)
    plt.close(fig)


def test_stamps_on_the_reference_grid(target):
    cfg = target
    from markhor.imaging import load_offsets
    offsets_path = Path(cfg.paths.data_dir) / "offsets.json"
    offsets_path.write_text(json.dumps(OFFSETS))
    offsets = load_offsets(offsets_path)
    stamps = cutouts.load_stamps(cfg, offsets)
    assert [s.key for s in stamps] == ["g", "r", "F814W_HST"]
    ref = cutouts.reference_wcs(cfg, offsets)
    g_raw = WCS(fits.getheader(Path(cfg.paths.data_dir) / "g.fits"))
    shift = (g_raw.wcs.crval - stamps[0].wcs.wcs.crval) * [np.cos(np.radians(DEC)) * 3600, 3600]
    assert shift == pytest.approx([0.3, -0.2])                     # CRVAL - offset
    fig = plt.figure(figsize=(9, 3))
    axes = cutouts.draw_multiband_cutouts(fig, fig.add_gridspec(1, 3), stamps, (RA, DEC), Z,
                                          get_cosmology(), ref, size_kpc=50.0,
                                          circle_radius_kpc=8.0, scalebar_kpc=20.0)
    # short titles: filter then instrument, HST filters alone
    assert [a.get_title() for a in axes] == ["$g$ Cam", "$r$ Cam", "F814W"]
    assert [s.label for s in stamps] == ["Cam $g$", "Cam $r$", "HST $F814W$"]
    kpc_per_pix = 0.2 * get_cosmology().kpc_proper_per_arcmin(Z).value / 60.0
    x0, x1 = axes[0].get_xlim()
    assert (x1 - x0) * kpc_per_pix == pytest.approx(50.0, abs=kpc_per_pix)
    from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
    bars = [[a for a in ax.artists if isinstance(a, AnchoredSizeBar)] for ax in axes]
    assert [len(b) for b in bars] == [0, 0, 2]                         # last stamp only
    plt.close(fig)


def test_each_panel_draws_standalone(target):
    cfg = target
    fig, (ax_f, ax_s) = plt.subplots(2, 1, sharex=True)
    d = _sed_panel(cfg)
    sed.draw_sed_panel(ax_s, d, xlim=(3800.0, 12000.0))
    assert ax_s.get_xlim() == pytest.approx((3800.0, 12000.0))
    assert max(ax_s.get_xticks()) <= 12000.0
    sed.draw_filter_panel(ax_f, sed.filter_curves(cfg, sed.sed_band_order(d, cfg)))
    assert [t.get_text() for t in ax_f.texts] == ["$g$", "$r$", "$F814W$"]
    ys = [t.get_position()[1] for t in ax_f.texts]
    assert ys[2] / ys[1] < 0.9                                     # F814W, overlapping r, sits lower
    fig.canvas.draw()
    _no_overlap([t.get_window_extent(fig.canvas.get_renderer()) for t in ax_f.texts])
    plt.close(fig)

    chain = _chain()
    wave, flux, err = _spectrum(chain)
    panels = lines_panel.compute_emission_line_panel_data(
        wave, flux, err, chain, CHAIN_LINES, evaluate=fake_evaluate, n_samples=20)
    fig, axes = plt.subplots(1, 3, sharey=True)
    lines_panel.draw_emission_line_panels(list(axes), panels)
    assert axes[0].get_ylim() == lines_panel.auto_ylim(panels)
    with pytest.raises(ValueError):
        lines_panel.draw_emission_line_panels(list(axes)[:2], panels)
    plt.close(fig)

    if environment is not None:
        arrays, meta = _environment()
        env = dict(arrays, **meta)
        fig, ax = plt.subplots(figsize=(5.2, 5.2))
        environment.draw_environment_panel(ax, env, half_width_kpc=750.0, dv_kms=200.0,
                                           ticks=[-1000, -750, 0, 750, 1000])
        assert list(ax.get_xticks()) == [-750, 0, 750]
        assert ax.get_xlim() == (-750.0, 750.0)
        assert [t.get_text() for t in ax.texts] == ["Dwarf", "Quasar"]
        environment.draw_environment_size_key(ax, half_width_kpc=750.0)
        assert ax.texts[-1].get_text() == r"$\log M_\star/M_\odot$"
        plt.close(fig)

    fig, ax = plt.subplots()
    sfms.draw_sfms_panel(ax, _sfr(), 0.57, logm_range=(7.0, 9.5))
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels == ["custom SFMS, $z = 0.57$", "Photometric SFR (SED)", r"H$\beta$ SFR"]
    no_line = dict(_sfr(), logsfr_line=None)
    fig2, ax2 = plt.subplots()
    sfms.draw_sfms_panel(ax2, no_line, 0.57)
    assert len(ax2.get_legend().get_texts()) == 2
    plt.close(fig)
    plt.close(fig2)


def test_render_summary_synthetic(target, tmp_path):
    cfg = target
    chain = _chain()
    wave, flux, err = _spectrum(chain)
    d = _sed_panel(cfg)
    arrays, meta = _environment()
    offsets = {k: (v["dra_arcsec"], v["ddec_arcsec"]) for k, v in OFFSETS["offsets"].items()}
    data = summary.SummaryData(
        stamps=cutouts.load_stamps(cfg, offsets), ref_wcs=cutouts.reference_wcs(cfg, offsets),
        center=(RA, DEC), z=Z, cosmo=get_cosmology(), sed_panel=d,
        filter_curves=sed.filter_curves(cfg, sed.sed_band_order(d, cfg)),
        line_panels=lines_panel.compute_emission_line_panel_data(
            wave, flux, err, chain, CHAIN_LINES, evaluate=fake_evaluate, n_samples=20),
        environment=None if arrays is None else dict(arrays, **meta), sfr=_sfr(), options=summary.figure_options(cfg),
        ism=_ism(bimodal=True))
    out = tmp_path / "s.pdf"
    usetex = plt.rcParams["text.usetex"]
    open_before = plt.get_fignums()        # other tests' figures, if any
    summary.render_summary(data, out, usetex=False, dpi=72)
    assert plt.rcParams["text.usetex"] == usetex
    assert _media_box(out)[2:] == pytest.approx((1022.4, 864.0))
    assert plt.get_fignums() == open_before          # the renderer closed its own figure


def test_figure_stage_on_synthetic_products(target, tmp_path, monkeypatch, no_tex):
    import types
    import markhor.stages.figure as figure_stage

    fake = types.ModuleType("markhor.linefit.model")
    fake.evaluate = fake_evaluate
    monkeypatch.setitem(sys.modules, "markhor.linefit.model", fake)
    ctx = _context(target, tmp_path)
    _write_products(ctx, target)
    out = figure_stage.run(ctx)
    pdf = Path(out["output"])
    assert pdf.name == "T_summary.pdf" and pdf.parent == ctx.stage_dir and pdf.exists()
    assert out["stamps"] == ["g", "r", "F814W_HST"] and out["stamp_reference"] == "r"
    assert out["line_panels"] == CHAIN_LINES and out["line_medium"] == "air"
    assert out["band_order_mismatch"] < 1e-9
    assert out["n_neighbours_in_view"] == (4 if environment is not None else None)
    assert out["ism_annotation"] is False                          # no ism/ism.json
    assert out["sfms_logm_range"] == [7.0, 9.5]
    json.dumps(out)                                                 # manifest-ready


def test_figure_stage_reads_ism_json(target, tmp_path, monkeypatch, no_tex):
    import types
    import markhor.stages.figure as figure_stage

    fake = types.ModuleType("markhor.linefit.model")
    fake.evaluate = fake_evaluate
    monkeypatch.setitem(sys.modules, "markhor.linefit.model", fake)
    ctx = _context(target, tmp_path)
    _write_products(ctx, target)
    with open(str(ctx.product("summary", "ism")), "w") as fh:
        json.dump(_ism(bimodal=True), fh)
    seen = {}
    real = summary.draw_ism_annotation

    def spy(ax, ism, **kw):
        seen["ism"] = ism
        return real(ax, ism, **kw)
    monkeypatch.setattr(summary, "draw_ism_annotation", spy)
    out = figure_stage.run(ctx)
    assert out["ism_annotation"] is True
    assert seen["ism"]["metallicity"]["branches"][0]["oh12"] == 7.61


def test_add_sfms_gates_the_ism_annotation(target):
    base = dict(stamps=[], ref_wcs=None, center=(RA, DEC), z=Z, cosmo=None, sed_panel=None,
                filter_curves=None, line_panels=[], environment=None, sfr=_sfr())
    assert summary.figure_options(target)["ism_annotation"] is True       # defaults.yaml
    for flag, ism, n_text in ((True, _ism(), 1), (False, _ism(), 0), (True, None, 0)):
        opts = dict(summary.figure_options(target), ism_annotation=flag)
        data = summary.SummaryData(options=opts, ism=ism, **base)
        fig = plt.figure(figsize=(style.FIG_W, style.FIG_H))
        ax = summary.add_sfms(fig, summary.build_layout(fig)[-1], data)
        assert len(ax.texts) == n_text
        plt.close(fig)


# ---------------------------------------------------------------------------
# real data (slow)
# ---------------------------------------------------------------------------


def test_reddening_line_and_annotation_without_ism(target):
    red = {"ebv": {"p16": 0.05, "p50": 0.12, "p84": 0.20}, "flag": "ok"}
    line = sfms.reddening_line(red)
    assert "E(B-V)" in line and "0.12" in line and "Case B" not in line
    assert "(low S/N)" in sfms.reddening_line(dict(red, flag="low_snr"))
    assert "Case B" in sfms.reddening_line(dict(red, flag="unphysical"))
    ext = sfms.reddening_line(dict(red, flag="unphysical+extrapolated", calib_extrapolated=["Halpha"]))
    assert "Case B" in ext and "extrap" in ext
    assert sfms.reddening_line(None) is None and sfms.reddening_line({"ebv": None}) is None
    lines = sfms.ism_annotation_lines(_ism(), reddening=red)
    assert lines[1] == line                                     # after the metallicity
    base = dict(stamps=[], ref_wcs=None, center=(RA, DEC), z=Z, cosmo=None, sed_panel=None,
                filter_curves=None, line_panels=[], environment=None, sfr=dict(_sfr(), reddening=red))
    data = summary.SummaryData(options=summary.figure_options(target), ism=None, **base)
    fig = plt.figure(figsize=(style.FIG_W, style.FIG_H))
    ax = summary.add_sfms(fig, summary.build_layout(fig)[-1], data)
    assert len(ax.texts) == 1 and "E(B-V)" in ax.texts[0].get_text()
    plt.close(fig)


# ---------------------------------------------------------------------------
# many bands (eight to ten bands on one page)
# ---------------------------------------------------------------------------

# key, label, curve, sed: ten fitted bands with a duplicate letter (HSC g + DECam g), a
# MegaPipe u at 3800 A, F140W + F160W 0.045 dex apart; plus one unfitted band
MANY = [("F814W_HST", "HST ACS $F814W$", "acs_wfc_f814w", True),
        ("hsc_g", "HSC wide $g$", "hsc_g", True), ("dec_g", "DECam $g$", "decam_g", True),
        ("mp_u", "MegaPipe $u$", "megacam_mp9301_u", True), ("hsc_r", "HSC wide $r$", "hsc_r", True),
        ("hsc_i", "HSC wide $i$", "hsc_i", True), ("hsc_z", "HSC wide $z$", "hsc_z", True),
        ("hsc_y", "HSC wide $y$", "hsc_y", True), ("F160W", "WFC3 $f160w$", "wfc3ir_f160w", True),
        ("F140W", "WFC3 $f140w$", "wfc3ir_f140w", True), ("dec_r", "DECam $r$", "decam_r", False)]
OFF_BAND = "hsc_y"          # switched off for the target (error x 1e6)


@pytest.fixture
def many(tmp_path):
    """A ten-fitted-band synthetic target (and one unfitted band), images on one grid."""
    data = tmp_path / "data"
    data.mkdir()
    lines = ["target: {{name: M, ra: {}, dec: {}, z: {}}}".format(RA, DEC, Z),
             "paths: {{data_dir: {}}}".format(data), "muse: {cube: cube.fits}",
             "segmap: {file: seg.fits}", "astrometry: {reference: F814W_HST}", "bands:"]
    for i, (key, label, curve, fitted) in enumerate(MANY):
        fits.PrimaryHDU(_blob_image(80, 0.2, seed=i), header=_wcs(RA, DEC, 0.2, 80).to_header()).writeto(
            data / (key + ".fits"))
        lines.append("  - {{key: {}, label: '{}', image: {}.fits, filter_curve: markhor:filters/{}.txt, "
                     "flux_method: as_is, mag_method: zeropoint, zp: 25.0, space: {}, sed: {}}}".format(
                         key, label, key, curve, "true" if key[0] == "F" else "false",
                         "true" if fitted else "false"))
    p = tmp_path / "M.yaml"
    p.write_text("\n".join(lines) + "\n")
    return load_config(p)


def _many_data(cfg, sed_xlim=None):
    keys = sed.sed_band_order({}, cfg)                        # the fit's order (config order)
    d = _sed_panel(cfg, keys)
    off = keys.index(OFF_BAND)
    d["phot_err"] = d["phot_err"].copy()
    d["phot_err"][off] = 1e6 * d["phot_y"][off]
    d["phot_y"] = d["phot_y"].copy()
    d["phot_y"][off] = 50 * d["phot_y"][off]                  # would set the y range if drawn
    chain = _chain()
    wave, flux, err = _spectrum(chain)
    arrays, meta = _environment()
    opts = summary.figure_options(cfg)
    if sed_xlim:
        opts["sed_xlim"] = tuple(sed_xlim)
    return summary.SummaryData(
        stamps=cutouts.load_stamps(cfg, {}), ref_wcs=cutouts.reference_wcs(cfg, {}),
        center=(RA, DEC), z=Z, cosmo=get_cosmology(), sed_panel=d,
        filter_curves=sed.filter_curves(cfg, keys),
        line_panels=lines_panel.compute_emission_line_panel_data(
            wave, flux, err, chain, CHAIN_LINES, evaluate=fake_evaluate, n_samples=20),
        environment=None if arrays is None else dict(arrays, **meta), sfr=_sfr(), options=opts, ism=_ism())


def _draw_many(data):
    """The summary's stamps + filter + SED panels, drawn and kept open for inspection."""
    n = len(data.stamps)
    fig = plt.figure(figsize=(style.FIG_W, summary.page_height(n) * style.SCALE))
    gs_cut, gs_sed = summary.build_layout(fig, n_stamps=n)[:2]
    stamps = summary.add_cutouts(fig, gs_cut, data)
    ax_f, ax_s = summary.add_sed_and_filters(fig, gs_sed, data)
    fig.canvas.draw()
    return fig, stamps, ax_f, ax_s


def _no_overlap(boxes):
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            assert not (a.x0 < b.x1 and b.x0 < a.x1 and a.y0 < b.y1 and b.y0 < a.y1), (i, j)


def test_default_stamp_order_is_fitted_bands_by_pivot(many, tmp_path):
    order = many.stamp_order
    assert "dec_r" not in order and len(order) == 10
    piv = [sed.load_filter(many.band(k).filter_curve).pivot for k in order]
    assert piv == sorted(piv) and order[0] == "mp_u" and order[-2:] == ["F140W", "F160W"]
    # an explicit figure.stamp_order still wins
    p = tmp_path / "E.yaml"
    p.write_text("include: [M.yaml]\nfigure: {stamp_order: [dec_r, F814W_HST]}\n")
    assert load_config(p).stamp_order == ["dec_r", "F814W_HST"]


def test_short_titles_and_letters():
    assert style.short_title("HSC wide $g$") == "$g$ HSC"
    assert style.short_title("HST ACS $F814W$") == "F814W"
    assert style.short_title("WFC3 $f160w$") == "F160W"
    assert style.short_title("MegaPipe $u$") == "$u$ MP"
    assert style.short_title("Ks", "K_s") == "Ks"
    assert style.filter_letter("HSC dud $g$", tagged=True) == r"$g_{\rm HSC}$"
    assert style.filter_letter("MegaPipe $u$", tagged=True) == r"$u_{\rm MP}$"
    assert style.filter_letter("WFC3 $f140w$") == "$F140W$"
    assert style.filter_letter("DECam $g$", figure_label="$g'$") == "$g'$"
    # the same letters as short_band_label for these labels
    for label in ("LDSS3 $g$", "FourStar $H$", "HST ACS $F814W$"):
        assert style.filter_letter(label) == sed.short_band_label(label, "x")


def test_many_band_letters_are_instrument_aware(many):
    curves = sed.filter_curves(many, sed.sed_band_order({}, many))
    labels = {c["key"]: c["label"] for c in curves}
    assert labels["hsc_g"] == r"$g_{\rm HSC}$" and labels["dec_g"] == r"$g_{\rm DECam}$"
    assert labels["hsc_r"] == "$r$" and labels["mp_u"] == "$u$"           # unique letters stay bare
    assert labels["F140W"] == "$F140W$" and labels["F160W"] == "$F160W$"
    assert len(set(labels.values())) == len(labels)


def test_band_colors_explicit_by_pivot():
    from matplotlib.colors import rgb_to_hsv, to_rgb
    for n in (1, 3, 6, 10, 13):
        piv = list(np.random.default_rng(n).permutation(np.linspace(3500, 16000, n)))
        cols = sed.band_colors(piv)
        assert len(set(cols)) == n                                        # no wrap
        hsv = rgb_to_hsv(np.array([to_rgb(c) for c in cols]))
        assert np.all(hsv[:, 1] > 0.5)                                    # never grey
        by_pivot = [cols[i] for i in np.argsort(piv)]
        assert by_pivot == sed.band_colors(sorted(piv))                   # blue to red by pivot


def test_sed_xlim_and_ticks():
    assert sed.sed_ticks((3800.0, 20000.0)) == [4000, 5000, 6000, 7000, 8000, 10000, 12000, 15000, 20000]
    wide = sed.sed_ticks((3100.0, 20000.0))
    assert wide[0] <= 4000 and 10000 in wide and len(wide) <= 9
    lw = np.log10(wide)
    assert np.min(np.diff(lw)) >= sed.TICK_MIN_DEX * np.log10(20000 / 3100.0) - 1e-9
    curves = [{"wave": np.array([3300.0, 3400, 4000, 4200]), "trans": np.array([0.0, 0.3, 0.3, 0.0])}]
    lo, hi = sed.auto_xlim(curves)
    assert lo == pytest.approx(3400 * 10 ** -sed.XLIM_PAD_DEX) and hi == 20000.0
    assert sed.auto_xlim([]) == sed.SED_XLIM_BASE
    far = [{"wave": np.array([1000.0, 1100]), "trans": np.array([1.0, 1.0])}]
    assert sed.auto_xlim(far)[0] == sed.SED_XLIM_CLAMP[0]


def test_layout_up_to_seven_stamps_is_unchanged():
    def boxes(n):
        fig = plt.figure(figsize=(style.FIG_W, summary.page_height(n) * style.SCALE))
        gs = summary.build_layout(fig, n_stamps=n)
        h = summary.page_height(n)
        out = []
        for g in gs[1:]:
            b = g[0].get_position(fig)
            out.append((b.x0 * style.FINAL_W, (1 - b.y1) * h, b.width * style.FINAL_W, b.height * h))
        b = gs[0][0].get_position(fig)
        stamp = ((1 - b.y1) * h, b.height * h)
        plt.close(fig)
        return out, stamp
    ref, stamp = boxes(6)
    for n in (1, 5, 7):
        assert summary.page_height(n) == style.FINAL_H
        got, s = boxes(n)
        assert np.allclose(got, ref) and np.allclose(s, stamp)
    assert summary.stamp_scale(6) == 1.0 and summary.stamp_scale(5) == 1.0 and summary.stamp_scale(7) < 1.0


def test_layout_wraps_stamps_and_grows_the_page():
    for n in (8, 9, 10):
        rows, ncol = summary.stamp_rows(n)
        assert rows == 2 and ncol == int(np.ceil(n / 2.0))
        h = summary.page_height(n)
        assert h == pytest.approx(style.FINAL_H + summary.STAMP_TOP + summary.STAMP_H)
        fig = plt.figure(figsize=(style.FIG_W, h * style.SCALE))
        gs_cut, gs_sed, gs_env = summary.build_layout(fig, n_stamps=n)[:3]
        assert len(gs_cut) == n
        cells = [c.get_position(fig) for c in gs_cut]
        _no_overlap(cells)
        tops = sorted(set(round((1 - c.y1) * h, 6) for c in cells))
        assert tops == pytest.approx([0.22, 0.22 + 0.22 + 1.17])
        assert all(c.x0 >= 0 and c.x1 <= 1 for c in cells)
        # everything below the stamps moved down by one stamp row
        b = gs_env[0].get_position(fig)
        assert (1 - b.y1) * h == pytest.approx(1.49 + 1.39) and b.height * h == pytest.approx(2.11)
        plt.close(fig)


def test_many_band_summary_panels(many):
    from matplotlib.colors import rgb_to_hsv, to_hex, to_rgb
    data = _many_data(many)
    fig, stamps, ax_f, ax_s = _draw_many(data)
    r = fig.canvas.get_renderer()
    keys = [c["key"] for c in data.filter_curves]
    # stamps: fitted bands by pivot; titles short, clear of each other and of the other stamps
    assert [s.key for s in data.stamps] == many.stamp_order
    titles = [a.title.get_window_extent(r) for a in stamps]
    _no_overlap(titles)
    _no_overlap([a.get_window_extent(r) for a in stamps])
    _no_overlap(titles[5:] + [a.get_window_extent(r) for a in stamps[:5]])    # row 2 titles vs row 1
    for t, a in zip(titles, stamps):
        assert t.width <= a.get_window_extent(r).width
    # filter letters do not collide (HSC g / DECam g; F140W / F160W)
    letters = list(ax_f.texts)
    assert len(letters) == len(keys)
    _no_overlap([t.get_window_extent(r) for t in letters])
    # one explicit colour per band, shared by curve, letter and point; distinct, never grey
    curve_cols = [to_hex(ln.get_color()) for ln in ax_f.lines]
    assert curve_cols == [to_hex(t.get_color()) for t in letters]
    assert len(set(curve_cols)) == len(keys)
    assert np.all(rgb_to_hsv(np.array([to_rgb(c) for c in curve_cols]))[:, 1] > 0.5)
    d = data.sed_panel
    xlo, xhi = ax_s.get_xlim()
    ylo = ax_s.get_ylim()[0]
    point_cols = {}
    for c in ax_s.containers:
        line = c.lines[0]
        if line is None or line.get_marker() != "o":
            continue
        xs = np.atleast_1d(line.get_xdata()).astype(float)
        ys = np.atleast_1d(line.get_ydata()).astype(float)
        if len(xs) != 1 or ys[0] < ylo:                    # the legend's off-screen dummy series
            continue
        assert xlo < xs[0] < xhi
        point_cols.setdefault(xs[0], set()).add(to_hex(line.get_color()))
    off_x = float(d["phot_x"][keys.index(OFF_BAND)])
    assert off_x not in point_cols                                    # the switched-off band
    for k, x in zip(keys, d["phot_x"]):
        if k != OFF_BAND:
            assert curve_cols[keys.index(k)] in point_cols[float(x)]
    # the x range covers every curve (MegaPipe u, F160W); the y range ignores the switched-off band
    for c in data.filter_curves:
        lo, hi = sed.curve_extent(c["wave"], c["trans"])
        assert xlo <= lo and hi <= xhi
    assert xlo < 3800.0
    assert ax_s.get_ylim()[1] < 0.5 * d["phot_y"][keys.index(OFF_BAND)] / sed.FLUX_UNIT
    # the legend stays blueward of the NIR
    leg = ax_s.get_legend().get_window_extent(r)
    x_right = ax_s.transData.inverted().transform((leg.x1, leg.y0))[0]
    assert x_right <= sed.NIR_EDGE * 1.01
    plt.close(fig)


def test_explicit_sed_xlim_is_respected(many):
    data = _many_data(many, sed_xlim=(4000.0, 12000.0))
    fig, _, _, ax_s = _draw_many(data)
    assert ax_s.get_xlim() == pytest.approx((4000.0, 12000.0))
    plt.close(fig)


def test_render_many_band_summary(many, tmp_path):
    data = _many_data(many)
    out = tmp_path / "m.pdf"
    open_before = plt.get_fignums()
    summary.render_summary(data, out, usetex=False, dpi=72)
    h = summary.page_height(10)
    assert _media_box(out)[2:] == pytest.approx((1022.4, h * style.SCALE * 72))
    assert plt.get_fignums() == open_before


def test_sed_fit_labels_short_and_staggered():
    from markhor.stages import sed_fit
    s = {"bands": ["F140W", "F160W", "hsc_g", "x"],
         "band_labels": ["WFC3 $f140w$", "WFC3 $f160w$", "HSC wide $g$", None]}
    assert sed_fit.fit_labels(s) == ["F140W", "F160W", "$g$ HSC", "x"]
    dy = sed_fit.label_offsets([13900.0, 15400.0, 4800.0, 4750.0])
    assert dy[0] != dy[1] and dy[2] != dy[3]
    assert sed_fit.label_offsets([4800.0, 9000.0]) == [sed_fit.LABEL_LEVELS[0]] * 2
