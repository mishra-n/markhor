"""markhor demo: the synthetic galaxy is self-consistent and both of its targets load."""

import json

import numpy as np
import pytest
from astropy.io import fits

from markhor import demo as D
from markhor import lines as L
from markhor import registry
from markhor.config import load_config


@pytest.fixture(scope="module")
def demo_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("demo")
    truth = D.write_demo(out, route="both", seed=1)
    return out, truth


def test_template_is_shipped_and_in_the_fitted_family():
    tpl = D.load_template()
    assert tpl["z"] == D.Z and tpl["wave_vac"].size == tpl["flam"].size > 1000
    assert np.all(np.diff(tpl["wave_vac"]) > 0) and np.all(tpl["flam"] > 0)
    assert tpl["wave_vac"][0] < 3500 and tpl["wave_vac"][-1] > 11000        # covers the bands and the cube
    for key in ("age", "tau", "massformed", "metallicity", "Av", "logmstar", "sfr"):
        assert np.isfinite(tpl[key])
    assert tpl["logmstar"] < tpl["massformed"]                              # living mass < mass formed


def test_line_ratios_follow_the_inputs():
    tpl = D.load_template()
    f = D.line_fluxes(tpl)
    intrinsic = {k: v[1] for k, v in f.items()}
    assert intrinsic["Halpha"] / intrinsic["Hbeta"] == pytest.approx(L.CASE_B["Halpha"])
    assert intrinsic["OIII_5008"] / intrinsic["OIII_4960"] == pytest.approx(2.98)
    assert intrinsic["NII_6585"] / intrinsic["NII_6549"] == pytest.approx(2.96)
    assert intrinsic["OII_3729"] / intrinsic["OII_3727"] == pytest.approx(D.OII_RATIO)
    # dust dims the blue lines more: the observed decrement is steeper than Case B
    assert f["Halpha"][0] / f["Hbeta"][0] > L.CASE_B["Halpha"]
    assert all(obs < corr for obs, corr in f.values())
    # the Halpha luminosity is the star-formation rate's
    lum = intrinsic["Halpha"] * 4 * np.pi * D.luminosity_distance_cm(tpl["z"]) ** 2
    assert np.log10(lum) - D.LOG_C_HALPHA == pytest.approx(np.log10(tpl["sfr"]))


def test_files_and_truth(demo_dir):
    out, truth = demo_dir
    for name in ("cube.fits", "g.fits", "r.fits", "i.fits", "z.fits", "seg.fits", "phot.csv", "spec1d.fits"):
        assert (out / "data" / name).is_file(), name
    saved = json.loads((out / "truth.json").read_text())
    assert saved["seed"] == 1 and saved["z"] == D.Z
    assert set(saved["bands"]) == set(D.BANDS) and set(saved["lines"]) == set(D.line_fluxes(D.load_template()))
    assert saved["sed"]["logmstar"] == pytest.approx(truth["sed"]["logmstar"])


def test_both_targets_load(demo_dir):
    out, _ = demo_dir
    ifu = load_config(out / "demo_ifu.yaml")
    assert registry.photometry_source(ifu) == "images" and registry.spectrum_source(ifu) == "muse"
    assert ifu.band_keys == list(D.BANDS) and all(b.a_lambda is not None for b in ifu.bands_list)
    table = load_config(out / "demo_table.yaml")
    assert registry.photometry_source(table) == "table" and registry.spectrum_source(table) == "slit"
    assert not registry.applicable("astrometry", table)
    assert table.slit.format == "table" and table.bagpipes.use_spectrum is False


def test_images_hold_the_band_fluxes(demo_dir):
    """The galaxy's segment on each image sums to the truth's observed flux (within the noise)."""
    out, truth = demo_dir
    seg = fits.getdata(str(out / "data" / "seg.fits"))
    assert seg.max() == D.N_STARS + 1 and (seg == 1).sum() > 100
    for band in D.BANDS:
        img = fits.getdata(str(out / "data" / "{}.fits".format(band))).astype(float)
        counts = (img - np.median(img[seg == 0]))[seg == 1].sum()
        fnu = counts * 10.0 ** (-0.4 * (D.IMAGE_ZP - 23.9))
        assert fnu == pytest.approx(truth["bands"][band]["fnu_observed_ujy"], rel=0.12), band


def test_stars_are_as_bright_against_the_noise_in_every_band(demo_dir):
    """Each band must detect the same stars, or the band with few of them gets an offset whose
    scatter-based error means little."""
    out, _ = demo_dir
    seg = fits.getdata(str(out / "data" / "seg.fits"))
    snr = {}
    for band in D.BANDS:
        img = fits.getdata(str(out / "data" / "{}.fits".format(band))).astype(float)
        sky = img[seg == 0]
        faintest = seg == D.N_STARS + 1
        snr[band] = (img[faintest] - np.median(sky)).sum() / (sky.std() * np.sqrt(faintest.sum()))
    first = snr[next(iter(D.BANDS))]
    assert first > 20
    for band, value in snr.items():
        assert value == pytest.approx(first, rel=0.15), band


def test_cube_holds_the_lines_and_the_calibration_error(demo_dir):
    out, truth = demo_dir
    with fits.open(str(out / "data" / "cube.fits")) as hdul:
        data, stat, h = hdul["DATA"].data.astype(float), hdul["STAT"].data, hdul["DATA"].header
    assert h["CTYPE3"] == "AWAV" and data.shape == (D.CUBE_WAVE[2], D.CUBE_N, D.CUBE_N)
    assert np.all(stat > 0)
    wave = h["CRVAL3"] + h["CD3_3"] * np.arange(data.shape[0])
    spec = (data - np.median(data[:, :6, :6], axis=(1, 2))[:, None, None]).sum(axis=(1, 2)) * 1e-20
    lam = L.observed_wavelength("Halpha", D.Z, "air")
    win = np.abs(wave - lam) < 12.0
    side = (np.abs(wave - lam) > 40.0) & (np.abs(wave - lam) < 70.0)
    flux = ((spec[win] - np.median(spec[side])) * h["CD3_3"]).sum()
    t = np.interp(lam, [wave[0], wave[-1]], [-1.0, 1.0])
    expected = truth["lines"]["Halpha"]["flux_observed"] * D.CUBE_CALIB[0] * (1.0 + D.CUBE_CALIB[1] * t)
    # [NII] 6549 sits in the window too and stellar absorption fills part of the line
    assert flux == pytest.approx(expected, rel=0.15)


def test_table_and_spectrum(demo_dir):
    from markhor import phottable, slitspec
    out, truth = demo_dir
    rows = {r["band"]: r for r in phottable.read_table(out / "data" / "phot.csv")}
    for band in D.BANDS:
        t = truth["bands"][band]
        assert rows[band]["a_lambda"] == t["a_lambda"]
        assert abs(rows[band]["fnu_ujy"] - t["fnu_observed_ujy"]) < 5 * rows[band]["fnu_ujy_err"]
    spec = slitspec.read_table(out / "data" / "spec1d.fits")
    assert spec["wave"][0] == D.SPEC1D_WAVE[0] and np.all(spec["err"] > 0)
    assert np.median(spec["flux"] / spec["err"]) == pytest.approx(D.SPEC1D_SNR, rel=0.2)


def test_route_option_writes_only_that_route(tmp_path, demo_dir):
    D.write_demo(tmp_path, route="table", seed=1)
    assert (tmp_path / "demo_table.yaml").is_file() and not (tmp_path / "demo_ifu.yaml").exists()
    assert not (tmp_path / "data" / "cube.fits").exists()
    # each file has its own noise stream: the same bytes as when both routes are written
    both = demo_dir[0]
    assert (tmp_path / "data" / "phot.csv").read_text() == (both / "data" / "phot.csv").read_text()
    a = fits.getdata(str(tmp_path / "data" / "spec1d.fits"))
    b = fits.getdata(str(both / "data" / "spec1d.fits"))
    assert np.array_equal(a["FLUX"], b["FLUX"])
    # writing one route leaves the other's target file alone
    D.write_demo(tmp_path, route="ifu", seed=1)
    assert (tmp_path / "demo_table.yaml").is_file() and (tmp_path / "demo_ifu.yaml").is_file()
    with pytest.raises(ValueError):
        D.write_demo(tmp_path, route="cube")


def test_plus_minus_shows_two_figures_of_the_error():
    assert D._plus_minus(0.09959, 0.1003, 0.1011) == "0.10030 +0.00080 -0.00071"
    assert D._plus_minus(1.895, 1.946, 1.997) == "1.946 +0.051 -0.051"
    assert D._plus_minus(13.38, 13.72, 14.07) == "13.72 +0.35 -0.34"
    assert D._plus_minus(1.0, 1.0, 1.0) == "1.000 +0.000 -0.000"
