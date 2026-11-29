"""astrometry: source cleaning, centroids, offsets and their sign convention."""

import ctypes
import os
import sys

# The env's libstdc++ must be loaded before pandas pulls in the older /lib64 one, or numba's
# libLLVM (imported by astropy.modeling via dask/sparse) fails. Stage subprocesses get it
# through LD_LIBRARY_PATH (config.Settings.subprocess_env).
if os.path.exists(os.path.join(sys.prefix, "lib", "libstdc++.so.6")):
    ctypes.CDLL(os.path.join(sys.prefix, "lib", "libstdc++.so.6"), mode=ctypes.RTLD_GLOBAL)

from collections import OrderedDict

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from markhor import astrometry as A
from markhor.astrometry import corrected_wcs

RA0, DEC0 = 150.0, -40.0


def _wcs(scale_arcsec, shape, ra=RA0, dec=DEC0):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [ra, dec]
    w.wcs.crpix = [shape[1] / 2.0 + 0.5, shape[0] / 2.0 + 0.5]
    w.wcs.cdelt = [-scale_arcsec / 3600.0, scale_arcsec / 3600.0]
    return w


def _render(true_wcs, shape, ra, dec, flux, fwhm_arcsec, noise, rng):
    """Gaussian stars at (ra, dec) drawn through ``true_wcs``, plus white noise."""
    scale = A.pixel_scale_arcsec(true_wcs)
    sig = fwhm_arcsec / 2.3548 / scale
    x, y = true_wcs.world_to_pixel_values(ra, dec)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    img = rng.normal(0.0, noise, shape)
    for xi, yi, f in zip(x, y, flux):
        img += f / (2 * np.pi * sig ** 2) * np.exp(-((xx - xi) ** 2 + (yy - yi) ** 2) / (2 * sig ** 2))
    return img


def _field(rng, n=40, half_arcsec=12.0, min_sep=2.0):
    ra, dec = [], []
    while len(ra) < n:
        dx, dy = rng.uniform(-half_arcsec, half_arcsec, 2)
        if all(np.hypot(dx - a, dy - b) > min_sep for a, b in zip(ra, dec)):
            ra.append(dx)
            dec.append(dy)
    ra = RA0 + np.array(ra) / 3600.0 / np.cos(np.deg2rad(DEC0))
    dec = DEC0 + np.array(dec) / 3600.0
    return ra, dec, rng.uniform(300.0, 3000.0, n)


def _shift_arcsec(w_a, w_b, x, y):
    a = np.array(w_a.pixel_to_world_values(x, y))
    b = np.array(w_b.pixel_to_world_values(x, y))
    return (a[0] - b[0]) * 3600 * np.cos(np.deg2rad(b[1])), (a[1] - b[1]) * 3600


def test_corrected_wcs_moves_positions_of_a_header_wcs():
    """A WCS built from a header is already set up; editing CRVAL in place (the pre-markhor
    helper) left pixel <-> world unchanged."""
    w = WCS(_wcs(0.2, (100, 100)).to_header())
    x = np.array([5.0, 50.0, 95.0])
    fixed = corrected_wcs(w, 0.3, -0.45)
    dra, ddec = _shift_arcsec(fixed, w, x, x)
    assert np.allclose(dra, -0.3, atol=1e-4) and np.allclose(ddec, 0.45, atol=1e-4)
    assert corrected_wcs(w, 0.0, 0.0) is w


def test_isolated_is_brightest_first_and_ignores_excluded():
    x = np.array([0.0, 5.0, 100.0, 103.0])
    y = np.zeros(4)
    flux = np.array([10.0, 1.0, 5.0, 50.0])
    assert list(A.isolated(x, y, flux, 10.0)) == [True, False, False, True]
    # an excluded bright source removes nobody
    keep = np.array([True, True, True, False])
    assert list(A.isolated(x, y, flux, 10.0, keep=keep)) == [True, False, True, False]


def test_sky_offsets_units_and_cos_dec():
    dra, ddec = A.sky_offsets([RA0 + 1.0 / 3600], [DEC0 - 0.5 / 3600], [RA0], [DEC0])
    assert np.isclose(dra[0], np.cos(np.deg2rad(DEC0)))       # arcsec, times cos(dec)
    assert np.isclose(ddec[0], -0.5)
    dra, _ = A.sky_offsets([0.5 / 3600], [0.0], [360.0 - 0.5 / 3600], [0.0])
    assert np.isclose(dra[0], 1.0)                            # wraps through RA = 0


def test_clipped_offset_rejects_outliers():
    rng = np.random.RandomState(1)
    dra = rng.normal(0.10, 0.05, 300)
    ddec = rng.normal(-0.20, 0.05, 300)
    dra[:10] += 3.0
    ddec[10:20] -= 3.0
    out = A.clipped_offset(dra, ddec)
    assert out["n"] <= 280 and not out["used"][:20].any()
    assert abs(out["dra"] - 0.10) < 3 * out["dra_err"] + 1e-3
    assert abs(out["ddec"] + 0.20) < 3 * out["ddec_err"] + 1e-3
    assert np.isclose(out["dra_err"], 1.2533 * out["dra_std"] / np.sqrt(out["n"]))


def test_clipped_offset_median_survives_a_third_of_outliers():
    """The failure seen in two fields: ~30% of sources wandered by ~1-2". The old mean after a 3 std
    clip followed them; the median after a MAD clip does not."""
    rng = np.random.RandomState(3)
    n = 60
    dra = rng.normal(0.10, 0.05, n)
    ddec = rng.normal(-0.10, 0.05, n)
    bad = np.arange(n) < 22                       # as in one field: 21 of 56 cube sources at the cube edge
    ddec[bad] = rng.uniform(-3.0, -1.0, bad.sum())
    out = A.clipped_offset(dra, ddec)
    assert abs(out["dra"] - 0.10) < 0.03 and abs(out["ddec"] + 0.10) < 0.03
    assert not out["used"][bad].any()
    # what the old estimator gave
    used = np.ones(n, bool)
    for _ in range(10):
        new = used.copy()
        for v in (dra, ddec):
            new &= np.abs(v - np.median(v[used])) <= 3 * np.std(v[used])
        if np.array_equal(new, used):
            break
        used = new
    assert abs(np.mean(ddec[used]) + 0.10) > 0.3


def test_drift_outliers_relative_to_the_median_shift():
    dx = np.array([5.0, 5.1, 4.9, 5.0, 12.0])      # a 5-pixel band offset, one source wandered
    dy = np.array([-3.0, -3.1, -2.9, -3.0, -3.0])
    out = A.drift_outliers(dx, dy, 0.2, 0.4, np.ones(5, bool))
    assert list(out) == [False, False, False, False, True]
    assert not A.drift_outliers(dx, dy, 0.2, None, np.ones(5, bool)).any()


def test_box_valid_fraction_catches_nan_edges():
    img = np.ones((50, 50))
    img[:, 40:] = np.nan                          # a NaN border, as on the MUSE cube edge
    f = A.box_valid_fraction(img, np.array([20.0, 38.0]), np.array([25.0, 25.0]), 4)
    assert f[0] == 1.0 and f[1] < 0.95


def test_duplicates_flag_converged_centroids():
    xc = np.array([10.0, 10.2, 30.0, np.nan])
    yc = np.array([10.0, 10.1, 30.0, 5.0])
    out = A.duplicates(xc, yc, np.array([True, True, True, True]), 2.0)
    assert list(out) == [True, True, False, False]


def test_in_region_footprint_with_margin():
    w = _wcs(0.2, (50, 50))
    mask = np.zeros((50, 50), bool)
    mask[10:40, 10:40] = True
    ra, dec = w.pixel_to_world_values(np.array([25.0, 45.0, 49.0, 80.0]), np.array([25.0, 25.0, 25.0, 25.0]))
    out = A.in_region(ra, dec, mask, w, 2.0)        # 2" = 10 pixels
    assert list(out) == [True, True, True, False]


def test_box_half_width_from_arcsec():
    assert A.box_half_width(0.33, 0.03) == 5          # the legacy 11-pixel box on 0.03" pixels
    assert A.box_half_width(0.33, 0.187) == 1         # never below 3x3
    assert A.box_half_width(2.0, 0.187) == 5


def test_centroid_single_pass_is_pulled_to_the_start_iterations_are_not():
    rng = np.random.RandomState(3)
    shape = (41, 41)
    yy, xx = np.mgrid[0:41, 0:41]
    truth = (20.6, 19.7)
    sig = 2.0
    img = 200 * np.exp(-((xx - truth[0]) ** 2 + (yy - truth[1]) ** 2) / (2 * sig ** 2))
    img = img + rng.normal(0, 1.0, shape)
    start = (np.array([18.0]), np.array([22.0]))
    x1, y1 = A.centroid_com(img, start[0], start[1], half=3)
    xn, yn = A.centroid_com(img, start[0], start[1], half=3, iterations=6)
    assert np.hypot(x1[0] - truth[0], y1[0] - truth[1]) > 0.5
    assert np.hypot(xn[0] - truth[0], yn[0] - truth[1]) < 0.2
    xb, yb = A.centroid_com(img, np.array([20.0]), np.array([20.0]), half=10)
    assert np.hypot(xb[0] - truth[0], yb[0] - truth[1]) < 0.1


def test_saturation_flat_core_and_image_peak():
    img = np.zeros((50, 50))
    img[10:14, 10:14] = 100.0                    # flat top: 16 pixels at the peak
    yy, xx = np.mgrid[0:50, 0:50]
    img += 60.0 * np.exp(-((xx - 35) ** 2 + (yy - 35) ** 2) / 8.0)
    img += 5.0 * np.exp(-((xx - 35) ** 2 + (yy - 12) ** 2) / 8.0)
    sat = A.saturated(img, [11.5, 35.0, 35.0], [11.5, 35.0, 12.0], 3.0, img.max(), 0.8)
    assert list(sat) == [True, False, False]
    sat = A.saturated(img, [35.0], [35.0], 3.0, img.max(), 0.5)
    assert sat[0]                                # 60 > 0.5 x 100


def test_aperture_snr_against_known_noise():
    img = np.full((60, 60), 5.0)
    img[30, 30] += 100.0
    snr = A.aperture_snr(img, [30.0], [30.0], 3.0, 5.0, 2.0)
    npix = np.sum((np.mgrid[0:60, 0:60][1] - 30) ** 2 + (np.mgrid[0:60, 0:60][0] - 30) ** 2 <= 9)
    assert np.isclose(snr[0], 100.0 / (2.0 * np.sqrt(npix)))


def test_muse_whitelight_nansum_in_chunks(tmp_path):
    rng = np.random.RandomState(0)
    cube = rng.normal(1.0, 0.1, (7, 5, 6)).astype(np.float32)
    cube[2, 1, 1] = np.nan
    cube[:, 4, 5] = np.nan
    hdr = _wcs(0.2, (5, 6)).to_header()
    hdr["CTYPE3"], hdr["CRVAL3"], hdr["CDELT3"], hdr["CRPIX3"] = "AWAV", 4750.0, 1.25, 1.0
    path = tmp_path / "cube.fits"
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(cube, header=hdr, name="DATA")]).writeto(path)
    img, wcs = A.muse_whitelight(path, chunk=3)
    want = np.nansum(cube.astype(float), axis=0)
    assert np.isnan(img[4, 5])
    ok = np.isfinite(img)
    assert np.allclose(img[ok], want[ok])
    assert wcs.naxis == 2 and np.isclose(A.pixel_scale_arcsec(wcs), 0.2)


def _footprint_cube(path, border=2, shape=(12, 9, 10)):
    """DATA finite everywhere, STAT = 0 on the first ``border`` columns (off the exposure
    footprint) and a NaN / STAT = 0 notch in planes 5-6."""
    rng = np.random.RandomState(4)
    data = rng.normal(1.0, 0.1, shape)
    var = np.full(shape, 0.1)
    data[:, :, :border] = -0.19
    var[:, :, :border] = 0.0
    data[5:7] = np.nan
    var[5:7] = 0.0
    hdr = _wcs(0.2, shape[1:]).to_header()
    hdr["CTYPE3"], hdr["CRVAL3"], hdr["CDELT3"], hdr["CRPIX3"] = "AWAV", 4750.0, 1.25, 1.0
    fits.HDUList([fits.PrimaryHDU(),
                  fits.ImageHDU(data.astype(np.float32), header=hdr, name="DATA"),
                  fits.ImageHDU(var.astype(np.float32), header=hdr, name="STAT")]).writeto(path)
    return data


def test_muse_whitelight_valid_mask(tmp_path):
    from markhor.extract import valid_spaxels

    path = tmp_path / "cube.fits"
    _footprint_cube(path)
    plain, _ = A.muse_whitelight(path, chunk=5)
    assert np.all(np.isfinite(plain))           # finite DATA alone keeps the off-footprint border
    valid = valid_spaxels(path)
    assert not valid[:, :2].any() and valid[:, 2:].all()
    img, wcs = A.muse_whitelight(path, valid, chunk=5)
    assert np.all(np.isnan(img[:, :2]))
    np.testing.assert_array_equal(img[:, 2:], plain[:, 2:])
    assert wcs.naxis == 2
    with pytest.raises(ValueError, match="does not match"):
        A.muse_whitelight(path, valid=valid[:, 1:])


def test_astrometry_stage_muse_image_follows_valid_spaxels(tmp_path):
    import yaml
    from markhor.config import load_config
    from markhor.stages import astrometry as stage

    _footprint_cube(tmp_path / "cube.fits")
    got = {}
    for mode in ("stat", "none"):
        target = tmp_path / (mode + ".yaml")
        target.write_text(yaml.safe_dump({
            "target": {"name": "AST_" + mode, "ra": RA0, "dec": DEC0, "z": 0.3},
            "paths": {"data_dir": str(tmp_path)},
            "muse": {"cube": "cube.fits", "valid_spaxels": mode},
            "segmap": {"file": "seg.fits"},
            "bands": [{"key": "r", "image": "r.fits", "filter_curve": "r.txt",
                       "flux_method": "as_is", "mag_method": "photflam"}]}))
        img, wcs, n_invalid = stage.muse_image(load_config(target))
        got[mode] = (int(np.isnan(img).sum()), n_invalid)
    assert got["stat"] == (18, 18)              # 9 rows x 2 border columns
    assert got["none"] == (0, None)


def test_measure_offsets_recovers_a_known_wcs_shift():
    """Three images of one star field; the 'band' header WCS is off by a known amount."""
    rng = np.random.RandomState(7)
    ra, dec, flux = _field(rng)
    shift = (0.30, -0.45)                        # band minus reference: dRA cos dec, dDec [arcsec]

    det_shape, ref_shape, band_shape = (560, 560), (280, 280), (150, 150)
    w_det = _wcs(0.05, det_shape)
    w_ref = _wcs(0.10, ref_shape)
    w_band_true = _wcs(0.187, band_shape)
    det = _render(w_det, det_shape, ra, dec, flux, 0.15, 0.2, rng)
    ref = _render(w_ref, ref_shape, ra, dec, flux, 0.7, 0.5, rng)
    band = _render(w_band_true, band_shape, ra, dec, flux, 0.9, 0.5, rng)
    # A header that places every object `shift` further east / north than the truth.
    w_band = w_band_true.deepcopy()
    w_band.wcs.crval = [RA0 + shift[0] / 3600.0 / np.cos(np.deg2rad(DEC0)), DEC0 + shift[1] / 3600.0]

    images = OrderedDict([("ref", (ref, w_ref)), ("band", (band, w_band)), ("det", (det, w_det))])
    qso = (ra[0], dec[0])
    sources, offsets, info = A.measure_offsets(
        images, "det", "ref", qso=qso, exclude_qso_arcsec=1.0, snr_min=4.0,
        centroid_box_arcsec=2.5, min_separation_arcsec=0.75)
    assert info["n_candidates"] == len(ra) - 1           # the 'QSO' star is excluded
    assert offsets["ref"]["dra"] == 0.0 and offsets["ref"]["n"] > 20
    b = offsets["band"]
    assert b["n"] >= 15
    assert abs(b["dra"] - shift[0]) < 0.03 and abs(b["ddec"] - shift[1]) < 0.03
    assert abs(offsets["det"]["dra"]) < 0.03 and abs(offsets["det"]["ddec"]) < 0.03
    assert "valid_band" in sources and "dra_band" in sources

    # Sign convention: subtracting the offset (corrected_wcs) recovers the true WCS.
    fixed = corrected_wcs(w_band, b["dra"], b["ddec"])
    x = np.array([10.0, 75.0, 140.0])
    got = np.array(fixed.pixel_to_world_values(x, x))
    want = np.array(w_band_true.pixel_to_world_values(x, x))
    sep = np.hypot((got[0] - want[0]) * np.cos(np.deg2rad(DEC0)), got[1] - want[1]) * 3600
    assert np.all(sep < 0.03)


# ---- real data -----------------------------------------------------------------
