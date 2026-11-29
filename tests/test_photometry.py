"""photometry: background, count rates, magnitudes, extinction, segment photometry, emission lines."""

import ctypes
import os
import sys

# The env's libstdc++ must be loaded before pandas pulls in the older /lib64 one, or numba's
# libLLVM (imported by astropy.modeling via dask/sparse) fails. Stage subprocesses get it
# through LD_LIBRARY_PATH (config.Settings.subprocess_env).
if os.path.exists(os.path.join(sys.prefix, "lib", "libstdc++.so.6")):
    ctypes.CDLL(os.path.join(sys.prefix, "lib", "libstdc++.so.6"), mode=ctypes.RTLD_GLOBAL)

import math

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from markhor import photometry as P
from markhor.astrometry import corrected_wcs
from markhor.config import MARKHOR_ROOT, Section
from markhor.filters import Filter, load_filter


def _wcs(scale_arcsec, shape, ra=150.0, dec=-40.0):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [ra, dec]
    w.wcs.crpix = [shape[1] / 2.0 + 0.5, shape[0] / 2.0 + 0.5]
    w.wcs.cdelt = [-scale_arcsec / 3600.0, scale_arcsec / 3600.0]
    return WCS(w.to_header())


def test_bkg_stats_subsamples_deterministically():
    rng = np.random.RandomState(0)
    pix = rng.normal(3.0, 2.0, 5000)
    pix[:5] = np.nan
    a = P.bkg_stats(pix, 2.5, max_sample=1000)
    assert a == P.bkg_stats(pix, 2.5, max_sample=1000)
    assert a != P.bkg_stats(pix, 2.5, max_sample=1000, seed=1)
    med, std = P.bkg_stats(pix, 2.5)                       # below the cap: every finite pixel
    assert abs(med - 3.0) < 0.1 and abs(std - 2.0) < 0.2
    assert np.isnan(P.bkg_stats(np.full(10, np.nan), 2.5)[0])


def test_count_rate_factor():
    h = fits.Header({"EXPTIME": 300.0, "GAIN": 2.0})
    assert P.count_rate_factor(h, "dn_over_exptime") == 1 / 300.0
    assert P.count_rate_factor(h, "dn_gain_over_exptime") == 2.0 / 300.0
    assert P.count_rate_factor(h, "as_is") == 1.0
    assert P.count_rate_factor(fits.Header({"TEXPTIME": 50.0, "GAIN": -1}), "dn_gain_over_exptime") == 1 / 50.0
    assert P.count_rate_factor(fits.Header(), "dn_over_exptime") == 1.0
    with pytest.raises(ValueError):
        P.count_rate_factor(h, "counts")


def test_ab_mag_methods():
    m, note = P.ab_mag(10.0, fits.Header(), "zeropoint", 25.0)
    assert np.isclose(m, 22.5) and note == "ZP=25.0000"
    m, note = P.ab_mag(10.0, fits.Header({"MAGZPT": 27.0, "ZP": 1.0}), "header_zp")
    assert np.isclose(m, 24.5) and note.startswith("MAGZPT")
    # photflam: f_lambda -> AB through the pivot wavelength
    h = fits.Header({"PHOTFLAM": 7.0e-20, "PHOTPLAM": 8000.0})
    m, _ = P.ab_mag(5.0, h, "photflam")
    fnu = 5.0 * 7.0e-20 * 8000.0 ** 2 / 2.99792458e18
    assert abs(m - (-2.5 * math.log10(fnu) - 48.6)) < 2e-3
    assert np.isnan(P.ab_mag(-1.0, h, "photflam")[0])
    assert np.isnan(P.ab_mag(1.0, fits.Header(), "header_zp")[0])


def _band(**kw):
    b = {"key": "g", "a_lambda": None, "reddening_key": "G"}
    b.update(kw)
    return Section(b, "bands." + b["key"])


def test_galactic_extinction_sources():
    cat = {"G": 0.06, "R": 0.04}
    assert P.galactic_extinction(_band(), "catalog", cat) == (0.06, "catalog A_G")
    assert P.galactic_extinction(_band(a_lambda=0.1), "catalog", cat) == (0.1, "config")
    assert P.galactic_extinction(_band(a_lambda=0.1), "table") == (0.1, "table")
    with pytest.raises(ValueError, match="needs a_lambda"):
        P.galactic_extinction(_band(), "table")
    with pytest.raises(ValueError, match="no A_Q"):
        P.galactic_extinction(_band(reddening_key="Q"), "catalog", cat)
    with pytest.raises(ValueError, match="reddening_key"):
        P.galactic_extinction(_band(reddening_key=None), "catalog", cat)


def _scene(shift_arcsec=(0.0, 0.0)):
    """A 0.2"/pix image with a flat 4x4-arcsec source and a segment map on a 0.1" grid.

    The image header's WCS is off by ``shift_arcsec`` (band minus reference).
    """
    rng = np.random.RandomState(4)
    ra, dec = 150.0, -40.0
    shape = (200, 200)
    w_true = _wcs(0.2, shape, ra, dec)
    img = rng.normal(10.0, 1.0, shape)
    img[90:110, 90:110] += 5.0                          # 400 px x 5 = 2000 counts
    hdr = w_true.to_header()
    hdr["CRVAL1"] = ra + shift_arcsec[0] / 3600.0 / np.cos(np.deg2rad(dec))
    hdr["CRVAL2"] = dec + shift_arcsec[1] / 3600.0
    w_hdr = WCS(hdr)
    seg_shape = (400, 400)
    w_seg = _wcs(0.1, seg_shape, ra, dec)
    seg = np.zeros(seg_shape, dtype=np.int32)
    seg[180:220, 180:220] = 7
    seg[20:40, 20:40] = 3
    return img, w_hdr, seg, w_seg, ra, dec


def test_segment_photometry_recovers_flux_and_background():
    img, w, seg, w_seg, ra, dec = _scene()
    h = fits.Header({"EXPTIME": 2.0})
    res = P.segment_photometry(img, h, w, seg, w_seg, 7, ra, dec, 30.0, "dn_over_exptime",
                               "zeropoint", zp=25.0, clip_sigma=2.5)
    assert res["npix"] == 400
    assert abs(res["bkg_per_pix"] - 10.0) < 0.05
    assert 0.88 < res["bkg_std"] < 1.0                  # a 2.5-sigma clip trims ~6% off sigma
    assert abs(res["flux"] - 1000.0) < 3 * res["flux_err"]
    assert np.isclose(res["flux_err"], res["bkg_std"] * 0.5 * 20.0)
    assert np.isclose(res["mag_ab"], 25.0 - 2.5 * np.log10(res["flux"]))
    half = int(30.0 / 2 / P.pixel_scale_arcsec(w)) + 10  # half window + 10 px pad
    assert res["cut"].shape == (2 * half, 2 * half)


def test_segment_photometry_needs_the_corrected_wcs():
    shift = (0.8, -0.6)                                  # 4 and 3 image pixels
    img, w, seg, w_seg, ra, dec = _scene(shift)
    h = fits.Header()
    kw = dict(flux_method="as_is", mag_method="zeropoint", zp=25.0, clip_sigma=2.5)
    off = P.segment_photometry(img, h, w, seg, w_seg, 7, ra, dec, 30.0, **kw)
    fixed = P.segment_photometry(img, h, corrected_wcs(w, *shift), seg, w_seg, 7, ra, dec, 30.0, **kw)
    assert abs(fixed["flux"] - 2000.0) < 3 * fixed["flux_err"]
    assert off["flux"] < 0.75 * 2000.0


def test_emission_line_correction_formula():
    wave = np.arange(6000.0, 8001.0, 1.0)
    t = np.where((wave >= 6500) & (wave <= 7500), 0.5, 0.0)
    f = Filter(wave, t)
    # photon: EW lam T / int T lam dlam -- for a top-hat, EW / (band width), whatever max T is
    corr, err, ew_band = P.emission_line_correction(f, [7000.0, 9000.0], [50.0, 80.0], [4.0, 6.0])
    ratio = 50.0 * 7000.0 * 0.5 / np.trapz(t * wave, wave)
    assert np.isclose(ratio, 50.0 / 1000.0, rtol=2e-3)
    assert np.isclose(corr, 2.5 * np.log10(1 + ratio))
    assert np.isclose(err, 2.5 / (np.log(10) * (1 + ratio)) * 4.0 * ratio / 50.0)
    assert ew_band == 50.0
    # legacy: int T / max T in the denominator, i.e. max T (0.5) times too small here
    corr_l, _, _ = P.emission_line_correction(f, [7000.0], [50.0], norm="legacy")
    assert np.isclose(corr_l, 2.5 * np.log10(1 + 50.0 * 0.5 / f.width))
    assert P.emission_line_correction(f, [5000.0], [50.0]) == (0.0, 0.0, 0.0)
    assert P.emission_line_correction(f, [7000.0], [-1e5])[:2] == (0.0, 0.0)


# ---- signed fluxes ---------------------------------------------------------------

CALIBRATIONS = [
    (fits.Header(), "zeropoint", 25.53),
    (fits.Header({"MAGZP": 27.1989, "ZP": 1.0}), "header_zp", None),
    (fits.Header({"PHOTFLAM": 7.129e-20, "PHOTPLAM": 8045.0}), "photflam", None),
]


def test_count_rate_to_fnu_is_ab_mag_in_flux():
    for header, method, zp in CALIBRATIONS:
        for cr in (1e-4, 0.37, 8.57, 2.1e3):
            fnu = P.count_rate_to_fnu(cr, header, method, zp)
            mag = P.ab_mag(cr, header, method, zp)[0]
            assert abs(-2.5 * math.log10(fnu) + 23.9 - mag) < 1e-9, (method, cr)
            # the sign is kept and errors convert the same way (linear)
            assert P.count_rate_to_fnu(-cr, header, method, zp) == -fnu
            assert np.isclose(P.count_rate_to_fnu(0.1 * cr, header, method, zp), 0.1 * fnu,
                              rtol=1e-14)
        arr = P.count_rate_to_fnu(np.array([-2.0, 0.0, 3.0]), header, method, zp)
        assert np.allclose(arr, [P.count_rate_to_fnu(c, header, method, zp) for c in (-2.0, 0.0, 3.0)],
                           rtol=1e-15, atol=0)
        assert P.count_rate_to_fnu(0.0, header, method, zp) == 0.0
    # zeropoint: f = cr 10^(-0.4 (zp - 23.9)), i.e. zp = 23.9 gives uJy directly
    assert P.count_rate_to_fnu(5.0, fits.Header(), "zeropoint", 23.9) == 5.0
    # photflam: f_lambda PHOTPLAM^2 / c with the c of ab_mag's rounded -2.408 constant,
    # 4.8e-5 below the exact value
    h = CALIBRATIONS[2][0]
    exact = 5.0 * 7.129e-20 * 8045.0 ** 2 / 2.99792458e18 * 1e29
    assert np.isclose(P.count_rate_to_fnu(5.0, h, "photflam") / exact - 1, 4.767e-5, rtol=1e-3)
    # missing calibration: nan, as ab_mag; unknown method: error
    assert np.isnan(P.count_rate_to_fnu(1.0, fits.Header(), "header_zp"))
    assert np.isnan(P.count_rate_to_fnu(1.0, fits.Header({"PHOTFLAM": 1e-19}), "photflam"))
    assert np.isnan(P.count_rate_to_fnu(1.0, fits.Header(), "zeropoint", None))
    with pytest.raises(ValueError):
        P.count_rate_to_fnu(1.0, fits.Header(), "counts")


def test_segment_photometry_keeps_the_flux_of_a_non_detection():
    img, w, seg, w_seg, ra, dec = _scene()
    seg[300:320, 300:320] = 9                           # an empty patch ...
    img[150:160, 150:160] -= 2.0                        # ... below the background
    h = fits.Header({"EXPTIME": 2.0})
    kw = dict(flux_method="dn_over_exptime", mag_method="zeropoint", zp=25.0, clip_sigma=2.5)
    det = P.segment_photometry(img, h, w, seg, w_seg, 7, ra, dec, 30.0, **kw)
    non = P.segment_photometry(img, h, w, seg, w_seg, 9, ra, dec, 30.0, **kw)
    # a detection: the flux columns are the count rate and its error in uJy
    assert det["fnu_ujy"] == P.count_rate_to_fnu(det["flux"], h, "zeropoint", 25.0)
    assert det["fnu_ujy_err"] == P.count_rate_to_fnu(det["flux_err"], h, "zeropoint", 25.0)
    assert abs(-2.5 * np.log10(det["fnu_ujy"]) + 23.9 - det["mag_ab"]) < 1e-9
    # flux <= 0: no magnitude and no flux_err (unchanged), but a signed flux +- error
    assert non["npix"] > 0 and non["flux"] < 0
    assert np.isnan(non["mag_ab"]) and np.isnan(non["mag_ab_err"]) and np.isnan(non["flux_err"])
    want_err = non["bkg_std"] * non["conv"] * math.sqrt(non["npix"])
    assert non["fnu_ujy"] == P.count_rate_to_fnu(non["flux"], h, "zeropoint", 25.0) < 0
    assert np.isclose(non["fnu_ujy_err"], P.count_rate_to_fnu(want_err, h, "zeropoint", 25.0),
                      rtol=1e-14)
    assert non["fnu_ujy"] / non["fnu_ujy_err"] < -3


def test_phot_row_dereddens_mags_and_fluxes_alike():
    from markhor.stages import photometry as stage
    band = Section({"key": "g", "label": "Cam $g$", "image": "g.fits"}, "bands.g")
    res = {"npix": 50, "bkg_per_pix": 0.1, "flux": 3.0, "flux_err": 0.2, "mag_ab": 24.1,
           "mag_ab_err": 0.07, "fnu_ujy": 10 ** (-0.4 * (24.1 - 23.9)), "fnu_ujy_err": 0.06,
           "note": "ZP=25.0000"}
    row = stage.phot_row(band, res, 7, 0.06, "catalog A_G", 0.01, -0.02)
    assert list(row) == stage.COLUMNS + stage.STRETCH_COLUMNS
    k = 10 ** (0.4 * 0.06)
    assert row["fnu_dered_ujy"] == res["fnu_ujy"] * k and row["fnu_dered_ujy_err"] == 0.06 * k
    assert abs(-2.5 * np.log10(row["fnu_dered_ujy"]) + 23.9 - row["mag_ab_dered"]) < 1e-12
    # a non-detection: nan magnitudes, finite fluxes
    res.update({"flux": -1.0, "flux_err": np.nan, "mag_ab": np.nan, "mag_ab_err": np.nan,
                "fnu_ujy": -0.3, "note": "non-positive flux"})
    row = stage.phot_row(band, res, 7, 0.06, "catalog A_G", 0.0, 0.0)
    assert np.isnan(row["mag_ab_dered"]) and np.isnan(row["mag_ab_dered_err"])
    assert row["fnu_dered_ujy"] == -0.3 * k and row["fnu_dered_ujy_err"] == 0.06 * k


# ---- real data -----------------------------------------------------------------
