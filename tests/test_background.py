"""The masked (HUDF-style) background and the empirical (empty-aperture) errors of markhor.extract."""

import numpy as np
import pytest
from astropy.io import fits
from scipy import ndimage

from markhor import extract

PIX = 0.2
UNIT = "10**-20 erg Angstrom-1 s-1 cm-2"
UNIT2 = "10**-40 erg2 Angstrom-2 s-2 cm-4"


def _write(path, data, var):
    nw, ny, nx = data.shape
    h = fits.Header()
    h["CTYPE1"], h["CTYPE2"], h["CTYPE3"] = "RA---TAN", "DEC--TAN", "WAVE"
    h["CUNIT1"], h["CUNIT2"], h["CUNIT3"] = "deg", "deg", "Angstrom"
    h["CRVAL1"], h["CRVAL2"], h["CRVAL3"] = 30.0, -20.0, 6000.0
    h["CRPIX1"], h["CRPIX2"], h["CRPIX3"] = (nx + 1) / 2.0, (ny + 1) / 2.0, 1.0
    h["CD1_1"], h["CD1_2"], h["CD2_1"], h["CD2_2"] = -PIX / 3600.0, 0.0, 0.0, PIX / 3600.0
    h["CD3_3"] = 1.25
    for k in ("CD1_3", "CD2_3", "CD3_1", "CD3_2"):
        h[k] = 0.0
    hd, hs = h.copy(), h.copy()
    hd["BUNIT"], hs["BUNIT"] = UNIT, UNIT2
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(data.astype(np.float32), hd, name="DATA"),
                  fits.ImageHDU(var.astype(np.float32), hs, name="STAT")]).writeto(str(path))
    return extract.CubeInfo(str(path))


def _galaxy(ny, nx, cx, cy, r_e=2.0, total=200.0):
    """An exponential disc (spaxel units) whose wings run well past its segment."""
    yy, xx = np.mgrid[0:ny, 0:nx]
    r = np.hypot(xx - cx, yy - cy)
    img = np.exp(-r / r_e)
    return total * img / img.sum(), r


def test_masked_background_keeps_the_wings_out(tmp_path):
    nw, ny, nx = 12, 90, 90
    cx = cy = 45.0
    gal, r = _galaxy(ny, nx, cx, cy)
    pedestal = 0.4
    rng = np.random.RandomState(0)
    data = gal[None] + pedestal + rng.normal(0, 0.01, (nw, ny, nx))
    var = np.full(data.shape, 1e-4)
    info = _write(tmp_path / "c.fits", data, var)
    segment = r <= 4.0                              # the isophote: wings remain outside
    seg = np.where(segment, 5, 0)
    true_flux = gal[segment].sum()

    ring = extract.annulus_mask((ny, nx), cx, cy, PIX, 0.15, 2.1) & (seg == 0)
    exclude = extract.grown_mask(seg != 0, 0.8 / PIX)
    masked, radius = extract.background_mask(exclude, cx, cy, PIX, 3.0)
    assert radius == 3.0 and masked.sum() >= 100 and not (masked & extract.grown_mask(segment, 3.9)).any()

    old = extract.extract_spectrum(info, segment, ring)
    new = extract.extract_spectrum(info, segment, masked, errors="propagated")
    assert np.median(new["flux"]) * 1e20 == pytest.approx(true_flux, rel=0.02)
    # the ring sits on the wings: it over-subtracts by their level x n_gal
    assert np.median(old["flux"]) * 1e20 < 0.97 * true_flux


def test_background_radius_grows_until_enough_spaxels():
    ny = nx = 80
    exclude = np.zeros((ny, nx), dtype=bool)
    exclude[:, :38] = True                          # most of the field is masked
    exclude[:, 42:] = True
    m, radius = extract.background_mask(exclude, 40.0, 40.0, PIX, 1.0, min_spaxels=100,
                                        max_radius_arcsec=6.0)
    assert radius > 1.0 and m.sum() >= 100
    m, radius = extract.background_mask(exclude, 40.0, 40.0, PIX, 1.0, min_spaxels=10 ** 6,
                                        max_radius_arcsec=2.0)
    assert radius == 2.0                            # capped; the caller warns


def test_continuum_sources_and_grown_mask():
    img = np.random.RandomState(1).normal(0, 1, (50, 50))
    img[20:23, 30:33] += 50.0
    src = extract.continuum_sources(img, nsig=3.0, dilate=2)
    assert src[21, 31] and src[18, 31] and not src[5, 5]
    seg = np.zeros((20, 20), dtype=bool)
    seg[10, 10] = True
    g = extract.grown_mask(seg, 2.0)
    assert g[10, 12] and g[8, 10] and not g[10, 13] and g.sum() == 13


def _correlated_cube(path, nw, ny, nx, seed, kernel=1.2):
    """Unit-variance noise smoothed spatially: STAT says sigma_pix^2, the truth is correlated."""
    rng = np.random.RandomState(seed)
    raw = rng.normal(0, 1, (nw, ny, nx))
    sm = ndimage.gaussian_filter(raw, (0, kernel, kernel))
    sm /= sm.std()                                   # per-spaxel variance 1, but correlated
    var = np.ones(sm.shape)                          # what a pipeline that drops covariance reports
    return sm, var


def test_empirical_errors_track_correlated_noise(tmp_path):
    nw, ny, nx = 60, 160, 160
    cx = cy = 80.0
    yy, xx = np.mgrid[0:ny, 0:nx]
    galaxy = np.hypot(xx - cx, yy - cy) <= 3.0
    seg = galaxy.astype(int)
    valid = np.ones((ny, nx), dtype=bool)
    nosrc = np.zeros((ny, nx), dtype=bool)
    exclude = extract.grown_mask(seg != 0, 0.8 / PIX)
    bg, _ = extract.background_mask(exclude, cx, cy, PIX, 3.0, valid)

    data, var = _correlated_cube(tmp_path, nw, ny, nx, seed=3)
    info = _write(tmp_path / "noise.fits", data, var)
    noise = extract.empty_aperture_noise(info, galaxy, seg != 0, nosrc, valid, cx, cy, PIX,
                                         box_arcsec=30.0, min_apertures=20, smooth_pix=11)
    assert noise["n_apertures"] >= 20 and noise["f"] is not None
    res = extract.extract_spectrum(info, galaxy, bg, errors="propagated")
    err_emp = np.median(noise["f"] * res["err_muse"])

    # truth: the scatter of the galaxy-aperture measurement over independent realisations
    flux = []
    for seed in range(40):
        d, _ = _correlated_cube(tmp_path, 4, ny, nx, seed=100 + seed)
        flux.append(d[:, galaxy].sum(axis=1) - galaxy.sum() * d[:, bg].mean(axis=1))
    truth = np.std(np.concatenate(flux)) * 1e-20
    assert err_emp == pytest.approx(truth, rel=0.15)
    assert np.median(res["err"]) < 0.6 * truth      # propagation without covariance is far short


def test_empirical_noise_needs_enough_copies(tmp_path):
    nw, ny, nx = 6, 40, 40
    data = np.random.RandomState(0).normal(0, 1, (nw, ny, nx))
    info = _write(tmp_path / "small.fits", data, np.ones(data.shape))
    yy, xx = np.mgrid[0:ny, 0:nx]
    galaxy = np.hypot(xx - 20, yy - 20) <= 6.0
    out = extract.empty_aperture_noise(info, galaxy, galaxy, np.zeros((ny, nx), bool),
                                       np.ones((ny, nx), bool), 20.0, 20.0, PIX, min_apertures=20)
    assert out["f"] is None and out["n_apertures"] < 20


def test_error_modes_in_extract_spectrum(tmp_path):
    nw, ny, nx = 8, 60, 60
    rng = np.random.RandomState(2)
    data = rng.normal(0, 1, (nw, ny, nx))
    info = _write(tmp_path / "e.fits", data, np.ones(data.shape))
    yy, xx = np.mgrid[0:ny, 0:nx]
    galaxy = np.hypot(xx - 30, yy - 30) <= 3.0
    bg = (np.hypot(xx - 30, yy - 30) > 8) & (np.hypot(xx - 30, yy - 30) <= 12)
    n, m = galaxy.sum(), bg.sum()
    leg = extract.extract_spectrum(info, galaxy, bg, errors="legacy")
    pro = extract.extract_spectrum(info, galaxy, bg, errors="propagated")
    np.testing.assert_allclose(leg["err_bg"] ** 2, n * leg["bkg_std"] ** 2, rtol=1e-10)
    np.testing.assert_allclose(pro["err_bg"] ** 2, n ** 2 * pro["bkg_std"] ** 2 / m, rtol=1e-10)
    np.testing.assert_allclose(pro["err"] ** 2, pro["err_muse"] ** 2 + pro["err_bg"] ** 2, rtol=1e-10)
    np.testing.assert_array_equal(leg["flux"], pro["flux"])
    with pytest.raises(ValueError):
        extract.extract_spectrum(info, galaxy, bg, errors="bogus")
