"""Tests of markhor.extract and the spectrum stage (synthetic cubes; the real cube is slow)."""

import json
import os
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml
from astropy.io import fits
from astropy.wcs import WCS

from markhor import extract
from markhor.config import Settings, load_config
from markhor.context import Context, MissingInput
from markhor.layout import Layout

RA0, DEC0 = 150.0, 2.0
PIX = 0.2                    # arcsec per MUSE spaxel
NW, NY, NX = 30, 40, 44
NOTCH = (10, 12)             # blanked planes: DATA NaN, STAT 0 (as an AO notch does)
SEG_ID, OTHER_ID = 7, 3
BLOB_SIGMA = 1.2             # spaxels


def _cube_header(ny, nx, nw, crval3=5000.0):
    h = fits.Header()
    h["CTYPE1"], h["CTYPE2"], h["CTYPE3"] = "RA---TAN", "DEC--TAN", "AWAV"
    h["CUNIT1"], h["CUNIT2"], h["CUNIT3"] = "deg", "deg", "Angstrom"
    h["CRVAL1"], h["CRVAL2"], h["CRVAL3"] = RA0, DEC0, crval3
    h["CRPIX1"], h["CRPIX2"], h["CRPIX3"] = (nx + 1) / 2.0, (ny + 1) / 2.0, 1.0
    h["CD1_1"], h["CD1_2"], h["CD2_1"], h["CD2_2"] = -PIX / 3600.0, 0.0, 0.0, PIX / 3600.0
    h["CD3_3"] = 1.25
    for k in ("CD1_3", "CD2_3", "CD3_1", "CD3_2"):
        h[k] = 0.0
    return h


def make_cube(path, seed=0, galaxy_level=5.0, bkg_level=2.0):
    """Cube in 1e-20 cgs: a Gaussian blob at (RA0, DEC0), a second source, a uniform
    background with a spatial gradient, noise, and a NaN notch."""
    rng = np.random.RandomState(seed)
    h = _cube_header(NY, NX, NW)
    w = WCS(h).celestial
    x0, y0 = w.all_world2pix([RA0], [DEC0], 0)
    yy, xx = np.mgrid[0:NY, 0:NX]
    blob = np.exp(-0.5 * ((xx - x0[0]) ** 2 + (yy - y0[0]) ** 2) / BLOB_SIGMA ** 2)
    other = np.exp(-0.5 * ((xx - x0[0] - 6) ** 2 + (yy - y0[0] - 5) ** 2) / 1.0 ** 2)
    spec = 1.0 + 0.02 * np.arange(NW)
    data = (galaxy_level * blob[None] * spec[:, None, None] + 4.0 * other[None]
            + bkg_level * (1.0 + 0.01 * xx)[None] + rng.normal(0, 0.5, (NW, NY, NX)))
    var = np.full((NW, NY, NX), 0.25) * (1.0 + 0.1 * rng.rand(NW, NY, NX))
    data[NOTCH[0]:NOTCH[1]] = np.nan
    var[NOTCH[0]:NOTCH[1]] = 0.0
    hd = h.copy()
    hd["BUNIT"] = "10**-20 erg Angstrom-1 s-1 cm-2"
    hs = h.copy()
    hs["BUNIT"] = "10**-40 erg2 Angstrom-2 s-2 cm-4"
    data, var = data.astype(np.float32), var.astype(np.float32)
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(data, hd, name="DATA"),
                  fits.ImageHDU(var, hs, name="STAT")]).writeto(str(path))
    return data.astype(np.float64), var.astype(np.float64), (float(x0[0]), float(y0[0]))


def make_segmap(path):
    """Segmentation map on its own finer, offset grid: the target disk and a second source."""
    ny, nx, pix = 120, 130, 0.1
    h = fits.Header()
    h["CTYPE1"], h["CTYPE2"] = "RA---TAN", "DEC--TAN"
    h["CRVAL1"], h["CRVAL2"] = RA0 + 0.3 / 3600.0, DEC0 - 0.2 / 3600.0
    h["CRPIX1"], h["CRPIX2"] = 60.0, 55.0
    h["CD1_1"], h["CD1_2"], h["CD2_1"], h["CD2_2"] = -pix / 3600.0, 0.0, 0.0, pix / 3600.0
    w = WCS(h)
    yy, xx = np.mgrid[0:ny, 0:nx]
    ra, dec = w.all_pix2world(xx.astype(float), yy.astype(float), 0)
    dx = (ra - RA0) * np.cos(np.radians(DEC0)) * 3600.0
    dy = (dec - DEC0) * 3600.0
    seg = np.zeros((ny, nx), dtype=np.int32)
    seg[np.hypot(dx, dy) < 0.65] = SEG_ID
    seg[np.hypot(dx + 6 * PIX, dy - 5 * PIX) < 0.4] = OTHER_ID    # RA grows to the east (-x)
    fits.PrimaryHDU(seg, h).writeto(str(path))
    return seg, w


@pytest.fixture
def dataset(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    data, var, (cx, cy) = make_cube(data_dir / "cube.fits")
    make_segmap(data_dir / "seg.fits")
    return {"dir": data_dir, "data": data, "var": var, "cx": cx, "cy": cy, "tmp": tmp_path}


def write_target(tmp_path, data_dir, name="SYN", **sections):
    cfg = {
        "target": {"name": name, "ra": RA0, "dec": DEC0, "z": 0.3},
        "paths": {"data_dir": str(data_dir)},
        "muse": {"cube": "cube.fits", "wave_medium": "air"},
        "segmap": {"file": "seg.fits"},
        # the legacy ring and error formula unless a test asks otherwise
        "spectrum": {"background": "ring", "errors": "legacy"},
        "bands": [{"key": "r", "image": "r.fits", "filter_curve": "r.txt",
                   "flux_method": "as_is", "mag_method": "photflam"}],
        "cosmology": "FlatLambdaCDM(H0=70, Om0=0.3)",
    }
    for k, v in sections.items():
        cfg.setdefault(k, {}).update(v)
    path = tmp_path / (name + ".yaml")
    path.write_text(yaml.safe_dump(cfg))
    return path


def make_ctx(target_yaml, tmp_path, stage):
    settings = Settings({"envs": {"fitting": "python"}, "output_root": str(tmp_path / "runs"),
                         "read_only_roots": []}, tmp_path / "settings.yaml")
    cfg = load_config(target_yaml)
    return Context(cfg, settings, Layout(cfg, settings), stage)


def legacy_reference(data, var, gal, clean, subtract):
    """contamination.py:130-186 + main.py:121-124, straight from the full arrays."""
    d = data.astype(np.float64)
    v = var.astype(np.float64)
    flux = np.sum(d[:, gal], axis=1)
    fvar = np.sum(v[:, gal], axis=1)
    bg = d[:, clean]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(bg, axis=1)
        std = np.nan_to_num(np.nanstd(bg, axis=1, ddof=1), nan=0.0, posinf=0.0)
    n = int(gal.sum())
    if subtract:
        flux = flux - n * mean
        fvar = fvar + n * std ** 2
    return flux * 1e-20, np.sqrt(fvar) * 1e-20, mean, std


# ---------------------------------------------------------------------------
# units, axes, masks
# ---------------------------------------------------------------------------

def test_unit_scale_is_exact_for_muse_units():
    assert extract.unit_scale("10**-20 erg Angstrom-1 s-1 cm-2") == 1e-20
    assert extract.unit_scale("10**(-20)*erg/s/cm**2/Angstrom") == 1e-20
    assert extract.unit_scale("erg/s/cm2/Angstrom") == 1.0
    assert extract.unit_scale("10**-40 erg2 Angstrom-2 s-2 cm-4", extract.FLAM ** 2) == 1e-40
    # 1 W m^-2 nm^-1 = 100 erg s^-1 cm^-2 A^-1
    assert np.isclose(extract.unit_scale("1e-17 W/m2/nm"), 1e-15)


def test_cube_info(dataset):
    info = extract.CubeInfo(dataset["dir"] / "cube.fits")
    assert info.shape == (NW, NY, NX)
    assert info.header_medium == "air"
    assert info.flux_scale == 1e-20
    np.testing.assert_array_equal(info.wave, 5000.0 + 1.25 * np.arange(NW))
    assert np.isclose(extract.pixel_scale_arcsec(info.wcs), PIX)


def test_annulus_mask_is_open_inside_closed_outside():
    m = extract.annulus_mask((11, 11), 5.0, 5.0, 1.0, 1.0, 2.0)
    assert not m[5, 5] and not m[5, 6]          # r = 0, r = 1 (inner edge excluded)
    assert m[5, 7] and m[6, 6]                  # r = 2 (outer edge included), r = sqrt 2
    assert not m[5, 8]


def test_circle_mask_matches_mpdaf_aperture(dataset):
    pytest.importorskip("mpdaf")                # the optional `ifu` extra
    from mpdaf.obj import Cube
    import astropy.units as u

    path = dataset["dir"] / "cube.fits"
    info = extract.CubeInfo(path)
    cube = Cube(filename=str(path))
    for radius in (0.3, 0.75, 1.1):
        mask = extract.circle_aperture_mask(info.wcs, info.spatial_shape, RA0, DEC0, radius)
        ref = cube.aperture((DEC0, RA0), radius, unit_center=u.deg, unit_radius=u.arcsec)
        mine = np.sum(dataset["data"].astype(np.float64)[:, mask], axis=1)
        ok = np.isfinite(mine)
        np.testing.assert_allclose(mine[ok], ref.data.data[ok], rtol=1e-10)


# ---------------------------------------------------------------------------
# extraction
# ---------------------------------------------------------------------------

def _masks(dataset):
    """Galaxy disk, and an annulus clear of the galaxy wings and of the second source."""
    info = extract.CubeInfo(dataset["dir"] / "cube.fits")
    yy, xx = np.mgrid[0:NY, 0:NX]
    r = np.hypot(xx - dataset["cx"], yy - dataset["cy"])
    gal = r < 3.2
    ann = extract.annulus_mask((NY, NX), dataset["cx"], dataset["cy"], PIX, 6 * PIX, 12 * PIX)
    src = np.hypot(xx - dataset["cx"] - 6, yy - dataset["cy"] - 5) < 4.5
    return info, gal, ann & ~src


@pytest.mark.parametrize("subtract", [True, False])
def test_extract_matches_legacy_formula(dataset, subtract):
    info, gal, clean = _masks(dataset)
    res = extract.extract_spectrum(info, gal, clean, subtract=subtract)
    flux, err, mean, std = legacy_reference(dataset["data"], dataset["var"], gal, clean, subtract)
    np.testing.assert_array_equal(np.isfinite(res["flux"]), np.isfinite(flux))
    ok = np.isfinite(flux)
    np.testing.assert_allclose(res["flux"][ok], flux[ok], rtol=1e-13, atol=0)
    np.testing.assert_allclose(res["err"], err, rtol=1e-13)
    n = int(gal.sum())
    assert res["n_gal"] == n and res["n_clean"] == int(clean.sum())
    assert res["subtracted"] is subtract
    np.testing.assert_allclose(res["err_muse"],
                               np.sqrt(np.sum(dataset["var"].astype(float)[:, gal], axis=1)) * 1e-20,
                               rtol=1e-13)
    np.testing.assert_allclose(res["err"] ** 2, res["err_muse"] ** 2 + res["err_bg"] ** 2,
                               rtol=1e-12)
    if subtract:
        np.testing.assert_allclose(res["err_bg"], np.sqrt(n) * std * 1e-20, rtol=1e-13)
        np.testing.assert_allclose(res["bkg"][ok], n * mean[ok] * 1e-20, rtol=1e-13)
        np.testing.assert_allclose(res["flux"][ok], res["flux_raw"][ok] - res["bkg"][ok],
                                   rtol=1e-12, atol=1e-30)
    else:
        assert np.all(res["err_bg"] == 0) and np.all(res["bkg"] == 0)
        np.testing.assert_array_equal(res["err"], res["err_muse"])
    # the notch: NaN flux, zero error, like the legacy file
    assert np.all(~np.isfinite(res["flux"][NOTCH[0]:NOTCH[1]]))
    assert np.all(res["err"][NOTCH[0]:NOTCH[1]] == 0)


def test_extract_nan_policy_and_chunking(dataset, tmp_path):
    data, var = dataset["data"].copy(), dataset["var"].copy()
    info, gal, clean = _masks(dataset)
    gy, gx = np.argwhere(gal)[0]
    cy_, cx_ = np.argwhere(clean)[0]
    data[3, gy, gx] = np.nan           # a galaxy spaxel: propagates
    data[5, cy_, cx_] = np.nan         # an annulus spaxel: ignored
    hdul = fits.open(str(dataset["dir"] / "cube.fits"))
    hdul["DATA"].data = data.astype(np.float32)
    path = tmp_path / "cube_nan.fits"
    hdul.writeto(str(path))
    hdul.close()
    info = extract.CubeInfo(path)
    res = extract.extract_spectrum(info, gal, clean, subtract=True)
    assert not np.isfinite(res["flux"][3])
    assert np.isfinite(res["flux"][5])
    ref = extract.extract_spectrum(info, gal, clean, subtract=True, chunk_mb=1e-4)   # 1 plane
    for k in ("flux", "err", "err_muse", "err_bg", "bkg"):   # nanstd differs at round-off level
        np.testing.assert_allclose(res[k], ref[k], rtol=1e-13, atol=0)


def test_background_is_removed(dataset):
    """Galaxy + uniform background: the subtraction recovers the galaxy alone."""
    info, gal, clean = _masks(dataset)
    res = extract.extract_spectrum(info, gal, clean, subtract=True)
    h = _cube_header(NY, NX, NW)
    w = WCS(h).celestial
    x0, y0 = w.all_world2pix([RA0], [DEC0], 0)
    yy, xx = np.mgrid[0:NY, 0:NX]
    blob = np.exp(-0.5 * ((xx - x0[0]) ** 2 + (yy - y0[0]) ** 2) / BLOB_SIGMA ** 2)
    other = np.exp(-0.5 * ((xx - x0[0] - 6) ** 2 + (yy - y0[0] - 5) ** 2) / 1.0 ** 2)
    truth = (5.0 * blob[gal].sum() * (1.0 + 0.02 * np.arange(NW))
             + 4.0 * other[gal].sum()) * 1e-20
    ok = np.isfinite(res["flux"])
    pull = (res["flux"][ok] - truth[ok]) / res["err"][ok]
    assert abs(np.mean(pull)) < 1.0 and np.std(pull) < 2.0
    assert np.mean(res["flux_raw"][ok] - truth[ok]) > 5 * np.mean(res["err"][ok])


# ---------------------------------------------------------------------------
# the stage
# ---------------------------------------------------------------------------

def test_spectrum_stage_segmap(dataset):
    from markhor.stages import spectrum

    target = write_target(dataset["tmp"], dataset["dir"],
                          spectrum={"annulus_kpc": [3.0, 12.0]})
    ctx = make_ctx(target, dataset["tmp"], "spectrum")
    summary = spectrum.run(ctx)
    json.dumps(summary)
    for key in ("spectrum", "plot", "masks_plot"):
        assert ctx.product(key).is_file()
    with fits.open(str(ctx.product("spectrum"))) as h:
        t = h["SPECTRUM"]
        assert t.columns.names == ["WAVE", "FLUX", "ERR", "ERR_MUSE", "ERR_BG", "BKG"]
        hdr = t.header.copy()
        d = {c: np.array(t.data[c]) for c in t.columns.names}
        assert hdr["AIRORVAC"] == "air" and hdr["CALIBRAT"] is False and hdr["CONTSUB"] is True
        assert hdr["Z"] == 0.3 and hdr["SEGID"] == SEG_ID
        assert hdr["ANNIN_KPC"] == 3.0 and hdr["ANNOUT_KPC"] == 12.0
        assert hdr["COSMO"] == "FlatLambdaCDM(H0=70, Om0=0.3)"
        assert hdr["FLUXUNIT"] == "erg/s/cm2/Angstrom"
        assert hdr["NGALPIX"] == summary["n_gal_spaxels"] > 0
        assert hdr["NANNPIX"] == summary["n_clean_annulus_spaxels"] > 0
    ok = d["ERR"] > 0
    np.testing.assert_allclose(d["ERR"][ok] ** 2, d["ERR_MUSE"][ok] ** 2 + d["ERR_BG"][ok] ** 2,
                               rtol=1e-12)
    # the galaxy mask is the reprojected segment: compare with the legacy formula directly
    from markhor.imaging import load_segmap, reproject_segmap
    seg, sw = load_segmap(dataset["dir"] / "seg.fits")
    info = extract.CubeInfo(dataset["dir"] / "cube.fits")
    som = reproject_segmap(seg, sw, info.wcs, (NY, NX))
    as_per_kpc = 1.0 / ctx.cosmo.kpc_proper_per_arcmin(0.3).to("kpc/arcsec").value
    ann = extract.annulus_mask((NY, NX), dataset["cx"], dataset["cy"], PIX, 3.0 * as_per_kpc,
                               12.0 * as_per_kpc)
    flux, err, _, _ = legacy_reference(dataset["data"], dataset["var"], som == SEG_ID,
                                       ann & (som == 0), True)
    ok = np.isfinite(flux)
    np.testing.assert_allclose(d["FLUX"][ok], flux[ok], rtol=1e-12)
    np.testing.assert_allclose(d["ERR"], err, rtol=1e-12)


def test_spectrum_stage_circle_without_subtraction(dataset):
    pytest.importorskip("mpdaf")                # extraction: circle needs the optional `ifu` extra
    from markhor.stages import spectrum

    target = write_target(dataset["tmp"], dataset["dir"], name="CIRC",
                          spectrum={"extraction": "circle", "aperture_kpc": 4.0,
                                    "subtract_contamination": False})
    ctx = make_ctx(target, dataset["tmp"], "spectrum")
    summary = spectrum.run(ctx)
    assert summary["extraction"] == "circle" and not summary["contamination_subtracted"]
    d = fits.getdata(str(ctx.product("spectrum")), "SPECTRUM")
    hdr = fits.getheader(str(ctx.product("spectrum")), "SPECTRUM")
    assert hdr["CONTSUB"] is False and hdr["EXTRACT"] == "circle"
    assert np.all(d["ERR_BG"] == 0) and np.all(d["BKG"] == 0)
    np.testing.assert_array_equal(d["ERR"], d["ERR_MUSE"])
    info = extract.CubeInfo(dataset["dir"] / "cube.fits")
    radius = 4.0 / ctx.cosmo.kpc_proper_per_arcmin(0.3).to("kpc/arcsec").value
    mask = extract.circle_aperture_mask(info.wcs, info.spatial_shape, RA0, DEC0, radius)
    ref = np.sum(dataset["data"].astype(np.float64)[:, mask], axis=1) * 1e-20
    ok = np.isfinite(ref)
    np.testing.assert_allclose(d["FLUX"][ok], ref[ok], rtol=1e-12)


def test_apply_astrometry(dataset):
    from markhor.stages import spectrum

    # the MUSE WCS is 1 spaxel off in RA: dRA cos(dec) = +PIX means true RA = RA_wcs - PIX
    target = write_target(dataset["tmp"], dataset["dir"], name="AST",
                          spectrum={"apply_astrometry": True})
    ctx = make_ctx(target, dataset["tmp"], "spectrum")
    with pytest.raises(MissingInput):
        spectrum.run(ctx)
    offsets = ctx.product("offsets", stage="astrometry")
    offsets.write_text(json.dumps({
        "reference": "r", "detect_band": "r", "offsets": {},
        "muse": {"dra_arcsec": PIX, "ddec_arcsec": 0.0, "dra_err": 0.01, "ddec_err": 0.01,
                 "n_sources": 5, "source": "measured"}}))
    spectrum.run(ctx)
    shifted = fits.getdata(str(ctx.product("spectrum")), "SPECTRUM")
    hdr = fits.getheader(str(ctx.product("spectrum")), "SPECTRUM")
    assert hdr["ASTROM"] is True and hdr["MUSEDRA"] == PIX

    target0 = write_target(dataset["tmp"], dataset["dir"], name="NOAST")
    ctx0 = make_ctx(target0, dataset["tmp"], "spectrum")
    assert not ctx0.layout.product("astrometry", "offsets", create_dir=False).exists()
    spectrum.run(ctx0)                   # a missing offsets file is fine when not applied
    plain = fits.getdata(str(ctx0.product("spectrum")), "SPECTRUM")

    # corrected CRVAL1 = RA0 - PIX/cos(dec): pixel x now sees the sky that pixel x+1 saw,
    # so the reprojected segment moves by one spaxel to -x
    from markhor.imaging import load_segmap, reproject_segmap
    seg, sw = load_segmap(dataset["dir"] / "seg.fits")
    info = extract.CubeInfo(dataset["dir"] / "cube.fits")
    gal = reproject_segmap(seg, sw, info.wcs, (NY, NX)) == SEG_ID
    gal_shift = np.roll(gal, -1, axis=1)
    raw_shift = np.sum(dataset["data"].astype(np.float64)[:, gal_shift], axis=1) * 1e-20
    raw_plain = np.sum(dataset["data"].astype(np.float64)[:, gal], axis=1) * 1e-20
    ok = np.isfinite(raw_shift) & np.isfinite(shifted["BKG"])
    np.testing.assert_allclose(shifted["FLUX"][ok] + shifted["BKG"][ok], raw_shift[ok], rtol=1e-9)
    np.testing.assert_allclose(plain["FLUX"][ok] + plain["BKG"][ok], raw_plain[ok], rtol=1e-9)
    assert not np.allclose(raw_shift[ok], raw_plain[ok], rtol=1e-3, atol=0)


# ---------------------------------------------------------------------------
# spaxel validity (muse.valid_spaxels)
# ---------------------------------------------------------------------------

def _write_cube(path, data, var=None):
    """DATA (+ STAT unless ``var`` is None) with the synthetic cube header."""
    nw, ny, nx = data.shape
    h = _cube_header(ny, nx, nw)
    hd = h.copy()
    hd["BUNIT"] = "10**-20 erg Angstrom-1 s-1 cm-2"
    hdus = [fits.PrimaryHDU(), fits.ImageHDU(data.astype(np.float32), hd, name="DATA")]
    if var is not None:
        hs = h.copy()
        hs["BUNIT"] = "10**-40 erg2 Angstrom-2 s-2 cm-4"
        hdus.append(fits.ImageHDU(var.astype(np.float32), hs, name="STAT"))
    fits.HDUList(hdus).writeto(str(path))
    return path


# 40 planes, 10 of them a NaN notch. valid_spaxels samples planes
# [1, 3, 6, 8, 11, 13, 16, 18, 21, 23, 26, 28, 31, 33, 36, 38]; 11-18 are in the notch, so
# 12 planes are used and a spaxel needs STAT > 0 on 6 of them.
VNW, VNY, VNX = 40, 12, 14
VNOTCH = (10, 20)
# spaxel -> planes with STAT = 0 (finite DATA). Sampled, used planes hit: 4, 5, 6, 7, 8.
PARTIAL = {(2, 10): (20, 30), (3, 10): (20, 33), (4, 10): (20, 35), (5, 10): (20, 37),
           (6, 10): ((0, 10), (20, 30))}
PARTIAL_VALID = {(2, 10): True, (3, 10): True, (4, 10): True, (5, 10): False, (6, 10): False}


def validity_cube(seed=1):
    """(data, var, expected valid map) with every kind of invalid spaxel."""
    rng = np.random.RandomState(seed)
    data = rng.normal(1.0, 0.1, (VNW, VNY, VNX))
    var = np.full((VNW, VNY, VNX), 0.25)
    want = np.ones((VNY, VNX), dtype=bool)
    data[:, :, :3] = -0.19             # off the footprint: finite, non-zero DATA, STAT = 0
    var[:, :, :3] = 0.0
    want[:, :3] = False
    data[:, 5, 7] = np.nan             # no data at all
    want[5, 7] = False
    var[:, 6, 8] = np.nan              # non-finite variance
    want[6, 8] = False
    var[:, 7, 9] = -1.0                # negative variance
    want[7, 9] = False
    for (y, x), ranges in PARTIAL.items():
        if isinstance(ranges[0], tuple):
            for lo, hi in ranges:
                var[lo:hi, y, x] = 0.0
        else:
            var[ranges[0]:ranges[1], y, x] = 0.0
        want[y, x] = PARTIAL_VALID[(y, x)]
    data[VNOTCH[0]:VNOTCH[1]] = np.nan  # the AO notch: DATA NaN, STAT 0 everywhere
    var[VNOTCH[0]:VNOTCH[1]] = 0.0
    return data, var, want


def test_valid_spaxels_stat_zero_nan_and_notch(tmp_path):
    data, var, want = validity_cube()
    path = _write_cube(tmp_path / "cube.fits", data, var)
    valid, info = extract.valid_spaxels(path, return_info=True)
    assert valid.dtype == bool and valid.shape == (VNY, VNX)
    np.testing.assert_array_equal(info["planes"], [1, 3, 6, 8, 11, 13, 16, 18, 21, 23, 26, 28,
                                                   31, 33, 36, 38])
    np.testing.assert_array_equal(info["planes"][~info["used"]], [11, 13, 16, 18])
    assert info["n_used"] == 12
    np.testing.assert_array_equal(valid, want)
    # a CubeInfo gives the same answer as the path
    np.testing.assert_array_equal(extract.valid_spaxels(extract.CubeInfo(path)), want)
    # counting the notch planes as bad would drop (3, 10) and (4, 10): 7 and 6 of 16
    assert valid[3, 10] and valid[4, 10]
    # more planes than the cube has: every plane is read once
    _, info = extract.valid_spaxels(path, n_planes=100, return_info=True)
    assert info["planes"].size == VNW and info["n_used"] == VNW - (VNOTCH[1] - VNOTCH[0])


def test_valid_spaxels_without_stat_and_all_blank(tmp_path):
    data, var, _ = validity_cube()
    path = _write_cube(tmp_path / "nostat.fits", data)
    with pytest.raises(ValueError, match="STAT"):
        extract.CubeInfo(path)
    assert extract.CubeInfo(path, require_stat=False).stat_ext is None
    valid = extract.valid_spaxels(path)
    want = np.ones((VNY, VNX), dtype=bool)
    want[5, 7] = False                 # without STAT, finite DATA is all that is asked
    np.testing.assert_array_equal(valid, want)

    blank = _write_cube(tmp_path / "blank.fits", np.full((6, 4, 5), np.nan), np.zeros((6, 4, 5)))
    valid, info = extract.valid_spaxels(blank, return_info=True)
    assert info["n_used"] == 0 and not valid.any()


def test_valid_spaxels_mode():
    from markhor.config import Section

    def cfg(value):
        return Section({"muse": {"valid_spaxels": value}})

    assert extract.valid_spaxels_mode(cfg("stat")) == "stat"
    assert extract.valid_spaxels_mode(cfg("none")) == "none"
    assert extract.valid_spaxels_mode(cfg(None)) == "none"
    assert extract.valid_spaxels_mode(cfg(False)) == "none"
    assert extract.valid_spaxels_mode(Section({"muse": {}})) == "stat"
    with pytest.raises(ValueError, match="valid_spaxels"):
        extract.valid_spaxels_mode(cfg("finite"))


def _stage_masks(ctx, cube_path, r_in_kpc, r_out_kpc):
    """Galaxy segment and clean annulus on the MUSE grid, as the stage builds them."""
    from markhor.imaging import load_segmap, reproject_segmap
    seg, sw = load_segmap(Path(ctx.cfg.segmap.file))
    info = extract.CubeInfo(cube_path)
    som = reproject_segmap(seg, sw, info.wcs, (NY, NX))
    cx, cy = extract.sky_to_pixel(info.wcs, RA0, DEC0)
    as_per_kpc = 1.0 / ctx.cosmo.kpc_proper_per_arcmin(ctx.cfg.z).to("kpc/arcsec").value
    ann = extract.annulus_mask((NY, NX), cx, cy, PIX, r_in_kpc * as_per_kpc,
                               r_out_kpc * as_per_kpc)
    return info, som == SEG_ID, ann & (som == 0)


def _invalidated_dataset(dataset, spaxels, name):
    """A copy of the synthetic cube with STAT = 0 (DATA kept finite) on ``spaxels``."""
    var = dataset["var"].copy()
    for y, x in spaxels:
        var[:, y, x] = 0.0
    sub = dataset["tmp"] / name
    sub.mkdir()
    _write_cube(sub / "cube.fits", dataset["data"], var)
    (sub / "seg.fits").symlink_to(dataset["dir"] / "seg.fits")
    return sub, var


def _read_spectrum(ctx):
    with fits.open(str(ctx.product("spectrum"))) as h:
        return ({c: np.array(h["SPECTRUM"].data[c]) for c in h["SPECTRUM"].columns.names},
                h["SPECTRUM"].header.copy())


COLUMNS = ("WAVE", "FLUX", "ERR", "ERR_MUSE", "ERR_BG", "BKG")


def test_spectrum_stage_drops_invalid_spaxels(dataset):
    """STAT = 0 on one galaxy and three clean-annulus spaxels: 'stat' leaves them out of the
    sums and counts them; 'none' is exactly the old extraction over every spaxel."""
    from markhor.stages import spectrum

    ann_kpc = [3.0, 12.0]
    probe = write_target(dataset["tmp"], dataset["dir"], name="PROBE",
                         spectrum={"annulus_kpc": ann_kpc})
    _, gal, clean = _stage_masks(make_ctx(probe, dataset["tmp"], "spectrum"),
                                 dataset["dir"] / "cube.fits", *ann_kpc)
    bad = [tuple(np.argwhere(gal)[0])] + [tuple(p) for p in np.argwhere(clean)[[0, 5, 9]]]
    sub, var = _invalidated_dataset(dataset, bad, "invalid")
    valid = np.ones((NY, NX), dtype=bool)
    for y, x in bad:
        valid[y, x] = False

    out = {}
    for mode in ("stat", "none"):
        target = write_target(dataset["tmp"], sub, name="INV_" + mode,
                              muse={"valid_spaxels": mode}, spectrum={"annulus_kpc": ann_kpc})
        ctx = make_ctx(target, dataset["tmp"], "spectrum")
        info, gal, clean = _stage_masks(ctx, sub / "cube.fits", *ann_kpc)
        out[mode] = (spectrum.run(ctx),) + _read_spectrum(ctx) + (info, gal, clean)

    summary, d, hdr, info, gal, clean = out["stat"]
    assert summary["valid_spaxels"] == "stat" and hdr["VALIDSPX"] == "stat"
    assert summary["n_gal_invalid"] == hdr["NGALBAD"] == 1
    assert summary["n_annulus_invalid"] == hdr["NANNBAD"] == 3
    assert summary["n_cube_invalid_spaxels"] == 4
    assert hdr["NGALPIX"] == int(gal.sum()) - 1 and hdr["NANNPIX"] == int(clean.sum()) - 3
    flux, err, _, _ = legacy_reference(dataset["data"], var, gal & valid, clean & valid, True)
    ok = np.isfinite(flux)
    np.testing.assert_allclose(d["FLUX"][ok], flux[ok], rtol=1e-12)
    np.testing.assert_allclose(d["ERR"], err, rtol=1e-12)

    # none: the old stage, i.e. extract_spectrum over the unmasked segment and annulus
    summary, d, hdr, info, gal, clean = out["none"]
    assert summary["valid_spaxels"] == "none" and hdr["VALIDSPX"] == "none"
    assert summary["n_gal_invalid"] is None and summary["n_annulus_invalid"] is None
    assert "NGALBAD" not in hdr and "NANNBAD" not in hdr
    assert hdr["NGALPIX"] == int(gal.sum()) and hdr["NANNPIX"] == int(clean.sum())
    cy = int(round(extract.sky_to_pixel(info.wcs, RA0, DEC0)[1]))
    old = extract.extract_spectrum(info, gal, clean, subtract=True,
                                   extra_rows=range(cy - 40, cy + 40))
    for col in COLUMNS:
        np.testing.assert_array_equal(d[col], old[col.lower()])
    assert not np.array_equal(d["FLUX"], out["stat"][1]["FLUX"])


def test_spectrum_stage_fails_when_the_galaxy_is_off_the_footprint(dataset):
    from markhor.stages import spectrum

    probe = write_target(dataset["tmp"], dataset["dir"], name="PROBE2")
    _, gal, _ = _stage_masks(make_ctx(probe, dataset["tmp"], "spectrum"),
                             dataset["dir"] / "cube.fits", 1.0, 14.0)
    n_bad = int(np.ceil(0.1 * gal.sum())) + 1
    sub, _ = _invalidated_dataset(dataset, [tuple(p) for p in np.argwhere(gal)[:n_bad]], "offfp")
    ctx = make_ctx(write_target(dataset["tmp"], sub, name="OFFFP"), dataset["tmp"], "spectrum")
    with pytest.raises(RuntimeError, match="galaxy-aperture spaxels"):
        spectrum.run(ctx)
    ctx = make_ctx(write_target(dataset["tmp"], sub, name="OFFFP_NONE",
                                muse={"valid_spaxels": "none"}), dataset["tmp"], "spectrum")
    assert spectrum.run(ctx)["n_gal_spaxels"] == int(gal.sum())


# ---------------------------------------------------------------------------
# a footprint edge that moves with wavelength (stat_edge) and the NaN guard
# ---------------------------------------------------------------------------

# 1000 planes: a 20-plane notch and a blank last plane leave 979 covered, so stat_edge's
# 0.5% limit is 4.9 planes. spaxel -> covered planes it lacks data on, and kept or not.
CNW, CNY, CNX = 1000, 6, 7
CNOTCH = (100, 120)
COVERAGE = {(2, 3): (199, False),     # DATA NaN from plane 800 on: the edge sweeps past it
            (4, 2): (6, False),       # STAT NaN on 6 planes: 0.61%
            (3, 3): (2, True),        # STAT = 0 on 2 planes (DATA finite): 0.20%
            (4, 4): (1, True)}        # DATA NaN on 1 plane


def coverage_cube(tmp_path):
    rng = np.random.RandomState(3)
    data = rng.normal(1.0, 0.1, (CNW, CNY, CNX))
    var = np.full((CNW, CNY, CNX), 0.25)
    data[CNOTCH[0]:CNOTCH[1]] = np.nan
    var[CNOTCH[0]:CNOTCH[1]] = 0.0
    data[-1] = np.nan                  # the cube's last plane, blank everywhere
    data[800:, 2, 3] = np.nan
    var[300:306, 4, 2] = np.nan
    var[50:52, 3, 3] = 0.0
    data[200, 4, 4] = np.nan
    data[:, 1, 1] = np.nan             # outside the aperture: no data at all
    mask = np.zeros((CNY, CNX), dtype=bool)
    mask[1:5, 2:6] = True
    return extract.CubeInfo(_write_cube(tmp_path / "coverage.fits", data, var)), mask


def test_aperture_coverage_counts_missing_covered_planes(tmp_path):
    info, mask = coverage_cube(tmp_path)
    cov = extract.aperture_coverage(info, mask)
    want_covered = np.ones(CNW, dtype=bool)
    want_covered[CNOTCH[0]:CNOTCH[1]] = False
    want_covered[-1] = False
    np.testing.assert_array_equal(cov["covered"], want_covered)
    assert cov["n_covered"] == 979
    want = np.zeros((CNY, CNX), dtype=int)
    for (y, x), (n, _) in COVERAGE.items():
        want[y, x] = n
    np.testing.assert_array_equal(cov["missing"], want)
    tiny = extract.aperture_coverage(info, mask, chunk_mb=1e-4)        # one plane at a time
    np.testing.assert_array_equal(tiny["missing"], want)
    empty = extract.aperture_coverage(info, np.zeros((CNY, CNX), dtype=bool))
    assert empty["n_covered"] == 0 and not empty["missing"].any()


def test_drop_partly_covered_keeps_sporadic_holes(tmp_path, caplog):
    import logging
    from markhor.stages import spectrum

    class Ctx(object):
        log = logging.getLogger("t.partial")
    info, mask = coverage_cube(tmp_path)
    with caplog.at_level(logging.WARNING, logger="t.partial"):
        kept, n = spectrum._drop_partly_covered(Ctx(), info, mask, n_off=4)
    dropped = [p for p, (_, keep) in COVERAGE.items() if not keep]
    assert n == len(dropped) == 2
    want = mask.copy()
    for y, x in dropped:
        want[y, x] = False
    np.testing.assert_array_equal(kept, want)
    assert "Off the cube or partly covered: 6 of 20 spaxels (30.0%)" in caplog.text


def _guard_res(nw=1000):
    return {"wave": 4750.0 + 1.25 * np.arange(nw), "flux": np.ones(nw), "err": np.ones(nw),
            "n_gal_finite": np.full(nw, 10)}


def test_nan_guard_warns_on_runs_and_fails_above_the_limit(caplog):
    import logging
    from markhor.stages import spectrum

    class Ctx(object):
        log = logging.getLogger("t.nan")
    res = _guard_res()
    res["flux"][100:200] = np.nan      # the AO notch: no galaxy spaxel has data, not counted
    res["n_gal_finite"][100:200] = 0
    res["flux"][300:309] = np.nan      # a 9-pixel run: counted, no warning
    with caplog.at_level(logging.WARNING, logger="t.nan"):
        frac, runs = spectrum._nan_guard(Ctx(), res)
    assert frac == round(9 / 900.0, 6) and runs == [] and not caplog.text
    res["err"][500:512] = np.nan       # 12 pixels: a warning
    with caplog.at_level(logging.WARNING, logger="t.nan"):
        frac, runs = spectrum._nan_guard(Ctx(), res)
    assert frac == round(21 / 900.0, 6)
    assert runs == [[res["wave"][500], res["wave"][511], 12]] and "5375-5389 A" in caplog.text
    res["flux"][600:640] = np.nan      # 61 of 900 = 6.8%: the stage stops
    with pytest.raises(RuntimeError, match="NaN in FLUX or ERR.*stat_edge"):
        spectrum._nan_guard(Ctx(), res)


def _edge_drift_dataset(dataset, spaxel, first_plane, name):
    """A copy of the synthetic cube where ``spaxel`` has no data (DATA NaN, STAT 0) from
    ``first_plane`` on: valid on most sampled planes, NaN on the red ones."""
    data, var = dataset["data"].copy(), dataset["var"].copy()
    data[first_plane:, spaxel[0], spaxel[1]] = np.nan
    var[first_plane:, spaxel[0], spaxel[1]] = 0.0
    sub = dataset["tmp"] / name
    sub.mkdir()
    _write_cube(sub / "cube.fits", data, var)
    (sub / "seg.fits").symlink_to(dataset["dir"] / "seg.fits")
    return sub, data, var


def test_spectrum_stage_stat_edge_drops_partly_covered_spaxels(dataset):
    """A galaxy spaxel without data on planes 20-29 (10 of the 28 covered) passes the
    16-plane test: 'stat' sums it and the NaN guard stops the stage; 'stat_edge' leaves it
    out at every wavelength."""
    from markhor.stages import spectrum

    ann_kpc = [3.0, 12.0]
    probe = write_target(dataset["tmp"], dataset["dir"], name="PROBE3",
                         spectrum={"annulus_kpc": ann_kpc})
    _, gal, clean = _stage_masks(make_ctx(probe, dataset["tmp"], "spectrum"),
                                 dataset["dir"] / "cube.fits", *ann_kpc)
    spaxel = tuple(np.argwhere(gal)[0])
    sub, data, var = _edge_drift_dataset(dataset, spaxel, 20, "drift")
    assert extract.valid_spaxels(sub / "cube.fits")[spaxel]

    ctx = make_ctx(write_target(dataset["tmp"], sub, name="DRIFT_stat",
                                spectrum={"annulus_kpc": ann_kpc}), dataset["tmp"], "spectrum")
    with pytest.raises(RuntimeError, match="10 of the 28 wavelengths"):
        spectrum.run(ctx)

    ctx = make_ctx(write_target(dataset["tmp"], sub, name="DRIFT_edge",
                                muse={"valid_spaxels": "stat_edge"},
                                spectrum={"annulus_kpc": ann_kpc}), dataset["tmp"], "spectrum")
    summary = spectrum.run(ctx)
    d, hdr = _read_spectrum(ctx)
    assert summary["n_gal_partial"] == hdr["NGALPART"] == 1
    assert summary["n_gal_invalid"] == hdr["NGALBAD"] == 1
    assert hdr["NGALPIX"] == int(gal.sum()) - 1 and summary["nan_frac"] == 0.0
    keep = gal.copy()
    keep[spaxel] = False
    flux, err, _, _ = legacy_reference(data, var, keep, clean, True)
    ok = np.isfinite(flux)
    assert ok.sum() == NW - (NOTCH[1] - NOTCH[0])
    np.testing.assert_allclose(d["FLUX"][ok], flux[ok], rtol=1e-12)
    np.testing.assert_allclose(d["ERR"], err, rtol=1e-12)


# ---------------------------------------------------------------------------
# bkg_fraction_at_lines
# ---------------------------------------------------------------------------

Z_GUARD = 0.1163           # Hbeta, [OIII] 5008 and Halpha in MUSE; [OII] 3727 is not


def _guard_windows(wave, z, names, nsigma=3.0):
    from markhor import lines
    out = {}
    for name in names:
        lam = lines.observed_wavelength(name, z, "air")
        out[name] = np.abs(wave - lam) <= nsigma * lines.lsf_sigma(lam)
    return out


def test_bkg_fraction_at_lines_values_and_coverage():
    wave = 4750.0 + 1.25 * np.arange(3680)
    raw = np.ones_like(wave)               # FLUX + BKG = 1 per pixel
    bkg = np.full_like(wave, 0.05)
    win = _guard_windows(wave, Z_GUARD, ("Hbeta", "OIII_5008", "Halpha"))
    bkg[win["Hbeta"]] = 0.3
    bkg[win["Halpha"]] = -0.1              # an over-subtracted sky gives a negative share
    combined, per = extract.bkg_fraction_at_lines(wave, raw - bkg, bkg, Z_GUARD)
    assert list(per) == ["Hbeta", "OIII_5008", "Halpha"]      # no [OII]: below 4750 A
    assert np.isclose(per["Hbeta"], 0.3) and np.isclose(per["OIII_5008"], 0.05)
    assert np.isclose(per["Halpha"], -0.1)
    n = {k: int(v.sum()) for k, v in win.items()}
    assert 4 <= n["Hbeta"] <= 7            # +-3 sigma_LSF ~ +-3.5 A on 1.25 A pixels
    want = (0.3 * n["Hbeta"] + 0.05 * n["OIII_5008"] - 0.1 * n["Halpha"]) / sum(n.values())
    assert np.isclose(combined, want)

    # [OII] 3727 counts when it is covered
    blue = 3600.0 + 1.25 * np.arange(800)                   # 3600-4599 A: [OII] at z = 0.1
    _, per = extract.bkg_fraction_at_lines(blue, np.ones_like(blue), np.zeros_like(blue), 0.1)
    assert list(per) == ["OII_3727"] and per["OII_3727"] == 0.0

    # a line whose centre is in the (NaN) notch drops out, NaN pixels are left out of a window
    flux = raw - bkg
    flux[win["Hbeta"]] = np.nan
    edge = np.where(win["OIII_5008"])[0][0]
    flux[edge] = np.nan
    combined, per = extract.bkg_fraction_at_lines(wave, flux, bkg, Z_GUARD)
    assert "Hbeta" not in per and np.isclose(per["OIII_5008"], 0.05)

    # nothing covered, and a non-positive denominator
    assert extract.bkg_fraction_at_lines(wave, raw, bkg, 3.0) == (None, {})
    combined, per = extract.bkg_fraction_at_lines(wave, -2 * bkg, bkg, Z_GUARD,
                                                  names=("OIII_5008",))
    assert np.isnan(per["OIII_5008"]) and np.isnan(combined)


def test_bkg_fraction_window_is_three_lsf_sigma():
    from markhor import lines
    lam = lines.observed_wavelength("Hbeta", Z_GUARD, "air")
    sig = lines.lsf_sigma(lam)
    wave = lam + np.array([-3.2, -2.95, -1.0, 0.0, 1.0, 2.95, 3.2]) * sig
    bkg = np.array([0.9, 0.2, 0.2, 0.2, 0.2, 0.2, 0.9])      # only the outermost pixels differ
    combined, per = extract.bkg_fraction_at_lines(wave, 1.0 - bkg, bkg, Z_GUARD, names=("Hbeta",))
    assert np.isclose(per["Hbeta"], 0.2) and np.isclose(combined, 0.2)
    combined, per = extract.bkg_fraction_at_lines(wave, 1.0 - bkg, bkg, Z_GUARD, names=("Hbeta",),
                                                  nsigma=3.5)
    assert np.isclose(per["Hbeta"], (0.2 * 5 + 0.9 * 2) / 7.0)


class _Log(object):
    def __init__(self):
        self.records = []

    def info(self, msg, *args):
        self.records.append(("info", msg % args))

    def warning(self, msg, *args):
        self.records.append(("warning", msg % args))


def test_bkg_fraction_guard_in_the_stage(dataset):
    """The stage warns above spectrum.bkg_fraction_warn (combined or any one line) and
    reports every line."""
    from types import SimpleNamespace
    from markhor.stages import spectrum

    cfg = load_config(write_target(dataset["tmp"], dataset["dir"], name="GUARD",
                                   target={"z": Z_GUARD}))
    wave = 4750.0 + 1.25 * np.arange(3680)
    win = _guard_windows(wave, Z_GUARD, ("Hbeta", "OIII_5008", "Halpha"))
    bkg = np.full_like(wave, 0.02)
    res = {"wave": wave, "flux": 1.0 - bkg, "bkg": bkg}
    log = _Log()
    combined, per = spectrum._bkg_fraction_guard(SimpleNamespace(cfg=cfg, log=log), res)
    assert np.isclose(combined, 0.02) and set(per) == {"Hbeta", "OIII_5008", "Halpha"}
    assert [lvl for lvl, _ in log.records] == ["info"]

    bkg = bkg.copy()
    warn_at = cfg.spectrum.bkg_fraction_warn
    bkg[win["Hbeta"]] = warn_at + 0.08                        # one line above the threshold
    res = {"wave": wave, "flux": 1.0 - bkg, "bkg": bkg}
    log = _Log()
    combined, per = spectrum._bkg_fraction_guard(SimpleNamespace(cfg=cfg, log=log), res)
    assert combined < warn_at < per["Hbeta"]
    assert log.records[0][0] == "warning" and "Hbeta {:.3f}".format(warn_at + 0.08) in log.records[0][1]
    json.dumps(per)

    res = {"wave": wave, "flux": np.full_like(wave, np.nan), "bkg": bkg}
    log = _Log()
    assert spectrum._bkg_fraction_guard(SimpleNamespace(cfg=cfg, log=log), res) == (None, {})



@pytest.mark.parametrize("min_apertures", [1, 1000])
def test_spectrum_stage_masked_background_and_empirical_errors(dataset, min_apertures):
    from markhor.stages import spectrum

    target = write_target(dataset["tmp"], dataset["dir"], name="MASK{}".format(min_apertures),
                          spectrum={"background": "masked", "errors": "empirical",
                                    "bkg_radius_arcsec": 2.0, "bkg_min_spaxels": 40,
                                    "noise_box_arcsec": 9.0, "noise_avoid_arcsec": 0.5,
                                    "noise_min_apertures": min_apertures})
    ctx = make_ctx(target, dataset["tmp"], "spectrum")
    summary = spectrum.run(ctx)
    json.dumps(summary)
    with fits.open(str(ctx.product("spectrum"))) as h:
        t = h["SPECTRUM"]
        assert t.columns.names == ["WAVE", "FLUX", "ERR", "ERR_MUSE", "ERR_BG", "BKG", "ERR_PROP",
                                   "NOISEFAC"]
        hdr = t.header.copy()
        d = {c: np.array(t.data[c]) for c in t.columns.names}
    assert hdr["BKGMETH"] == "masked" and hdr["BKGGAP"] == 0.8 and hdr["NBKG"] >= 40
    assert summary["background"] == "masked" and summary["n_bkg_spaxels"] == hdr["NBKG"]
    ok = d["ERR_MUSE"] > 0
    if min_apertures == 1:          # enough copies: ERR = f x ERR_MUSE
        assert hdr["ERRMETH"] == "empirical" and hdr["NRAND"] >= 1 and ctx.product("noise").is_file()
        np.testing.assert_allclose(d["ERR"][ok], d["NOISEFAC"][ok] * d["ERR_MUSE"][ok], rtol=1e-12)
        with np.load(str(ctx.product("noise"))) as nz:
            assert nz["percentiles"].shape == (5, NW) and int(nz["n_apertures"]) == hdr["NRAND"]
    else:                           # too few: the rescaled propagated error
        assert hdr["ERRMETH"] == "empirical_fallback" and not ctx.product("noise").exists()
        np.testing.assert_allclose(d["ERR"][ok] ** 2, (d["NOISEFAC"][ok] * d["ERR_MUSE"][ok]) ** 2
                                   + d["ERR_BG"][ok] ** 2, rtol=1e-10)
    np.testing.assert_allclose(d["ERR_PROP"][ok] ** 2, d["ERR_MUSE"][ok] ** 2 + d["ERR_BG"][ok] ** 2,
                               rtol=1e-10)
