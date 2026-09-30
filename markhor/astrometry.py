"""Astrometric offsets between imaging bands from matched-source centroids.

Port of the pre-markhor astrometry/run_astrometry.py and astrometry_lib.py:

1. detect sources on one band (convolved segmentation);
2. drop sources near the QSO and fainter sources crowding a brighter one;
3. in every image, keep sources that are in bounds, unsaturated and above an aperture S/N,
   and refine their position with a centre of mass in a box;
4. the offset of a band is the sigma-clipped mean of the per-source sky offsets
   (band minus reference), as (dRA cos dec, dDec) in arcsec.

Every size is given in arcsec and converted with each image's own WCS pixel scale. The
sign convention is that of ``corrected_wcs``: subtracting the offset from a band's CRVAL
puts it on the reference frame.
"""

from collections import OrderedDict

import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales

from markhor.imaging import corrected_wcs  # noqa: F401  (docs/products.md names it here)

# Detection-kernel FWHM in detect-band pixels (run_astrometry.py:68, HST_FWHM). Like
# astrometry.detect_npix it is a property of the detection image's sampling.
DETECT_FWHM_PIX = 2.5
# Radius of the S/N and saturation apertures: the legacy 5 pixels (run_astrometry.py:69,
# astrometry_lib.py:488) on the 0.03" detection image. Not a config key yet.
APERTURE_ARCSEC = 0.15
# A flat-topped core -- more than PILEUP_NPIX aperture pixels within 1% of the local
# peak -- also marks a source saturated (astrometry_lib.py:249-258).
PILEUP_FRAC = 0.99
PILEUP_NPIX = 5
# Global background clip for detection and S/N (astrometry_lib.py:148, 352).
BKG_CLIP_SIGMA = 3.0
# Sigma clip of the per-source offsets.
OFFSET_CLIP_SIGMA = 3.0
MIN_SOURCES = 3


def pixel_scale_arcsec(wcs):
    """Mean celestial pixel scale of ``wcs`` in arcsec."""
    return float(np.mean(proj_plane_pixel_scales(wcs.celestial)) * 3600.0)


def box_half_width(box_arcsec, scale_arcsec):
    """Half width in pixels of a (2h+1)-pixel box spanning ~``box_arcsec``; at least 1."""
    return max(1, int(round((box_arcsec / scale_arcsec - 1.0) / 2.0)))


# ---------------------------------------------------------------------------
# images
# ---------------------------------------------------------------------------

def muse_whitelight(cube_path, valid=None, chunk=200):
    """(image, celestial WCS) summed over wavelength from the first 3-D HDU.

    The cube is memory-mapped and summed ``chunk`` planes at a time. NaN pixels are skipped,
    and spaxels with no finite value are NaN, as mpdaf's ``Cube.sum(axis=0)`` masks them
    (astrometry_lib.py:57-84).

    ``valid`` is an optional boolean (ny, nx) spaxel map (``markhor.extract.valid_spaxels``);
    spaxels outside it are NaN. Off the exposure footprint the CUBS cubes have finite DATA
    with STAT = 0, which the finite-value test alone keeps.
    """
    with fits.open(str(cube_path), memmap=True) as hdul:
        hdu = next((h for h in hdul if h.header.get("NAXIS", 0) == 3), None)
        if hdu is None:
            raise ValueError("no 3-D HDU in {}".format(cube_path))
        data = hdu.data
        nz = data.shape[0]
        if valid is not None:
            valid = np.asarray(valid, dtype=bool)
            if valid.shape != tuple(data.shape[1:]):
                raise ValueError("valid spaxel map {} does not match the cube's {}".format(
                    valid.shape, tuple(data.shape[1:])))
        total = np.zeros(data.shape[1:], dtype=float)
        nvalid = np.zeros(data.shape[1:], dtype=np.int64)
        for i0 in range(0, nz, chunk):
            block = np.asarray(data[i0:i0 + chunk], dtype=float)
            good = np.isfinite(block)
            total += np.where(good, block, 0.0).sum(axis=0)
            nvalid += good.sum(axis=0)
            del block, good
        wcs = WCS(hdu.header).celestial
    total[nvalid == 0] = np.nan
    if valid is not None:
        total[~valid] = np.nan
    return total, wcs


def background_stats(data, sigma=BKG_CLIP_SIGMA):
    """Sigma-clipped (median, std) of the whole image (astrometry_lib.py:340-353)."""
    _, median, std = sigma_clipped_stats(data, sigma=sigma)
    return float(median), float(std)


# ---------------------------------------------------------------------------
# detection and source cleaning
# ---------------------------------------------------------------------------

def detect_sources(data, nsigma, npix, fwhm_pix=DETECT_FWHM_PIX, bkg=None):
    """Segmentation detection on the kernel-convolved image (astrometry_lib.py:127-187).

    Returns ``{"x", "y", "flux"}`` arrays (0-based pixels; segment centroids and fluxes
    measured on the unconvolved, median-subtracted image). ``bkg`` is an optional
    precomputed ``background_stats(data)``.
    """
    from astropy.convolution import Gaussian2DKernel, convolve
    from photutils.segmentation import SourceCatalog, detect_sources as _detect

    median, std = background_stats(data) if bkg is None else bkg
    sigma = fwhm_pix / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    size = int(4 * fwhm_pix) + 1
    kernel = Gaussian2DKernel(sigma, x_size=size, y_size=size)
    convolved = convolve(np.nan_to_num(data, nan=median), kernel)
    segm = _detect(convolved, median + nsigma * std, npixels=int(npix))
    if segm is None:
        empty = np.zeros(0)
        return {"x": empty, "y": empty, "flux": empty}
    cat = SourceCatalog(data - median, segm)
    return {"x": np.asarray(cat.xcentroid, dtype=float),
            "y": np.asarray(cat.ycentroid, dtype=float),
            "flux": np.asarray(cat.segment_flux, dtype=float)}


def isolated(x, y, flux, min_sep_pix, keep=None):
    """Brightest-first isolation: drop every fainter source within ``min_sep_pix`` of a kept one.

    Sources already excluded by ``keep`` neither survive nor remove neighbours
    (run_astrometry.py:224-241).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    keep = np.ones(x.size, dtype=bool) if keep is None else np.array(keep, dtype=bool)
    order = np.argsort(-np.asarray(flux, dtype=float), kind="stable")
    for i, idx in enumerate(order):
        if not keep[idx]:
            continue
        rest = order[i + 1:]
        rest = rest[keep[rest]]
        close = np.hypot(x[rest] - x[idx], y[rest] - y[idx]) < min_sep_pix
        keep[rest[close]] = False
    return keep


# ---------------------------------------------------------------------------
# per-source measurements
# ---------------------------------------------------------------------------

def _aperture(data, x0, y0, r_pix):
    """Pixels within ``r_pix`` of (x0, y0) (astrometry_lib.py:316-337)."""
    ny, nx = data.shape
    r_int = int(np.ceil(r_pix)) + 1
    xi, yi = int(x0), int(y0)
    xlo, xhi = max(0, xi - r_int), min(nx, xi + r_int + 1)
    ylo, yhi = max(0, yi - r_int), min(ny, yi + r_int + 1)
    if xlo >= xhi or ylo >= yhi:
        return np.zeros(0)
    yy, xx = np.ogrid[ylo:yhi, xlo:xhi]
    mask = (xx - x0) ** 2 + (yy - y0) ** 2 <= r_pix ** 2
    return data[ylo:yhi, xlo:xhi][mask]


def aperture_snr(data, x, y, r_pix, bkg_median, bkg_std):
    """S/N in a circular aperture against the global background (astrometry_lib.py:356-390)."""
    out = np.full(len(x), np.nan)
    if not bkg_std > 0:
        return out
    for i, (x0, y0) in enumerate(zip(x, y)):
        if not (np.isfinite(x0) and np.isfinite(y0)):
            continue
        pix = _aperture(data, x0, y0, r_pix)
        if pix.size == 0:
            continue
        signal = np.nansum(pix) - bkg_median * pix.size
        out[i] = signal / (bkg_std * np.sqrt(pix.size))
    return out


def saturated(data, x, y, r_pix, image_max, frac):
    """True where the aperture peak exceeds ``frac`` x the image maximum or the core is flat.

    astrometry_lib.py:194-272 flagged a peak at 0.999 of the image maximum; the fraction is
    now ``astrometry.saturation_frac``. No finite pixel counts as saturated, as before.
    """
    out = np.ones(len(x), dtype=bool)
    for i, (x0, y0) in enumerate(zip(x, y)):
        if not (np.isfinite(x0) and np.isfinite(y0)):
            continue
        pix = _aperture(data, x0, y0, r_pix)
        pix = pix[np.isfinite(pix)]
        if pix.size == 0:
            continue
        peak = pix.max()
        pileup = np.sum(pix >= peak * PILEUP_FRAC) > PILEUP_NPIX
        out[i] = bool(pileup or peak > frac * image_max)
    return out


def centroid_com(data, x, y, half, iterations=1):
    """Centre of mass in a (2 half + 1)^2 box around each position (astrometry_lib.py:553-610).

    The box is median-subtracted and clipped at zero, NaNs count as zero. It is centred on
    the nearest pixel: the legacy ``int()`` truncation offsets it by half a pixel on
    average, which biases the centroid of a box only a few pixels wide.

    One pass (the legacy) is pulled toward the starting position by the clipped noise and
    the box edges; ``iterations > 1`` recentres the box on the previous centroid.
    """
    xc, yc = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    for _ in range(max(1, int(iterations))):
        xc, yc = _com_pass(data, xc, yc, half)
    return xc, yc


def _com_pass(data, x, y, half):
    ny, nx = data.shape
    xc = np.full(len(x), np.nan)
    yc = np.full(len(x), np.nan)
    for i, (x0, y0) in enumerate(zip(x, y)):
        if not (np.isfinite(x0) and np.isfinite(y0)):
            continue
        xi, yi = int(round(x0)), int(round(y0))
        xlo, xhi = max(0, xi - half), min(nx, xi + half + 1)
        ylo, yhi = max(0, yi - half), min(ny, yi + half + 1)
        if xlo >= xhi or ylo >= yhi:
            continue
        cut = np.nan_to_num(data[ylo:yhi, xlo:xhi], nan=0.0)
        cut = cut - np.median(cut)
        cut[cut < 0] = 0.0
        total = cut.sum()
        if not total > 0:
            continue
        yy, xx = np.indices(cut.shape)
        xc[i] = (xx * cut).sum() / total + xlo
        yc[i] = (yy * cut).sum() / total + ylo
    return xc, yc


def sky_offsets(ra, dec, ra_ref, dec_ref):
    """(dRA cos dec_ref, dDec) in arcsec of (ra, dec) relative to (ra_ref, dec_ref)
    (astrometry_lib.py:651-692; arcsec, not the x1000-mas slip of run_astrometry.py:731)."""
    dra = ((np.asarray(ra) - np.asarray(ra_ref) + 180.0) % 360.0 - 180.0) * 3600.0
    dra = dra * np.cos(np.deg2rad(np.asarray(dec_ref)))
    ddec = (np.asarray(dec) - np.asarray(dec_ref)) * 3600.0
    return dra, ddec


def clipped_offset(dra, ddec, sigma=OFFSET_CLIP_SIGMA, maxiters=10):
    """Jointly sigma-clipped mean offset.

    A source is rejected when either coordinate lies more than ``sigma`` standard
    deviations from the median. Returns the mean, its standard error, the clipped scatter,
    the number used and the boolean ``used`` mask.
    """
    dra = np.asarray(dra, dtype=float)
    ddec = np.asarray(ddec, dtype=float)
    used = np.isfinite(dra) & np.isfinite(ddec)
    for _ in range(maxiters):
        if used.sum() < 3:
            break
        new = used.copy()
        for v in (dra, ddec):
            med, std = np.median(v[used]), np.std(v[used])
            if std > 0:
                new &= np.abs(v - med) <= sigma * std
        if np.array_equal(new, used):
            break
        used = new
    n = int(used.sum())
    out = {"n": n, "used": used}
    for name, v in (("dra", dra), ("ddec", ddec)):
        if n == 0:
            out.update({name: np.nan, name + "_err": np.nan, name + "_std": np.nan})
            continue
        std = float(np.std(v[used], ddof=1)) if n > 1 else np.nan
        out[name] = float(np.mean(v[used]))
        out[name + "_err"] = std / np.sqrt(n) if n > 1 else np.nan
        out[name + "_std"] = std
    return out


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

def measure_offsets(images, detect, reference, qso=None, detect_nsigma=4.0, detect_npix=6,
                    snr_min=4.0, exclude_qso_arcsec=15.0, min_separation_arcsec=0.75,
                    centroid_box_arcsec=2.0, centroid_iterations=5, aperture_arcsec=APERTURE_ARCSEC,
                    saturation_frac=0.8, log=None):
    """Measure the offset of every image in ``images`` relative to ``reference``.

    ``images`` maps a key to ``(data, wcs)``; ``detect`` and ``reference`` are keys of it.
    A source enters the offset of image k when it is valid (in bounds, S/N > ``snr_min``,
    unsaturated, finite centroid) in k, the reference and the detection image.

    Returns ``(sources, offsets, info)``:
      sources  OrderedDict of per-source columns (for sources.csv)
      offsets  {key: clipped_offset(...) dict}; the reference gets zeros
      info     detection counts and the per-image pixel sizes used
    """
    say = log.info if log is not None else (lambda *a: None)
    det_data, det_wcs = images[detect]
    det_scale = pixel_scale_arcsec(det_wcs)
    bkg = {detect: background_stats(det_data)}

    found = detect_sources(det_data, detect_nsigma, detect_npix, bkg=bkg[detect])
    x, y, flux = found["x"], found["y"], found["flux"]
    n_detected = x.size
    say("detected {} sources on {} ({:.3f}\"/pix)".format(n_detected, detect, det_scale))

    keep = np.isfinite(x) & np.isfinite(y)
    dist_qso = np.full(x.size, np.inf)
    if qso is not None:
        qx, qy = det_wcs.world_to_pixel_values(qso[0], qso[1])
        dist_qso = np.hypot(x - qx, y - qy) * det_scale
        keep &= dist_qso > exclude_qso_arcsec
    n_qso = int(np.sum(np.isfinite(x) & ~(dist_qso > exclude_qso_arcsec)))
    keep = isolated(x, y, flux, min_separation_arcsec / det_scale, keep=keep)
    say("{} within {}\" of the QSO removed; {} isolated at {}\"".format(
        n_qso, exclude_qso_arcsec, int(keep.sum()), min_separation_arcsec))

    x, y, flux, dist_qso = x[keep], y[keep], flux[keep], dist_qso[keep]
    ra, dec = det_wcs.pixel_to_world_values(x, y)
    sources = OrderedDict([
        ("id", np.arange(x.size)), ("ra", ra), ("dec", dec),
        ("x_detect", x), ("y_detect", y), ("flux_detect", flux), ("dist_qso_arcsec", dist_qso),
    ])

    info = {"n_detected": int(n_detected), "n_near_qso": n_qso, "n_candidates": int(x.size),
            "pixels": {}}
    sky = {}
    valid = {}
    for key, (data, wcs) in images.items():
        scale = pixel_scale_arcsec(wcs)
        half = box_half_width(centroid_box_arcsec, scale)
        r_ap = aperture_arcsec / scale
        margin = max(half, int(np.ceil(r_ap))) + 1
        if key == detect:
            px, py = x.copy(), y.copy()
        else:
            px, py = wcs.world_to_pixel_values(ra, dec)
            px, py = np.asarray(px, dtype=float), np.asarray(py, dtype=float)
        ny, nx = data.shape
        inb = ((px >= margin) & (px < nx - margin) & (py >= margin) & (py < ny - margin))
        med, std = bkg[key] if key in bkg else background_stats(data)
        snr = np.full(px.size, np.nan)
        sat = np.ones(px.size, dtype=bool)
        xc = np.full(px.size, np.nan)
        yc = np.full(px.size, np.nan)
        if inb.any():
            snr[inb] = aperture_snr(data, px[inb], py[inb], r_ap, med, std)
            sat[inb] = saturated(data, px[inb], py[inb], r_ap, np.nanmax(data), saturation_frac)
            xc[inb], yc[inb] = centroid_com(data, px[inb], py[inb], half,
                                            iterations=centroid_iterations)
        ok = inb & (snr > snr_min) & ~sat & np.isfinite(xc) & np.isfinite(yc)
        rac, decc = wcs.pixel_to_world_values(xc, yc)
        sky[key] = (np.asarray(rac, dtype=float), np.asarray(decc, dtype=float))
        valid[key] = ok
        info["pixels"][key] = {"scale_arcsec": scale, "box_pix": 2 * half + 1,
                               "aperture_pix": r_ap, "bkg_median": med, "bkg_std": std,
                               "n_in_bounds": int(inb.sum()), "n_saturated": int((inb & sat).sum()),
                               "n_valid": int(ok.sum())}
        for col, v in (("x", px), ("y", py), ("snr", snr), ("sat", inb & sat), ("inbounds", inb),
                       ("valid", ok), ("xc", xc), ("yc", yc), ("ra", sky[key][0]),
                       ("dec", sky[key][1])):
            sources["{}_{}".format(col, key)] = v
        say("{:<12} {:.3f}\"/pix box {:d} px, aperture r={:.2f} px: {} in bounds, "
            "{} saturated, {} valid".format(key, scale, 2 * half + 1, r_ap, int(inb.sum()),
                                            int((inb & sat).sum()), int(ok.sum())))

    offsets = OrderedDict()
    base = valid[reference] & valid[detect]
    for key in images:
        if key == reference:
            offsets[key] = {"dra": 0.0, "ddec": 0.0, "dra_err": 0.0, "ddec_err": 0.0,
                            "dra_std": 0.0, "ddec_std": 0.0, "n": int(base.sum()), "used": base}
            dra = np.where(base, 0.0, np.nan)
            ddec = dra.copy()
        else:
            use = base & valid[key]
            dra, ddec = sky_offsets(sky[key][0], sky[key][1], sky[reference][0], sky[reference][1])
            dra = np.where(use, dra, np.nan)
            ddec = np.where(use, ddec, np.nan)
            offsets[key] = clipped_offset(dra, ddec)
        sources["dra_" + key] = dra
        sources["ddec_" + key] = ddec
        sources["used_" + key] = offsets[key]["used"]
    return sources, offsets, info
