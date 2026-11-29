"""Segmentation-map photometry and its corrections.

* ``segment_photometry``: port of the pre-markhor photometry/run_multiband_photometry_v4.py.
  The target's SExtractor segment is reprojected (nearest pixel) onto a cutout of each
  band; the background is the sigma-clipped median of the segmentation-background
  (seg == 0) pixels of the cutout and the flux error is its scatter times sqrt(npix).
* ``count_rate_to_fnu``: the signed flux density [uJy] of a count rate, on exactly the
  calibration ``ab_mag`` uses, so that a band with flux <= 0 (no magnitude) still has a
  flux +- error.
* ``galactic_extinction``: A_lambda per band from the config or a survey catalogue.
* ``emission_line_correction``: port of photometry/emission_line_correct_photometry.py.
"""

import math

import numpy as np

try:  # numpy >= 2 renamed trapz
    _trapz = np.trapezoid
except AttributeError:  # pragma: no cover
    _trapz = np.trapz
from astropy.stats import sigma_clipped_stats

from markhor.astrometry import pixel_scale_arcsec
from markhor.imaging import reproject_segmap

# run_multiband_photometry_v4.py:47 and :56. The seed is not a config key yet.
MAX_BKG_SAMPLE = 200000
BKG_SEED = 42
# Cutout half width = half the window + 10 pixels (:270); fall back to the whole image when
# the cutout has no more than 100 background pixels (:295).
CUTOUT_PAD_PIX = 10
MIN_BKG_PIX = 100
HEADER_ZP_KEYS = ("MAGZP", "MAGZPT", "MAGZERO", "ZP", "ZEROPOINT")   # :138

# m_AB = -2.5 log10(f_nu / 1 uJy) + 23.9, i.e. 1 uJy = 1e-29 erg/s/cm2/Hz.
UJY_AB_ZP = 23.9
# ab_mag's photflam form, -2.5 log10(cr PHOTFLAM) - 5 log10(PHOTPLAM) - 2.408, is
# m_AB = -2.5 log10(f_nu) - 48.60 with f_nu = cr PHOTFLAM PHOTPLAM^2 / c, its constant
# 2.5 log10(c) - 48.60 = -2.40795 (c = 2.99792458e18 A/s) rounded to -2.408. The fluxes
# use the c of the rounded constant, 2.99778e18 A/s, so that they give back mag_ab
# exactly; the exact c would make them 5.2e-5 mag fainter than the magnitudes.
PHOTFLAM_AB_CONST = -2.408
C_PHOTFLAM_ANG_PER_S = 10.0 ** ((PHOTFLAM_AB_CONST + 48.60) / 2.5)


def bkg_stats(pixels, sigma, max_sample=MAX_BKG_SAMPLE, seed=BKG_SEED):
    """Sigma-clipped (median, std) of the finite pixels, subsampled to ``max_sample``."""
    pixels = np.asarray(pixels, dtype=float).ravel()
    pixels = pixels[np.isfinite(pixels)]
    if pixels.size == 0:
        return np.nan, np.nan
    if pixels.size > max_sample:
        pixels = np.random.RandomState(seed).choice(pixels, max_sample, replace=False)
    _, med, std = sigma_clipped_stats(pixels, sigma=sigma)
    return float(med), float(std)


def count_rate_factor(header, flux_method):
    """Summed image units -> count rate (run_multiband_photometry_v4.py:89-111)."""
    exptime = header.get("EXPTIME", header.get("TEXPTIME", 1.0)) or 1.0
    gain = header.get("GAIN", header.get("EGAIN", 1.0))
    if gain is None or gain <= 0:
        gain = 1.0
    if flux_method == "dn_over_exptime":
        return 1.0 / exptime
    if flux_method == "dn_gain_over_exptime":
        return gain / exptime
    if flux_method == "as_is":
        return 1.0
    raise ValueError("unknown flux_method '{}'".format(flux_method))


def ab_mag(count_rate, header, mag_method, zp=None):
    """(AB mag, provenance note) of a count rate (run_multiband_photometry_v4.py:114-146).

    photflam: -2.5 log10(cr PHOTFLAM) - 5 log10(PHOTPLAM) - 2.408; zeropoint: the config
    ``zp``; header_zp: the first of HEADER_ZP_KEYS in the header.
    """
    if not count_rate > 0:
        return np.nan, "non-positive flux"
    if mag_method == "photflam":
        photflam, photplam = header.get("PHOTFLAM"), header.get("PHOTPLAM")
        if photflam is None or photplam is None:
            return np.nan, "PHOTFLAM/PHOTPLAM missing"
        mag = -2.5 * math.log10(count_rate * photflam) - 5.0 * math.log10(photplam) - 2.408
        return mag, "PHOTFLAM={:.4e}".format(photflam)
    if mag_method == "zeropoint":
        if zp is None:
            return np.nan, "no zp"
        return -2.5 * math.log10(count_rate) + float(zp), "ZP={:.4f}".format(float(zp))
    if mag_method == "header_zp":
        for kw in HEADER_ZP_KEYS:
            if kw in header:
                zp = float(header[kw])
                return -2.5 * math.log10(count_rate) + zp, "{}={:.4f}".format(kw, zp)
        return np.nan, "no zero-point keyword in the header"
    raise ValueError("unknown mag_method '{}'".format(mag_method))


def fnu_per_count_rate(header, mag_method, zp=None):
    """uJy per unit count rate on ``ab_mag``'s calibration; nan if the calibration is missing.

    zeropoint / header_zp: 10^(-0.4 (zp - 23.9)), header_zp taking the first of
    HEADER_ZP_KEYS as ab_mag does; photflam: PHOTFLAM PHOTPLAM^2 / c in uJy
    (see C_PHOTFLAM_ANG_PER_S).
    """
    if mag_method == "photflam":
        photflam, photplam = header.get("PHOTFLAM"), header.get("PHOTPLAM")
        if photflam is None or photplam is None:
            return np.nan
        return float(photflam) * float(photplam) ** 2 / C_PHOTFLAM_ANG_PER_S * 1e29
    if mag_method == "zeropoint":
        if zp is None:
            return np.nan
        return 10.0 ** (-0.4 * (float(zp) - UJY_AB_ZP))
    if mag_method == "header_zp":
        for kw in HEADER_ZP_KEYS:
            if kw in header:
                return 10.0 ** (-0.4 * (float(header[kw]) - UJY_AB_ZP))
        return np.nan
    raise ValueError("unknown mag_method '{}'".format(mag_method))


def count_rate_to_fnu(cr, header, mag_method, zp=None):
    """Signed f_nu [uJy] of a count rate (scalar or array); errors convert the same way.

    Linear, so the sign is kept and a non-detection keeps its flux +- error. For cr > 0,
    -2.5 log10(f_nu) + 23.9 equals ``ab_mag(cr, header, mag_method, zp)`` to rounding.
    """
    factor = fnu_per_count_rate(header, mag_method, zp)
    if np.ndim(cr) == 0:
        return float(cr) * factor
    return np.asarray(cr, dtype=float) * factor


def cutout_bounds(wcs, shape, ra, dec, size_arcsec):
    """(x0, x1, y0, y1) of a ~``size_arcsec`` window around (ra, dec), clipped to the image
    (run_multiband_photometry_v4.py:263-280)."""
    half = int(size_arcsec / 2.0 / pixel_scale_arcsec(wcs)) + CUTOUT_PAD_PIX
    gx, gy = wcs.world_to_pixel_values(ra, dec)
    gx, gy = int(float(gx)), int(float(gy))
    ny, nx = shape
    x0, x1 = max(0, gx - half), min(nx, gx + half)
    y0, y1 = max(0, gy - half), min(ny, gy + half)
    if x0 >= x1 or y0 >= y1:
        raise ValueError("({}, {}) is outside the image".format(ra, dec))
    return x0, x1, y0, y1


def place_model(model, origin, bounds):
    """``model`` (whose lower-left pixel is ``origin`` = (x, y) in the full image) on the
    cutout ``bounds`` = (x0, x1, y0, y1); zero outside it."""
    x0, x1, y0, y1 = bounds
    out = np.zeros((y1 - y0, x1 - x0))
    ox, oy = int(origin[0]), int(origin[1])
    ny, nx = model.shape
    ax0, ax1 = max(x0, ox), min(x1, ox + nx)
    ay0, ay1 = max(y0, oy), min(y1, oy + ny)
    if ax1 > ax0 and ay1 > ay0:
        out[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0] = np.nan_to_num(model[ay0 - oy:ay1 - oy, ax0 - ox:ax1 - ox])
    return out


def _background(cut, bkg_mask, data, clip_sigma, bkg_seed, notes):
    bkg_pix = cut[bkg_mask]
    if bkg_pix.size > MIN_BKG_PIX:
        return bkg_stats(bkg_pix, clip_sigma, seed=bkg_seed)
    notes.append("background from the whole image")
    return bkg_stats(data, clip_sigma, seed=bkg_seed)


def segment_photometry(data, header, wcs, seg_data, seg_wcs, seg_id, ra, dec, size_arcsec,
                       flux_method, mag_method, zp=None, clip_sigma=2.5, bkg_seed=BKG_SEED,
                       qso=None, local_bkg_arcsec=None):
    """Background-subtracted segment photometry of one band.

    ``wcs`` places this band on the segmentation map's sky frame (pass the
    astrometry-corrected WCS). Returns a dict with the count rate and its error, the AB
    magnitude, the background, and the cutout (``cut``, ``mask``, ``bkg_mask``) for plots.

    ``flux_err`` and the magnitude are nan when the flux is <= 0; ``fnu_ujy`` and
    ``fnu_ujy_err`` (count_rate_to_fnu) are the signed flux and an error that is defined
    for any sign of the flux.

    ``qso`` = {"models": [model, variant, ...], "origin": (x, y)} (markhor.groundpsf /
    markhor.hstpsf) subtracts the quasar's PSF model first; the spread of the fluxes with the
    PSF variants (rms about the model's) is added to the error, and ``qso_flux`` is how much the
    subtraction lowered the flux. ``local_bkg_arcsec`` = (r_in, r_out) takes the background from
    the segmentation-background pixels in that annulus around (ra, dec) instead of the whole
    cutout (a residual halo is not flat over the cutout); the error of its median is added.
    """
    x0, x1, y0, y1 = cutout_bounds(wcs, data.shape, ra, dec, size_arcsec)
    raw = data[y0:y1, x0:x1]
    cut_wcs = wcs[y0:y1, x0:x1]
    seg_cut = reproject_segmap(seg_data, seg_wcs, cut_wcs, raw.shape)
    notes = []
    bkg_mask = seg_cut == 0
    n_bkg_local = None
    if local_bkg_arcsec is not None:
        tx, ty = wcs.world_to_pixel_values(ra, dec)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        rr = np.hypot(xx - float(tx), yy - float(ty)) * pixel_scale_arcsec(wcs)
        local = bkg_mask & (rr >= local_bkg_arcsec[0]) & (rr <= local_bkg_arcsec[1]) & np.isfinite(raw)
        if local.sum() > MIN_BKG_PIX:
            bkg_mask = local
            n_bkg_local = int(local.sum())
            notes.append("local background {:g}-{:g}\"".format(*local_bkg_arcsec))
        else:
            notes.append("local background annulus too small: whole cutout")
    mask = seg_cut == seg_id
    npix = int(mask.sum())
    conv = count_rate_factor(header, flux_method)

    def measure(cut):
        m, sd = _background(cut, bkg_mask, data, clip_sigma, bkg_seed, [])
        return float(np.nansum(cut[mask] - m) * conv), m, sd
    qso_flux, qso_sys = np.nan, 0.0
    if qso is not None:
        placed = [place_model(m, qso["origin"], (x0, x1, y0, y1)) for m in qso["models"]]
        raw = np.asarray(raw, dtype=float)
        cut = raw - placed[0]
        cr_raw, _, _ = measure(raw)
        variants = [measure(raw - p)[0] for p in placed[1:]]
        notes.append("quasar PSF subtracted")
    else:
        cut = raw
    med, std = _background(cut, bkg_mask, data, clip_sigma, bkg_seed, notes)
    cr = float(np.nansum(cut[mask] - med) * conv)
    if qso is not None:
        qso_flux = cr_raw - cr
        if variants:
            qso_sys = float(np.sqrt(np.mean((np.asarray(variants) - cr) ** 2)))
    mag, info = ab_mag(cr, header, mag_method, zp)
    # the background's median, when it comes from a local annulus, is uncertain too
    bkg_err = 1.2533 * std / math.sqrt(n_bkg_local) * npix if n_bkg_local else 0.0
    stat = std * conv * math.sqrt(npix) if (std > 0 and npix > 0) else np.nan
    err_any = math.sqrt(stat ** 2 + (bkg_err * conv) ** 2 + qso_sys ** 2) if np.isfinite(stat) else np.nan
    if cr > 0 and std > 0 and npix > 0:
        cr_err = err_any
        mag_err = 2.5 / np.log(10.0) * cr_err / cr
    else:
        cr_err, mag_err = np.nan, np.nan
    # the same error for any sign of the flux (identical to cr_err when cr > 0)
    cr_err_any = err_any
    fnu_factor = fnu_per_count_rate(header, mag_method, zp)
    return {"flux": cr, "flux_err": cr_err, "mag_ab": mag, "mag_ab_err": mag_err,
            "npix": npix, "bkg_per_pix": med, "bkg_std": std, "conv": conv,
            "note": "; ".join([info] + notes), "cut": cut, "cut_wcs": cut_wcs,
            "mask": mask, "bkg_mask": bkg_mask, "bounds": (x0, x1, y0, y1),
            "fnu_ujy": cr * fnu_factor, "fnu_ujy_err": cr_err_any * fnu_factor,
            "qso_flux": qso_flux, "qso_sys": qso_sys, "qso_fnu_ujy": qso_flux * fnu_factor,
            "qso_sys_ujy": qso_sys * fnu_factor, "qso_var": qso_sys, "fnu_per_cr": fnu_factor}


def empty_copies(res, rng, n=60, max_overlap=0.05, return_offsets=False):
    """Count rates of up to ``n`` copies of the target's segment on empty sky in the cutout of
    a segment_photometry result, measured as the target (its background per pixel), at random
    non-overlapping positions that touch no segment by more than ``max_overlap`` (the occupied
    part is replaced by the mean of the rest). With ``return_offsets`` also their (dy, dx)."""
    cut, mask = np.asarray(res["cut"], dtype=float), res["mask"]
    occupied = ~res["bkg_mask"] | ~np.isfinite(cut)          # every segment, the target included
    ys, xs = np.nonzero(mask)
    ny, nx = cut.shape
    hy, hx = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    # candidate offsets on a grid half a segment apart, in random order
    oy = np.arange(-ys.min(), ny - ys.max(), max(1, hy // 2))
    ox = np.arange(-xs.min(), nx - xs.max(), max(1, hx // 2))
    cand = np.array([(dy, dx) for dy in oy for dx in ox])
    rng.shuffle(cand)
    out, shifts = [], []
    taken = np.zeros(cut.shape, bool)
    for dy, dx in cand:
        py, px = ys + dy, xs + dx
        if (mask[py, px]).any() or taken[py, px].any():
            continue
        if occupied[py, px].mean() > max_overlap:
            continue
        good = ~occupied[py, px]
        out.append(float(np.sum(cut[py[good], px[good]] - res["bkg_per_pix"]) * res["conv"] * ys.size / good.sum()))
        shifts.append((int(dy), int(dx)))
        taken[py, px] = True
        if len(out) >= n:
            break
    return (np.asarray(out), shifts) if return_offsets else np.asarray(out)


def empty_aperture_correction(res, header, mag_method, zp, rng, null=None, n=60, min_copies=12,
                              max_overlap=0.05, subtract_median=True):
    """The segment flux and its error from copies of the segment on empty sky (``res`` updated in
    place; returns the record). The flux error is the copies' robust scatter -- the per-pixel
    sky scatter times sqrt(npix) misses correlated noise, by 2.7x in the HST drizzles -- and
    their median, the bias the background estimate leaves (the median sky of a deep image sits
    below its mean), is subtracted, its uncertainty (1.2533 scatter / sqrt(n)) added. Near a
    quasar the rotated copies of halo_null_test (``null``) are used: their scatter is already in
    the error (add_null_error), only the median is taken off. Fewer than ``min_copies`` (6 for
    rotated copies): nothing is changed."""
    if null is not None:
        f, method = np.asarray(null["fluxes"]), "rotated about the quasar"
    else:
        f, method = empty_copies(res, rng, n=n, max_overlap=max_overlap), "random in the cutout"
    rec = {"method": method, "n": int(f.size), "median": np.nan, "scatter": np.nan, "applied": False}
    # rotated copies are few by construction (non-overlapping at the target's radius): the null
    # test's own minimum holds, the median's uncertainty enters the error
    if f.size < (min(min_copies, 6) if null is not None else min_copies):
        return rec
    med = float(np.median(f))
    sc = float(1.4826 * np.median(np.abs(f - med)))
    rec.update(median=med, scatter=sc, applied=True)
    fnu_factor = res["fnu_per_cr"]
    err_med = 1.2533 * sc / math.sqrt(f.size) if subtract_median else 0.0
    if null is None:
        err = math.hypot(sc, err_med)
    else:
        err = math.hypot(res["fnu_ujy_err"] / fnu_factor, err_med)
    cr = res["flux"] - (med if subtract_median else 0.0)
    mag, info = ab_mag(cr, header, mag_method, zp)
    res.update(flux=cr, fnu_ujy=cr * fnu_factor, fnu_ujy_err=err * fnu_factor, mag_ab=mag,
               flux_err=err if cr > 0 else np.nan,
               mag_ab_err=2.5 / np.log(10.0) * err / cr if cr > 0 else np.nan)
    res["note"] = res["note"] + "; empty-sky errors ({} copies{})".format(
        f.size, ", median subtracted" if subtract_median else "")
    return rec


def halo_null_test(data, wcs, seg_data, seg_wcs, res, qso, local_bkg_arcsec, clip_sigma=2.5,
                   step_deg=15.0, max_overlap=0.05, min_apertures=6):
    """Copies of the target's segment at the same distance from the quasar, rotated about it in
    ``step_deg`` steps (wider where the segment would overlap its neighbour: the angle it
    subtends, rounded up to divide 90 deg), measured on the quasar-subtracted image exactly as the target (local
    background around each copy): their scatter is the subtraction's uncertainty at the
    target's radius (residual halo and spike structure plus noise), their median its bias.
    The copies rotated by 90, 180 and 270 deg sit where the target sits relative to a 4-fold
    PSF (telescope spiders): on a spike if it is on one. Their mean and rms
    (``sym_mean``, ``sym_rms``) catch a spike residual the other copies miss.
    Copies off the image or more than ``max_overlap`` on other sources (the quasar's own
    segment aside) are skipped. Count rates; None when fewer than ``min_apertures`` remain.
    ``offsets``: (angle, dx, dy) of each copy kept, in the image's pixels."""
    x0, _, y0, _ = res["bounds"]
    ys, xs = np.nonzero(res["mask"])
    if ys.size == 0:
        return None
    ys, xs = ys + y0, xs + x0
    cx, cy = qso["centre"]
    tx, ty = xs.mean(), ys.mean()
    dx, dy = tx - cx, ty - cy
    sep = math.hypot(dx, dy)
    scale = pixel_scale_arcsec(wcs)
    pad = int(math.ceil(local_bkg_arcsec[1] / scale)) + 2
    reach = int(math.ceil(sep + max(np.abs(xs - tx).max(), np.abs(ys - ty).max()))) + pad
    ny, nx = data.shape
    bx0, bx1 = max(0, int(cx) - reach), min(nx, int(cx) + reach + 1)
    by0, by1 = max(0, int(cy) - reach), min(ny, int(cy) + reach + 1)
    bounds = (bx0, bx1, by0, by1)
    sub = np.asarray(data[by0:by1, bx0:bx1], dtype=float) - place_model(qso["models"][0], qso["origin"], bounds)
    seg = reproject_segmap(seg_data, seg_wcs, wcs[by0:by1, bx0:bx1], sub.shape)
    qid = seg[int(round(cy)) - by0, int(round(cx)) - bx0] if (by0 <= cy < by1 and bx0 <= cx < bx1) else 0
    free = (seg == 0) & np.isfinite(sub)
    yy, xx = np.mgrid[by0:by1, bx0:bx1]
    # copies must not overlap (overlapping copies share pixels and understate the scatter): the
    # step is at least the angle the segment subtends, rounded up to divide 90 deg
    r_seg = float(np.max(np.hypot(xs - tx, ys - ty))) + 1.0
    min_step = math.degrees(2.0 * math.asin(min(1.0, r_seg / sep))) if sep > 0 else 180.0
    step_deg = 90.0 / max(1, int(90.0 // max(step_deg, min_step)))
    fluxes, sym, offsets = [], [], []
    for ang in np.arange(step_deg, 360.0 - 0.5 * step_deg, step_deg):
        c, s_ = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        sx, sy = c * dx - s_ * dy - dx, s_ * dx + c * dy - dy
        px = np.round(xs + sx).astype(int) - bx0
        py = np.round(ys + sy).astype(int) - by0
        if px.min() < 0 or py.min() < 0 or px.max() >= sub.shape[1] or py.max() >= sub.shape[0]:
            continue
        on = seg[py, px]
        if np.mean((on != 0) & (on != qid)) > max_overlap:
            continue
        rr = np.hypot(xx - (tx + sx), yy - (ty + sy)) * scale
        ring = free & (rr >= local_bkg_arcsec[0]) & (rr <= local_bkg_arcsec[1])
        if ring.sum() <= MIN_BKG_PIX:
            continue
        med, _ = bkg_stats(sub[ring], clip_sigma)
        fluxes.append(float(np.nansum(sub[py, px] - med)))
        offsets.append((float(ang), int(round(sx)), int(round(sy))))
        if abs((ang + 45.0) % 90.0 - 45.0) < 1.0:
            sym.append(fluxes[-1])
    if len(fluxes) < min_apertures:
        return None
    f = np.asarray(fluxes) * res["conv"]
    fs = np.asarray(sym) * res["conv"]
    return {"n": int(f.size), "median": float(np.median(f)),
            "std": float(1.4826 * np.median(np.abs(f - np.median(f)))), "fluxes": f,
            "n_sym": int(fs.size), "sym_mean": float(fs.mean()) if fs.size else np.nan,
            "sym_rms": float(np.sqrt(np.mean(fs ** 2))) if fs.size else np.nan,
            "offsets": offsets}


# An EW-based line correction is replaced by the flux-based one when it is EW_CAP_FACTOR times
# larger and larger by EW_CAP_MARGIN in line/continuum ratio: the EW then rests on a continuum
# the line fit could not measure (for example [OII] at the blue edge of the spectrum, EW 3500 A).
EW_CAP_FACTOR = 5.0
EW_CAP_MARGIN = 0.3
C_AA = 2.99792458e18


def line_flux_ratio(filt, wave_obs, flux, fnu_ujy):
    """Line/continuum ratio of a band from the line fluxes and the band's measured flux.

    The lines add sum(F T lam) / int(T lam dlam) to the photon-weighted band f_lambda, which the
    measured AB flux puts at f_nu c int(T/lam dlam) / int(T lam dlam): their share of the band is
    frac = sum(F T lam) / (f_nu c int T/lam dlam), and the ratio to the continuum frac / (1 - frac).
    Needs no continuum, but rests on the MUSE-to-photometry flux scale; NaN when the band flux is
    not positive or the lines would carry all of it.
    """
    wave_obs = np.asarray(wave_obs, dtype=float)
    flux = np.asarray(flux, dtype=float)
    fnu = float(fnu_ujy) * 1e-29
    if not (np.isfinite(fnu) and fnu > 0):
        return float("nan")
    t = filt.at(wave_obs)
    denom = fnu * C_AA * float(_trapz(filt.trans / filt.wave, filt.wave))
    frac = float(np.nansum(flux * t * wave_obs) / denom)
    if not 0.0 <= frac < 1.0:
        return float("nan")
    return frac / (1.0 - frac)


def galactic_extinction(band, source, catalog_a=None):
    """(A_lambda, provenance) of a band.

    ``source`` 'catalog': the band's ``a_lambda`` if given, else the catalogue's A_<reddening_key>
    (``catalog_a`` maps the key to the value); 'table': ``a_lambda`` is required.
    """
    if band.a_lambda is not None:
        return float(band.a_lambda), ("table" if source == "table" else "config")
    if source == "table":
        raise ValueError("band '{}': reddening.source 'table' needs a_lambda".format(band.key))
    key = band.reddening_key
    if key is None:
        raise ValueError("band '{}': give a_lambda (or reddening_key, with a survey catalogue)".format(
            band.key))
    if catalog_a is None or key not in catalog_a:
        raise ValueError("band '{}': the catalogue has no A_{} (have {}); give the band's a_lambda".format(
            band.key, key, sorted(catalog_a or {})))
    return float(catalog_a[key]), "catalog A_{}".format(key)


def emission_line_correction(filt, wave_obs, ew_obs, ew_err=None, norm="photon"):
    """(correction [mag], its error, EW summed over lines in the band) for one filter.

    corr = 2.5 log10(1 + ratio) is added to the magnitude to remove the line flux, with
    ratio the lines' share of the band-averaged photon-counting flux relative to the
    continuum:

    photon  ratio = sum(EW lam T(lam)) / int T lam dlam -- exact for a continuum flat in
            f_lambda across the band, for any throughput normalisation.
    legacy  ratio = sum(EW T(lam)) / (int T / max T), emission_line_correct_photometry.py:
            51-83. Right only for a peak-normalised curve; too small by a factor max T
            otherwise (0.44 for the ACS F814W total throughput).

    ``ew_obs`` are observed-frame EWs; ``ew_err`` (symmetrised) propagates linearly.
    """
    wave_obs = np.asarray(wave_obs, dtype=float)
    ew_obs = np.asarray(ew_obs, dtype=float)
    t = filt.at(wave_obs)
    in_band = t > 0
    if not in_band.any():
        return 0.0, 0.0, 0.0
    if norm == "photon":
        weight = t * wave_obs / float(_trapz(filt.trans * filt.wave, filt.wave))
    elif norm == "legacy":
        weight = t / filt.width
    else:
        raise ValueError("emline_norm must be 'photon' or 'legacy' (got {!r})".format(norm))
    ratio = float(np.sum(ew_obs[in_band] * weight[in_band]))
    ew_in_band = float(np.sum(ew_obs[in_band]))
    if ratio <= -1:
        return 0.0, 0.0, ew_in_band
    corr = 2.5 * np.log10(1.0 + ratio)
    corr_err = 0.0
    if ew_err is not None:
        ew_err = np.asarray(ew_err, dtype=float)
        deriv = 2.5 / (np.log(10.0) * (1.0 + ratio))
        corr_err = deriv * float(np.sqrt(np.sum((ew_err[in_band] * weight[in_band]) ** 2)))
    return float(corr), float(corr_err), ew_in_band
