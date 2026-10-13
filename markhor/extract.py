"""MUSE spectrum extraction with local background subtraction and empirical errors.

One implementation for both apertures: the SExtractor segment reprojected onto the MUSE
grid (``segmap``) or a circle (``circle``). Ported from the pre-markhor
spectrometry/contamination.py:96-182 (segment sum, clean-annulus background, error budget),
main.py:107-127 (cube units -> cgs) and spectrometry/utils.py extract_muse_spectrum
(circular aperture).

The cube is read in wavelength chunks, and only the rows the masks touch, so a
several-GB cube costs a few hundred MB of memory.

Background region (``spectrum.background``):
    masked  MUSE HUDF style (Inami et al. 2017): the valid spaxels within a radius of the
            target outside every segment (the galaxy's included) grown by a gap of about the
            MUSE PSF, and outside continuum sources the segmentation map lacks
            (``background_mask``). Its mean per wavelength is the background.
    ring    the legacy annulus: seg == 0 spaxels between annulus_kpc radii. Its inner
            radius (1 kpc) is below one spaxel, so it starts at the segment edge.

Errors (``spectrum.errors``; FLUX = sum_gal DATA - n_gal mean_bg):
    empirical   f(lambda) sqrt(sum_gal STAT), f calibrated on copies of the galaxy aperture
                placed on empty sky and background-subtracted the same way (the method of
                MAGG, Lofthouse et al. 2020, and MUDF, Fossati et al. 2019;
                ``empty_aperture_noise``). It carries what STAT misses: correlated noise
                from the resampling, residual systematics, the background estimate's own
                noise and non-Gaussian tails.
    propagated  sqrt(sum_gal STAT + n_gal^2 sigma_bg^2 / n_bg), the variance of the
                difference of the galaxy sum and the scaled background mean.
    legacy      sqrt(sum_gal STAT + n_gal sigma_bg^2), the pre-2026-10-02 formula, off by
                n_bg / n_gal in its background term.

Spaxel validity (``valid_spaxels``, config ``muse.valid_spaxels``): off the exposure
footprint the CUBS cubes carry finite, non-zero DATA (a near-constant residual) with
STAT = 0, so a finite-DATA test alone keeps them. The AO notch is DATA = NaN, STAT = 0 on
every spaxel. ``valid_spaxels`` samples 16 planes, which cannot see a footprint edge that
moves with wavelength: at a cube's edge a spaxel valid on most of them can lack data on
hundreds of planes (the MUSEQuBES edge targets), where the galaxy sum turns NaN.
``aperture_coverage`` reads every plane of an aperture; the spectrum stage leaves such
partly covered spaxels out under ``stat_edge``.
"""

import math
import re
import warnings
from collections import OrderedDict

import astropy.units as u
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales

from markhor import lines

FLAM = u.erg / u.s / u.cm ** 2 / u.AA
FLAM_STR = "erg/s/cm2/Angstrom"

VALID_SPAXEL_MODES = ("stat", "stat_edge", "none")
BACKGROUND_MODES = ("masked", "ring")
ERROR_MODES = ("empirical", "propagated", "legacy")
STAT_MODES = ("stat", "stat_edge")   # modes that mask spaxels without valid data

# Strong lines behind the spectrum stage's bkg_fraction_at_lines guard, used when the
# spectrum covers them.
GUARD_LINES = ("OII_3727", "Hbeta", "OIII_5008", "Halpha")


# ---------------------------------------------------------------------------
# cube description
# ---------------------------------------------------------------------------

def unit_scale(unit_str, target=FLAM):
    """Factor converting a FITS BUNIT string to ``target``.

    The numeric prefix (MUSE: ``10**-20``) is kept apart from the physical conversion so
    that a MUSE unit converts by exactly 1e-20, as the pre-markhor main.py parse did.
    """
    text = str(unit_str).strip()
    squared = re.match(r"^\((.*)\)\s*\*\*\s*2$", text)     # MUSEQuBES STAT: '(10**(-20)*erg/...)**2'
    if squared:
        root = target ** 0.5 if u.Unit(target).is_equivalent(FLAM ** 2) else target
        return unit_scale(squared.group(1), root) ** 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", u.UnitsWarning)
        unit = u.Unit(text, parse_strict="raise")
    core = u.CompositeUnit(1.0, unit.bases, unit.powers)
    return float(unit.scale) * float(core.to(target))


def wave_axis(header):
    """Wavelengths [A] of the cube's third axis (linear WCS)."""
    n = int(header["NAXIS3"])
    step = header.get("CD3_3")
    if step is None:
        step = header.get("CDELT3", 1.0) * header.get("PC3_3", 1.0)
    wave = header["CRVAL3"] + step * (np.arange(n) + 1.0 - header.get("CRPIX3", 1.0))
    cunit = str(header.get("CUNIT3", "Angstrom")).strip()
    if cunit not in ("Angstrom", "angstrom", "AA"):
        wave = wave * u.Unit(cunit).to(u.AA)
    return wave


def cube_extensions(hdul, path="", require_stat=True):
    """(data_ext, stat_ext) HDU indices: DATA (else the first 3-D HDU) and STAT (else the
    next 3-D HDU). ``stat_ext`` is None for a cube without one unless ``require_stat``."""
    cubes = [i for i, h in enumerate(hdul) if h.header.get("NAXIS", 0) == 3]
    if not cubes:
        raise ValueError("{} has no 3-D HDU".format(path))
    names = [hdul[i].name for i in cubes]
    data_ext = cubes[names.index("DATA")] if "DATA" in names else cubes[0]
    if "STAT" in names:
        return data_ext, cubes[names.index("STAT")]
    rest = [i for i in cubes if i != data_ext]
    if not rest and require_stat:
        raise ValueError("{} has no variance (STAT) extension".format(path))
    return data_ext, (rest[0] if rest else None)


class CubeInfo(object):
    """Header-level description of a MUSE cube; no pixel data is read.

    ``require_stat=False`` accepts a cube without a variance extension (``stat_ext`` is
    then None); the extraction needs one, ``valid_spaxels`` does not.
    """

    def __init__(self, path, require_stat=True):
        self.path = str(path)
        stat_bunit = None
        with fits.open(self.path, memmap=True) as hdul:
            self.data_ext, self.stat_ext = cube_extensions(hdul, self.path, require_stat)
            self.header = hdul[self.data_ext].header.copy()
            bunit = self.header.get("BUNIT") or hdul[0].header.get("BUNIT")
            if self.stat_ext is not None:
                stat_bunit = hdul[self.stat_ext].header.get("BUNIT")
        if not bunit:
            raise ValueError("{}: no BUNIT for the data".format(self.path))
        self.bunit = str(bunit)
        self.flux_scale = unit_scale(self.bunit)
        self.var_scale = self.flux_scale ** 2
        if stat_bunit:
            var_scale = unit_scale(stat_bunit, FLAM ** 2)
            if not np.isclose(var_scale, self.var_scale, rtol=1e-6):
                raise ValueError("STAT unit {!r} is not the square of the DATA unit {!r}".format(
                    stat_bunit, self.bunit))
        h = self.header
        self.shape = (int(h["NAXIS3"]), int(h["NAXIS2"]), int(h["NAXIS1"]))
        self.wcs = WCS(h).celestial
        self.wave = wave_axis(h)
        ctype = str(h.get("CTYPE3", "")).upper()
        # what CTYPE3 claims; not trusted (the CUBS cubes say AWAV but are vacuum). The
        # medium used is muse.wave_medium, measured from the sky lines (markhor.skymedium).
        self.header_medium = {"AWAV": "air", "WAVE": "vacuum"}.get(ctype[:4])
        # Optional model subtracted from DATA on read (read_block): markhor.qsosub.QsoModel
        self.model = None

    @property
    def spatial_shape(self):
        return self.shape[1:]


def read_block(dsec, info, k0, k1, y0=0, y1=None, x0=0, x1=None):
    """DATA[k0:k1, y0:y1, x0:x1] as float64, raw cube units, minus ``info.model`` (the quasar
    model of spectrum.qso_subtraction) where it is set."""
    nw, ny, nx = info.shape
    y1 = ny if y1 is None else y1
    x1 = nx if x1 is None else x1
    data = np.asarray(dsec[k0:k1, y0:y1, x0:x1], dtype=np.float64)
    if getattr(info, "model", None) is not None:
        data = data - info.model.block(k0, k1, y0, y1, x0, x1)
    return data


def pixel_scale_arcsec(wcs):
    """Mean pixel scale (legacy: proj_plane_pixel_scales(wcs).mean())."""
    return float(proj_plane_pixel_scales(wcs).mean() * 3600.0)


def sky_to_pixel(wcs, ra, dec):
    x, y = wcs.all_world2pix([ra], [dec], 0)
    return float(x[0]), float(y[0])


# ---------------------------------------------------------------------------
# spaxel masks
# ---------------------------------------------------------------------------

def valid_spaxels_mode(cfg):
    """``muse.valid_spaxels`` as 'stat', 'stat_edge' or 'none' (a YAML null or false counts as 'none')."""
    mode = cfg.muse.get("valid_spaxels", "stat")
    if mode is None or mode is False:
        return "none"
    mode = str(mode).strip().lower()
    if mode not in VALID_SPAXEL_MODES:
        raise ValueError("muse.valid_spaxels must be one of {}, not {!r}".format(
            "|".join(VALID_SPAXEL_MODES), mode))
    return mode


def valid_spaxels(cube, n_planes=16, min_frac=0.5, log=None, return_info=False):
    """Boolean (ny, nx) map of the spaxels that hold usable data.

    ``cube`` is a CubeInfo or a path. ``n_planes`` evenly spaced wavelength planes (the
    centres of equal segments of the wavelength axis) of DATA and STAT are read one at a
    time through ``.section``, so memory stays at a few planes.

    - A plane is skipped when its fraction of finite DATA is below ``min_frac`` of the
      best sampled plane's: the AO notch, NaN on every spaxel. (With footprints that fill
      the grid, as in the CUBS cubes, that is an absolute finite fraction < ``min_frac``.)
    - A spaxel is valid when DATA is finite and STAT is finite and > 0 on at least
      ``min_frac`` of the planes used. Without a STAT extension: when DATA is finite.
    - If no sampled plane has finite data, no spaxel is valid.

    ``return_info=True`` also returns a dict with the sampled ``planes``, their
    ``finite_frac``, the ``used`` flags and ``n_used``.
    """
    if isinstance(cube, CubeInfo):
        path, data_ext, stat_ext = cube.path, cube.data_ext, cube.stat_ext
    else:
        path = str(cube)
        with fits.open(path, memmap=True) as hdul:
            data_ext, stat_ext = cube_extensions(hdul, path, require_stat=False)
    with fits.open(path, memmap=False) as hdul:           # sections are read on demand
        nw, ny, nx = hdul[data_ext].shape
        if stat_ext is not None and tuple(hdul[stat_ext].shape) != (nw, ny, nx):
            raise ValueError("{}: STAT shape {} differs from DATA {}".format(
                path, hdul[stat_ext].shape, (nw, ny, nx)))
        dsec = hdul[data_ext].section
        ssec = hdul[stat_ext].section if stat_ext is not None else None
        n = max(1, min(int(n_planes), nw))
        planes = np.unique(((np.arange(n) + 0.5) * nw / float(n)).astype(int))
        finite_frac = np.zeros(planes.size)
        good = np.zeros((planes.size, ny, nx), dtype=bool)
        for i, k in enumerate(planes):
            ok = np.isfinite(np.asarray(dsec[int(k)]))
            finite_frac[i] = ok.mean()
            if ssec is not None:
                stat = np.asarray(ssec[int(k)])
                with np.errstate(invalid="ignore"):
                    ok &= np.isfinite(stat) & (stat > 0)
            good[i] = ok
    best = float(finite_frac.max())
    used = (finite_frac > 0) & (finite_frac >= min_frac * best)
    n_used = int(used.sum())
    if n_used:
        valid = good[used].sum(axis=0) >= min_frac * n_used
    else:
        valid = np.zeros((ny, nx), dtype=bool)
    if log is not None:
        if not n_used:
            log.warning("valid spaxels: none of the %d sampled planes of %s has finite DATA",
                        planes.size, path)
        log.info("valid spaxels: %d of %d (%s; %d of %d sampled planes used, %d skipped as "
                 "blank)", int(valid.sum()), ny * nx,
                 "DATA finite, STAT > 0" if stat_ext is not None else "DATA finite; no STAT",
                 n_used, planes.size, planes.size - n_used)
    if return_info:
        return valid, {"planes": planes, "finite_frac": finite_frac, "used": used,
                       "n_used": n_used}
    return valid


def aperture_coverage(info, mask, chunk_mb=128.0):
    """Which planes each spaxel of ``mask`` has data on: every plane is read, over the mask's
    bounding box only.

    A spaxel has data on a plane when DATA (``read_block``, so minus ``info.model``) is finite
    and STAT is finite and > 0 (without a STAT extension: DATA finite). A plane is covered when
    at least one spaxel of the mask has data on it, so the AO notch and the cube's blank planes
    do not count against any spaxel.

    Returns a dict: ``missing``, (ny, nx) ints, the covered planes on which the spaxel has no
    data (0 outside the mask); ``covered``, (nw,) bools; ``n_covered``.
    """
    mask = np.asarray(mask, dtype=bool)
    nw, ny, nx = info.shape
    missing = np.zeros((ny, nx), dtype=int)
    covered = np.zeros(nw, dtype=bool)
    if not mask.any():
        return {"missing": missing, "covered": covered, "n_covered": 0}
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    sub = mask[y0:y1, x0:x1]
    lacking = np.zeros(int(sub.sum()), dtype=int)
    step = max(1, int(chunk_mb * 1e6 / (8.0 * (y1 - y0) * (x1 - x0))))
    with fits.open(info.path, memmap=False) as hdul:     # sections are read on demand
        dsec = hdul[info.data_ext].section
        vsec = hdul[info.stat_ext].section if info.stat_ext is not None else None
        for k0 in range(0, nw, step):
            k1 = min(nw, k0 + step)
            good = np.isfinite(read_block(dsec, info, k0, k1, y0, y1, x0, x1)[:, sub])
            if vsec is not None:
                var = np.asarray(vsec[k0:k1, y0:y1, x0:x1], dtype=np.float64)[:, sub]
                with np.errstate(invalid="ignore"):
                    good &= np.isfinite(var) & (var > 0)
            cov = good.any(axis=1)
            covered[k0:k1] = cov
            lacking += np.count_nonzero(~good[cov], axis=0)
    missing[y0:y1, x0:x1][sub] = lacking
    return {"missing": missing, "covered": covered, "n_covered": int(covered.sum())}


def nan_runs(wave, bad):
    """[(first wavelength, last wavelength, n pixels)] of the runs of consecutive True in ``bad``."""
    edges = np.diff(np.concatenate([[0], np.asarray(bad, dtype=np.int8), [0]]))
    starts, ends = np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]
    return [(float(wave[a]), float(wave[b - 1]), int(b - a)) for a, b in zip(starts, ends)]


def robust_sigma(x):
    """1.4826 x the median absolute deviation of the finite values (NaN below 3 of them)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 3:
        return float("nan")
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def continuum_image(info, n_planes=40, lo=6000.0, hi=8500.0):
    """Median over ``n_planes`` evenly spaced planes of DATA in [lo, hi] A: a continuum map."""
    ks = np.where((info.wave >= lo) & (info.wave <= hi))[0]
    if ks.size == 0:
        ks = np.arange(info.shape[0])
    ks = ks[np.unique(np.linspace(0, ks.size - 1, max(1, int(n_planes))).astype(int))]
    with fits.open(info.path, memmap=False) as hdul:
        sec = hdul[info.data_ext].section
        stack = np.stack([read_block(sec, info, int(k), int(k) + 1)[0] for k in ks])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(stack, axis=0)


def continuum_sources(image, valid=None, nsig=3.0, dilate=2):
    """Spaxels above median + nsig robust sigma of the valid ones, grown by ``dilate`` spaxels."""
    from scipy import ndimage
    img = np.asarray(image, dtype=float)
    ok = np.isfinite(img) if valid is None else (np.asarray(valid, dtype=bool) & np.isfinite(img))
    if not ok.any():
        return np.zeros(img.shape, dtype=bool)
    med = np.median(img[ok])
    sig = robust_sigma(img[ok] - med)
    with np.errstate(invalid="ignore"):
        mask = ok & (img > med + nsig * sig)
    if dilate:
        mask = ndimage.binary_dilation(mask, iterations=int(dilate))
    return mask


def grown_mask(mask, gap_pix):
    """``mask`` grown by ``gap_pix`` spaxels (Euclidean): every spaxel within gap_pix of it."""
    from scipy import ndimage
    mask = np.asarray(mask, dtype=bool)
    if gap_pix <= 0 or not mask.any():
        return mask.copy()
    return ndimage.distance_transform_edt(~mask) <= float(gap_pix)


def background_mask(exclude, cx, cy, pix_arcsec, radius_arcsec, valid=None, min_spaxels=100,
                    max_radius_arcsec=6.0, step_arcsec=0.5):
    """(mask, radius used): spaxels within the radius of (cx, cy), not excluded, valid.

    ``exclude`` is what may not count as background (the grown segments and the continuum
    sources). The radius grows by ``step_arcsec`` until ``min_spaxels`` remain or it reaches
    ``max_radius_arcsec``.
    """
    exclude = np.asarray(exclude, dtype=bool)
    ny, nx = exclude.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    r = np.hypot(xx - cx, yy - cy) * pix_arcsec
    ok = ~exclude
    if valid is not None:
        ok &= np.asarray(valid, dtype=bool)
    radius = float(radius_arcsec)
    while True:
        mask = ok & (r <= radius)
        if mask.sum() >= min_spaxels or radius >= max_radius_arcsec:
            return mask, radius
        radius = min(radius + step_arcsec, float(max_radius_arcsec))


def annulus_mask(shape, cx, cy, pix_arcsec, inner_arcsec, outer_arcsec):
    """inner < r <= outer around the (fractional) pixel centre (contamination.py:142-143)."""
    ny, nx = shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) * pix_arcsec
    return (r > inner_arcsec) & (r <= outer_arcsec)


def circle_aperture_mask(wcs, shape, ra, dec, radius_arcsec):
    """The spaxels mpdaf's ``Cube.aperture`` sums for a circle (utils.py extract_muse_spectrum).

    mpdaf centres the circle on its sub-cube grid rather than on the exact position, so
    its selection is reproduced by running the same call on a one-plane cube of spaxel
    indices.
    """
    from mpdaf.obj import Cube, WaveCoord
    from mpdaf.obj import WCS as MpdafWCS

    ny, nx = shape
    index = np.arange(ny * nx, dtype=float).reshape(1, ny, nx)
    cube = Cube(data=index, wcs=MpdafWCS(wcs.to_header()),
                wave=WaveCoord(crval=1.0, cdelt=1.0, shape=1), copy=False)
    sub = cube.subcube_circle_aperture((dec, ra), radius_arcsec,
                                       unit_center=u.deg, unit_radius=u.arcsec)
    picked = np.ma.compressed(sub.data[0]).astype(int)
    mask = np.zeros(ny * nx, dtype=bool)
    mask[picked] = True
    return mask.reshape(ny, nx)


# ---------------------------------------------------------------------------
# extraction
# ---------------------------------------------------------------------------

def extract_spectrum(info, galaxy_mask, clean_mask, subtract=True, extra_rows=(),
                     chunk_mb=128.0, log=None, errors="legacy"):
    """Sum the galaxy spaxels and subtract the mean of the background spaxels (``clean_mask``).

    Port of contamination.py:130-186. Per wavelength, with n = number of galaxy spaxels and
    m = number of background spaxels:

        FLUX     = sum_gal DATA - n * mean_bg             (if subtracted)
        ERR_MUSE = sqrt(sum_gal STAT)
        BKG      = n * mean_bg
        legacy:     ERR_BG = sqrt(n) * std_bg,  ERR = sqrt(ERR_MUSE^2 + ERR_BG^2)
        propagated (and empirical, before its noise factor is applied by the caller):
                    ERR_BG = n * std_bg / sqrt(m), ERR = sqrt(ERR_MUSE^2 + ERR_BG^2)
        (std: nanstd, ddof=1)

    Non-finite galaxy spaxels propagate (as in the legacy sum); non-finite annulus spaxels
    are ignored. Without subtraction (or without clean annulus spaxels) FLUX is the plain
    sum, ERR = ERR_MUSE and ERR_BG = BKG = 0. All outputs are cgs.

    Returns a dict with those columns (wave, flux, err, err_muse, err_bg, bkg), the galaxy
    sum before subtraction (flux_raw), the per-spaxel background mean and std (bkg_mean,
    bkg_std), the background spaxels' mean STAT (stat_bg_mean), the spaxel counts, the
    number of galaxy spaxels with finite DATA per wavelength (n_gal_finite), and a
    white-light image (nanmean over wavelength) filled on the rows that were read.
    """
    if errors not in ERROR_MODES:
        raise ValueError("errors must be one of {}, not {!r}".format(ERROR_MODES, errors))
    galaxy_mask = np.asarray(galaxy_mask, dtype=bool)
    clean_mask = np.asarray(clean_mask, dtype=bool)
    nw, ny, nx = info.shape
    if galaxy_mask.shape != (ny, nx) or clean_mask.shape != (ny, nx):
        raise ValueError("masks must have the cube's spatial shape {}".format((ny, nx)))
    n_gal = int(galaxy_mask.sum())
    n_clean = int(clean_mask.sum())
    if n_gal == 0:
        raise ValueError("the galaxy aperture contains no spaxels of the cube")
    if info.stat_ext is None:
        raise ValueError("{} has no variance (STAT) extension".format(info.path))

    rows = np.where((galaxy_mask | clean_mask).any(axis=1))[0]
    rows = np.concatenate([rows, np.asarray(extra_rows, dtype=int)])
    y0 = int(max(rows.min(), 0))
    y1 = int(min(rows.max() + 1, ny))
    gal = galaxy_mask[y0:y1]
    cln = clean_mask[y0:y1]
    step = max(1, int(chunk_mb * 1e6 / (8.0 * (y1 - y0) * nx)))

    flux_sum = np.empty(nw)
    var_sum = np.empty(nw)
    n_finite = np.zeros(nw, dtype=int)
    bkg_mean = np.zeros(nw)
    bkg_std = np.zeros(nw)
    stat_bg_mean = np.zeros(nw)
    white_sum = np.zeros((y1 - y0, nx))
    white_n = np.zeros((y1 - y0, nx))
    with fits.open(info.path, memmap=False) as hdul:     # sections are read on demand
        dsec = hdul[info.data_ext].section
        vsec = hdul[info.stat_ext].section
        for k0 in range(0, nw, step):
            k1 = min(nw, k0 + step)
            data = read_block(dsec, info, k0, k1, y0, y1)
            var = np.asarray(vsec[k0:k1, y0:y1, :], dtype=np.float64)
            flux_sum[k0:k1] = np.sum(data[:, gal], axis=1)
            n_finite[k0:k1] = np.count_nonzero(np.isfinite(data[:, gal]), axis=1)
            var_sum[k0:k1] = np.sum(var[:, gal], axis=1)
            if n_clean:
                bg = data[:, cln]
                bg[~np.isfinite(bg)] = np.nan
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    bkg_mean[k0:k1] = np.nanmean(bg, axis=1)
                    bkg_std[k0:k1] = np.nanstd(bg, axis=1, ddof=1)
                    vb = var[:, cln]
                    vb[~np.isfinite(vb) | (vb <= 0)] = np.nan
                    stat_bg_mean[k0:k1] = np.nanmean(vb, axis=1)
            finite = np.isfinite(data)
            white_sum += np.where(finite, data, 0.0).sum(axis=0)
            white_n += finite.sum(axis=0)
            del data, var
    bkg_std = np.nan_to_num(bkg_std, nan=0.0, posinf=0.0)

    subtracted = bool(subtract and n_clean > 0)
    if subtract and not n_clean and log is not None:
        log.warning("no clean annulus spaxels: contamination NOT subtracted")
    if subtracted:
        flux = flux_sum - n_gal * bkg_mean
        if errors == "legacy":
            var_bg = n_gal * (bkg_std ** 2)
        else:
            var_bg = n_gal ** 2 * (bkg_std ** 2) / n_clean
        var_tot = var_sum + var_bg
    else:
        flux = flux_sum
        var_bg = np.zeros(nw)
        var_tot = var_sum

    s = info.flux_scale
    white = np.full((ny, nx), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        white[y0:y1] = np.where(white_n > 0, white_sum / white_n, np.nan)
    return {
        "wave": info.wave.copy(),
        "flux": flux * s,
        "err": np.sqrt(var_tot) * s,
        "err_muse": np.sqrt(var_sum) * s,
        "err_bg": np.sqrt(var_bg) * s,
        "bkg": (n_gal * bkg_mean * s) if subtracted else np.zeros(nw),
        "flux_raw": flux_sum * s,
        "bkg_mean": bkg_mean * s,
        "bkg_std": bkg_std * s,
        "stat_bg_mean": stat_bg_mean * s * s,
        "n_gal": n_gal,
        "n_clean": n_clean,
        "n_gal_finite": n_finite,
        "subtracted": subtracted,
        "white": white * s,
        "rows": (y0, y1),
    }


# ---------------------------------------------------------------------------
# diagnostics
# ---------------------------------------------------------------------------

def bkg_fraction_at_lines(wave, flux, bkg, z, medium="air", lsf="muse_udf", names=GUARD_LINES,
                          nsigma=3.0):
    """Share of the raw galaxy sum that the subtracted annulus background makes up at lines.

    sum(BKG) / sum(FLUX + BKG) over the pixels within ``nsigma`` LSF sigmas of each line
    of ``names`` at redshift ``z`` (``markhor.lines.observed_wavelength`` in ``medium``,
    sigma from ``markhor.lines.lsf_sigma``). A line counts when the spectrum covers it: its
    centre is inside the wavelength range on a pixel with finite FLUX and BKG, so a line in
    the AO notch drops out. Only finite pixels enter the sums.

    Returns ``(combined, per_line)``: the ratio over the union of the covered windows
    (None when no line is covered) and an OrderedDict {line: ratio}. A ratio whose
    denominator is not positive is NaN.
    """
    wave = np.asarray(wave, dtype=float)
    flux = np.asarray(flux, dtype=float)
    bkg = np.asarray(bkg, dtype=float)
    ok = np.isfinite(wave) & np.isfinite(flux) & np.isfinite(bkg)
    union = np.zeros(wave.shape, dtype=bool)
    per_line = OrderedDict()
    if not ok.any():
        return None, per_line
    for name in names:
        lam = float(lines.observed_wavelength(name, z, medium))
        if not (np.nanmin(wave) <= lam <= np.nanmax(wave)):
            continue
        if not ok[int(np.nanargmin(np.abs(wave - lam)))]:
            continue
        win = ok & (np.abs(wave - lam) <= nsigma * float(lines.lsf_sigma(lam, lsf)))
        per_line[name] = _bkg_ratio(flux[win], bkg[win])
        union |= win
    combined = _bkg_ratio(flux[union], bkg[union]) if union.any() else None
    return combined, per_line


def _bkg_ratio(flux, bkg):
    total = float(np.sum(flux + bkg))
    return float(np.sum(bkg)) / total if total > 0 else float("nan")


# ---------------------------------------------------------------------------
# empirical errors from empty apertures
# ---------------------------------------------------------------------------

def _running_nanmedian(x, width):
    """Running median over ``width`` (odd) samples, ignoring NaN; NaN where a window has none."""
    x = np.asarray(x, dtype=float)
    width = max(1, int(width) | 1)
    if width == 1 or x.size < width:
        return x.copy()
    pad = width // 2
    xp = np.concatenate([np.full(pad, np.nan), x, np.full(pad, np.nan)])
    win = np.lib.stride_tricks.sliding_window_view(xp, width)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(win, axis=1)


def aperture_copies(galaxy_mask, exclude, valid, cx, cy, pix_arcsec, box_arcsec=30.0,
                    avoid_arcsec=2.0):
    """Non-overlapping translated copies of the galaxy aperture on empty, valid spaxels.

    Copies sit on a grid stepped by the aperture's bounding box (+1 spaxel) within a
    ``box_arcsec`` square around (cx, cy); a copy is kept when every one of its spaxels is
    valid and outside ``exclude``, and it lies at least ``avoid_arcsec`` beyond the
    aperture's own extent from the target. Returns a list of (mask, centre x, centre y).
    """
    gal = np.asarray(galaxy_mask, dtype=bool)
    ny, nx = gal.shape
    ys, xs = np.nonzero(gal)
    ry, rx = int(round(ys.mean())), int(round(xs.mean()))
    dy, dx = ys - ry, xs - rx
    h, w = int(dy.max() - dy.min() + 1), int(dx.max() - dx.min() + 1)
    extent = float(np.hypot(dy, dx).max())
    half = 0.5 * box_arcsec / pix_arcsec
    ok = ~np.asarray(exclude, dtype=bool)
    if valid is not None:
        ok &= np.asarray(valid, dtype=bool)
    out = []
    for yc in np.arange(int(round(cy - half)), int(round(cy + half)) + 1, h + 1):
        for xc in np.arange(int(round(cx - half)), int(round(cx + half)) + 1, w + 1):
            if math.hypot(xc - cx, yc - cy) < 2 * extent + avoid_arcsec / pix_arcsec:
                continue
            yy, xx = yc + dy, xc + dx
            if yy.min() < 0 or xx.min() < 0 or yy.max() >= ny or xx.max() >= nx:
                continue
            if not ok[yy, xx].all():
                continue
            m = np.zeros((ny, nx), dtype=bool)
            m[yy, xx] = True
            out.append((m, float(xc), float(yc)))
    return out


def empty_aperture_noise(info, galaxy_mask, segments, sources, valid, cx, cy, pix_arcsec,
                         gap_arcsec=0.8, radius_arcsec=3.0, max_radius_arcsec=6.0,
                         min_spaxels=100, box_arcsec=60.0, avoid_arcsec=2.0, min_apertures=20,
                         smooth_pix=41, sky_factor=1.5, subtract=True, chunk_mb=128.0, log=None):
    """The noise factor f(lambda) of the galaxy aperture, from copies of it on empty sky.

    Every copy (``aperture_copies``) is background-subtracted exactly like the galaxy (unless
    ``subtract`` is False, as for a galaxy spectrum without subtraction): the mean of its own
    masked region (``background_mask``, with all ``segments`` and the copy
    grown by ``gap_arcsec``, and ``sources``, excluded). Per wavelength

        f_raw = NMAD(copy fluxes) / median(sqrt(sum_copy STAT)),

    smoothed by a running median over ``smooth_pix`` pixels, except at sky lines (where the
    copies' median STAT error exceeds ``sky_factor`` x its own running median), which keep
    f_raw, as MUSE-Wide does for its background correction. The galaxy error is then
    f sqrt(sum_gal STAT).

    Returns a dict: n_apertures, and with at least ``min_apertures`` copies f, f_raw, nmad,
    sig_stat, percentiles (2.5, 16, 50, 84, 97.5 of the copy fluxes, cgs), tail_frac (share
    of copies beyond 3 NMAD) and sky (bool); f is None with too few copies.
    """
    gap_pix = gap_arcsec / pix_arcsec
    seg_grown = grown_mask(segments, gap_pix)
    exclude = seg_grown | np.asarray(sources, dtype=bool) | grown_mask(galaxy_mask, gap_pix)
    copies = []
    for m, xc, yc in aperture_copies(galaxy_mask, exclude, valid, cx, cy, pix_arcsec,
                                     box_arcsec, avoid_arcsec):
        bg, _ = background_mask(exclude | grown_mask(m, gap_pix), xc, yc, pix_arcsec,
                                radius_arcsec, valid, min_spaxels, max_radius_arcsec)
        if bg.sum() >= min_spaxels:
            copies.append((m, bg))
    out = {"n_apertures": len(copies), "f": None}
    if log is not None:
        log.info("empty apertures: %d copies of the %d-spaxel aperture within %.0f\"",
                 len(copies), int(np.sum(galaxy_mask)), box_arcsec)
    if len(copies) < min_apertures:
        return out

    nw, ny, nx = info.shape
    used = np.zeros((ny, nx), dtype=bool)
    for m, bg in copies:
        used |= m | bg
    rows = np.where(used.any(axis=1))[0]
    y0, y1 = int(rows.min()), int(rows.max()) + 1
    local = [(m[y0:y1], bg[y0:y1], int(m.sum())) for m, bg in copies]
    step = max(1, int(chunk_mb * 1e6 / (8.0 * (y1 - y0) * nx)))
    flux = np.empty((len(copies), nw))
    var = np.empty((len(copies), nw))
    with fits.open(info.path, memmap=False) as hdul:
        dsec = hdul[info.data_ext].section
        vsec = hdul[info.stat_ext].section
        for k0 in range(0, nw, step):
            k1 = min(nw, k0 + step)
            data = read_block(dsec, info, k0, k1, y0, y1)
            stat = np.asarray(vsec[k0:k1, y0:y1, :], dtype=np.float64)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                for j, (m, bg, n) in enumerate(local):
                    flux[j, k0:k1] = np.sum(data[:, m], axis=1)
                    if subtract:
                        flux[j, k0:k1] -= n * np.nanmean(data[:, bg], axis=1)
                    var[j, k0:k1] = np.sum(stat[:, m], axis=1)
            del data, stat
    s = info.flux_scale
    flux *= s
    var *= s * s
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(flux, axis=0)
        nmad = 1.4826 * np.nanmedian(np.abs(flux - med), axis=0)
        sig_stat = np.nanmedian(np.sqrt(np.where(var > 0, var, np.nan)), axis=0)
        f_raw = nmad / sig_stat
        tail = np.nanmean(np.abs(flux - med) > 3.0 * nmad, axis=0)
        pct = np.nanpercentile(flux, [2.5, 16, 50, 84, 97.5], axis=0)
    f_raw[~np.isfinite(f_raw)] = np.nan
    smooth = _running_nanmedian(f_raw, smooth_pix)
    sky = np.isfinite(sig_stat) & (sig_stat > sky_factor * _running_nanmedian(sig_stat, smooth_pix))
    f = np.where(sky & np.isfinite(f_raw), f_raw, smooth)
    fill = np.nanmedian(f) if np.isfinite(f).any() else 1.0
    f = np.where(np.isfinite(f), f, fill)
    out.update(f=f, f_raw=f_raw, nmad=nmad, sig_stat=sig_stat, percentiles=pct, tail_frac=tail,
               sky=sky)
    return out
