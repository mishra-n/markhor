"""MUSE spectrum extraction with annulus contamination subtraction.

One implementation for both apertures: the SExtractor segment reprojected onto the MUSE
grid (``segmap``) or a circle (``circle``). Ported from the pre-markhor
spectrometry/contamination.py:96-182 (segment sum, clean-annulus background, error budget),
main.py:107-127 (cube units -> cgs) and spectrometry/utils.py extract_muse_spectrum
(circular aperture).

The cube is read in wavelength chunks, and only the rows the masks touch, so a
several-GB cube costs a few hundred MB of memory.

Spaxel validity (``valid_spaxels``, config ``muse.valid_spaxels``): off the exposure
footprint the CUBS cubes carry finite, non-zero DATA (a near-constant residual) with
STAT = 0, so a finite-DATA test alone keeps them. The AO notch is DATA = NaN, STAT = 0 on
every spaxel.
"""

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
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", u.UnitsWarning)
        unit = u.Unit(str(unit_str).strip(), parse_strict="raise")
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

    @property
    def spatial_shape(self):
        return self.shape[1:]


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
                     chunk_mb=128.0, log=None):
    """Sum the galaxy spaxels and subtract the clean-annulus background.

    Port of contamination.py:130-186. Per wavelength, with n = number of galaxy spaxels:

        FLUX     = sum_gal DATA - n * mean_ann            (if subtracted)
        ERR      = sqrt(sum_gal STAT + n * std_ann^2)     (std: nanstd, ddof=1)
        ERR_MUSE = sqrt(sum_gal STAT)
        ERR_BG   = sqrt(n) * std_ann
        BKG      = n * mean_ann

    Non-finite galaxy spaxels propagate (as in the legacy sum); non-finite annulus spaxels
    are ignored. Without subtraction (or without clean annulus spaxels) FLUX is the plain
    sum, ERR = ERR_MUSE and ERR_BG = BKG = 0. All outputs are cgs.

    Returns a dict with those columns (wave, flux, err, err_muse, err_bg, bkg), the galaxy
    sum before subtraction (flux_raw), the per-spaxel annulus mean and std (bkg_mean,
    bkg_std), the spaxel counts, and a white-light image (nanmean over wavelength) filled on
    the rows that were read.
    """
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
    bkg_mean = np.zeros(nw)
    bkg_std = np.zeros(nw)
    white_sum = np.zeros((y1 - y0, nx))
    white_n = np.zeros((y1 - y0, nx))
    with fits.open(info.path, memmap=False) as hdul:     # sections are read on demand
        dsec = hdul[info.data_ext].section
        vsec = hdul[info.stat_ext].section
        for k0 in range(0, nw, step):
            k1 = min(nw, k0 + step)
            data = np.asarray(dsec[k0:k1, y0:y1, :], dtype=np.float64)
            var = np.asarray(vsec[k0:k1, y0:y1, :], dtype=np.float64)
            flux_sum[k0:k1] = np.sum(data[:, gal], axis=1)
            var_sum[k0:k1] = np.sum(var[:, gal], axis=1)
            if n_clean:
                bg = data[:, cln]
                bg[~np.isfinite(bg)] = np.nan
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    bkg_mean[k0:k1] = np.nanmean(bg, axis=1)
                    bkg_std[k0:k1] = np.nanstd(bg, axis=1, ddof=1)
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
        var_bg = n_gal * (bkg_std ** 2)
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
        "n_gal": n_gal,
        "n_clean": n_clean,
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
