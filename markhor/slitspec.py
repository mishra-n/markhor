"""The spectrum stage for ``spectrum_source: slit``: a 1-D spectrum, read in place.

``slit.format: table`` reads any 1-D spectrum from a FITS table or a text file (read_table). Three
more formats are those of one set of Magellan LDSS3 / IMACS reductions, all on a linear grid in
vacuum Angstrom (the reductions' arc line lists are vacuum), not heliocentric:

  spec1d   the redshift tool's table, ``<mask>_spec1D/<mask>_<ROW>_<ID>.fits`` (HDU 1): wave, flux,
           error, mask (1 = good, the tool's trusted pixels), model (its best redshift template),
           flat, arc (zeros), raw, rawerr (counts; absent in 2018 files). No header metadata.
  1dspec   the per-object image ``<mask>/<ID>_1dspec.fits`` (6, N): raw, raw noise, sky, raw
           flats, fluxed spectrum, fluxed noise, with the instrument header (date, site,
           grism) and a linear wavelength solution (CRVAL1, CD1_1, CRPIX1).
  cosmos   the 2018 COSMOS multi-slit cube ``<mask>_1spec.fits`` (6, Nslit, N), the same planes,
           the slit given by the OBJnnn header key that holds the object's ID; a minimal header.
           Its sky plane is not on the object's wavelength frame (the [OI] lines fall 10-40 A off
           while the object's own lines sit at its redshift), so it is not used.

``flux``/``error`` (planes 4/5) are relatively flux-calibrated (sensitivity applied, arbitrary
scale) except on the masks fluxCalibrate.py put on an absolute scale (slit.flux: absolute). A
spectrum inside a zip archive is read from the archive (zipfile, never extracted).

What the stage writes (spectrum_1d.fits, the MUSE product's layout, header SPECSRC = slit):
  * WAVE: vacuum, heliocentric (slit.heliocentric auto: the header's date, site and the target
    position give the correction; without them it stays as observed, ~30 km/s inside linefit's
    dz prior);
  * FLUX, ERR: ERR = 0 (no weight) on the tool's masked pixels, outside the trusted range, and in
    the telluric A and B bands of relative spectra (MASKBITS says which); ERR is the pipeline
    noise inflated to the scatter of the line-free residuals, with a share of the sky added in
    quadrature (NOISEFAC, SKYFRAC; both fitted per spectrum);
  * the LSF: FWHM(lambda) from the sky lines of the sky plane (a format-1dspec or cosmos file, or
    the aux file), else the instrument's nominal FWHM; the fitted LSF is slit.lsf_floor times it,
    since an object narrower than the slit has narrower lines than the slit-filling sky (linefit's
    free sigma_v takes up the rest). Written as ``fwhm_poly:c0,c1`` (markhor.lines.lsf_sigma);
  * the wavelength medium checked on the [OI] sky lines when there is a sky spectrum (SKYMED).

FLUXUNIT is ``relative`` for relative spectra, which markhor.sed.fit refuses to fit: the slit
spectrum is calibrated against the photometric bagpipes fit in sed_products (markhor.sed.slitcal),
never fitted.
"""

import io
import math
import re
import warnings
import zipfile

import numpy as np

C_KMS = 299792.458

# Nominal FWHM [A] of a 1" slit (slit-limited: the slit width in pixels x the dispersion) and the
# range the reductions trust (the redshift tool masks LDSS3 VPH-All outside 5000-9800 A: no order
# blocking filter in the red, the blue end of the response).
INSTRUMENTS = {
    "LDSS3": {"fwhm": 10.0, "trusted": (5000.0, 9800.0)},        # VPH-All, 1.89 A/px, 0.188"/px
    "IMACS_150l": {"fwhm": 13.0, "trusted": (5000.0, 9800.0)},   # Gri-150-18.8 + GG495, 2.63 A/px, 0.2"/px
    "IMACS_200l": {"fwhm": 9.0, "trusted": (4500.0, 9800.0)},    # Gri-200-15.0, 2.04 A/px (sky lines: 8.7-9.0 A)
    "DESI": {"fwhm": 1.8, "trusted": (3600.0, 9820.0)},
}
# Telluric O2 bands, observed vacuum Angstrom (B and A)
TELLURIC_VAC = ((6865.0, 6960.0), (7592.0, 7700.0))
# [OI] night-sky lines (air, vacuum) for the medium check
OI_SKY = ((5577.338, 5578.887), (6300.304, 6302.046), (6363.776, 6365.536))
# a sky spectrum whose [OI] lines are further than this from their vacuum wavelengths is not on the
# spectrum's frame
SKY_ALIGN_A = 3.0
# MASKBITS
BIT_INVALID, BIT_TOOL, BIT_RANGE, BIT_TELLURIC, BIT_DROPOUT = 1, 2, 4, 8, 16
# dropouts: runs of >= DROP_MIN_PIX pixels below DROP_FRAC of the local running median (+-DROP_HALF_A)
# and DROP_SIGMA errors under it -- holes in a slit's extraction (a 30 A run of zero counts next to
# [OIII] in an IMACS slit) that the error plane does not flag; no stellar feature at slit
# resolution is that deep
DROP_MIN_PIX, DROP_FRAC, DROP_SIGMA, DROP_HALF_A = 4, 0.3, 5.0, 60.0
PLANES = {"raw": 0, "rawerr": 1, "sky": 2, "flat": 3, "flux": 4, "err": 5}
LCO = {"lat": -29.01423, "lon": -70.69242, "height": 2405.0}        # Las Campanas (header SITE*)


class SlitError(ValueError):
    pass


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------

def open_fits(path, member=None):
    """An HDUList of ``path``, or of ``member`` inside the zip archive ``path`` (read in place)."""
    from astropy.io import fits
    if member:
        with zipfile.ZipFile(str(path)) as zf:
            data = zf.read(member)
        return fits.open(io.BytesIO(data))
    return fits.open(str(path), memmap=False)


def linear_wave(header, n):
    crval = float(header["CRVAL1"])
    step = float(header.get("CD1_1") or header.get("CDELT1"))
    crpix = float(header.get("CRPIX1", 1.0))
    return crval + step * (np.arange(n) + 1.0 - crpix)


def read_spec1d(hdul):
    d = hdul[1].data
    names = [n.lower() for n in d.columns.names]
    col = lambda n: np.array(d[n], dtype=float) if n in names else None
    out = {"wave": col("wave"), "flux": col("flux"), "err": col("error"), "model": col("model"),
           "raw": col("raw"), "rawerr": col("rawerr"), "sky": None, "header": {}}
    m = col("mask")
    out["tool_good"] = (m == 1) if m is not None else None
    return out


def read_1dspec(hdul):
    h = hdul[0].header
    d = np.asarray(hdul[0].data, dtype=float)
    if d.ndim != 2 or d.shape[0] < 6:
        raise SlitError("a 1dspec image has 6 planes (raw, noise, sky, flats, flux, noise); got shape {}".format(d.shape))
    out = {k: d[i] for k, i in PLANES.items()}
    out.update(wave=linear_wave(h, d.shape[1]), model=None, tool_good=None, header=dict(h))
    return out


def read_cosmos(hdul, obj):
    h = hdul[0].header
    d = np.asarray(hdul[0].data, dtype=float)
    def same(a, b):          # slit IDs: "06486" == "6486"
        a, b = str(a).strip(), str(b).strip()
        return a == b or (a.isdigit() and b.isdigit() and int(a) == int(b))
    keys = [k for k in h if re.match(r"OBJ\d+$", k) and same(h[k], obj)]
    if not keys:
        raise SlitError("no OBJnnn key holds {!r}".format(obj))
    k = int(keys[0][3:]) - 1
    if d.ndim != 3 or d.shape[0] < 6:
        raise SlitError("a COSMOS spectrum needs the 6-plane _1spec file (got {}); the 4-plane _2p file "
                        "has no fluxed planes".format(d.shape))
    out = {key: d[i, k] for key, i in PLANES.items()}
    out["sky"] = None                   # not on the object's wavelength frame (module docstring)
    out.update(wave=linear_wave(h, d.shape[2]), model=None, tool_good=None, header=dict(h), slit=k + 1)
    return out


TABLE_WAVE = ("wave", "wavelength", "lambda", "lam")
TABLE_ERR = ("err", "error", "sigma", "flux_err", "ferr")


def _table_spec(get, names, where):
    """The spectrum dict of a table whose columns ``names`` (lower case) are read with ``get``."""
    def first(candidates):
        for n in candidates:
            if n in names:
                return np.array(get(n), dtype=float)
        return None
    wave = first(TABLE_WAVE)
    if wave is None and "loglam" in names:               # log10 wavelength (SDSS spectra)
        wave = 10.0 ** np.array(get("loglam"), dtype=float)
    flux, err = first(("flux",)), first(TABLE_ERR)
    if err is None and "ivar" in names:                   # inverse variance; <= 0 means no weight
        ivar = np.array(get("ivar"), dtype=float)
        err = np.where(ivar > 0, 1.0 / np.sqrt(np.where(ivar > 0, ivar, 1.0)), 0.0)
    if wave is None or flux is None or err is None:
        raise SlitError("{}: a table spectrum needs a wavelength column ({} or loglam), flux, and an error "
                        "column ({} or ivar); it has {}".format(where, ", ".join(TABLE_WAVE),
                                                             ", ".join(TABLE_ERR), ", ".join(names)))
    if not np.all(np.diff(wave) > 0):
        raise SlitError("{}: the wavelengths must increase".format(where))
    mask = first(("mask",))
    return {"wave": wave, "flux": flux, "err": err, "model": None, "raw": None, "rawerr": None,
            "sky": first(("sky",)), "tool_good": (mask == 1) if mask is not None else None, "header": {}}


def read_table(path, member=None):
    """slit.format table: any 1-D spectrum, as a FITS binary table (the first table HDU) or a text
    file with a header line naming its columns (whitespace or comma separated, '#' comments).

    Columns, by name in any case: the wavelength in Angstrom (wave, wavelength, lambda or lam; or
    loglam = log10 of it), flux, the 1 sigma error (err, error, sigma, flux_err or ferr; or ivar, the
    inverse variance), and optionally mask (1 = good pixel) and sky (a sky spectrum on the same
    wavelengths: its lines give the LSF). The medium of the wavelengths is slit.medium."""
    text = None
    if not member:
        with open(str(path), "rb") as fh:
            if fh.read(6) != b"SIMPLE":
                fh.seek(0)
                text = fh.read().decode("utf-8", "replace")
    if text is None:
        with open_fits(path, member) as hdul:
            tables = [h for h in hdul if getattr(h, "columns", None) is not None and h.data is not None]
            if not tables:
                raise SlitError("{}: no table HDU".format(path))
            d = tables[0].data
            names = [n.lower() for n in d.columns.names]
            cols = dict(zip(names, d.columns.names))
            spec = _table_spec(lambda n: d[cols[n]], names, path)
            spec["header"] = dict(hdul[0].header)
        return spec
    rows = [line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    if len(rows) < 2:
        raise SlitError("{}: no data rows".format(path))
    split = (lambda s: [c.strip() for c in s.split(",")]) if "," in rows[0] else (lambda s: s.split())
    names = [n.lower() for n in split(rows[0])]
    try:
        data = np.array([[float(c) for c in split(r)] for r in rows[1:]], dtype=float)
    except ValueError as exc:
        raise SlitError("{}: {} (the first line must name the columns)".format(path, exc))
    if data.ndim != 2 or data.shape[1] != len(names):
        raise SlitError("{}: {} column names but rows of {} values".format(path, len(names), data.shape[-1]))
    return _table_spec(lambda n: data[:, names.index(n)], names, path)


def read(slit):
    """The spectrum of a ``slit`` config block as a dict of arrays (wave, flux, err, sky, raw,
    rawerr, model, tool_good) plus ``header`` (the instrument header, from the aux file when the
    main one has none)."""
    fmt = str(slit.get("format"))
    if fmt == "table":
        spec = read_table(slit.get("file"), slit.get("member"))
    else:
        with open_fits(slit.get("file"), slit.get("member")) as hdul:
            if fmt == "spec1d":
                spec = read_spec1d(hdul)
            elif fmt == "1dspec":
                spec = read_1dspec(hdul)
            elif fmt == "cosmos":
                spec = read_cosmos(hdul, slit.get("object"))
            else:
                raise SlitError("unknown slit.format {!r}".format(fmt))
    aux = slit.get("aux_file")
    if aux:
        # the same object's 1dspec image (possibly in a zip: "archive::member")
        path, _, member = str(aux).partition("::")
        with open_fits(path, member or None) as hdul:
            a = read_1dspec(hdul)
        if not spec["header"]:
            spec["header"] = a["header"]
        if spec.get("sky") is None:
            if a["wave"].shape == spec["wave"].shape and np.allclose(a["wave"], spec["wave"], atol=1e-3):
                spec["sky"] = a["sky"]
                if spec.get("rawerr") is None:
                    spec["raw"], spec["rawerr"] = a["raw"], a["rawerr"]
            else:
                spec["sky"] = np.interp(spec["wave"], a["wave"], a["sky"], left=np.nan, right=np.nan)
    if spec["wave"] is None or spec["flux"] is None or spec["err"] is None:
        raise SlitError("{}: no wave/flux/error".format(slit.get("file")))
    return spec


# ---------------------------------------------------------------------------
# corrections
# ---------------------------------------------------------------------------

def heliocentric_kms(header, ra, dec):
    """The heliocentric velocity correction [km/s] at the header's date and site, or None."""
    date = header.get("UT-DATE") or header.get("DATE-OBS")
    if not date:
        return None
    t = header.get("UT-TIME") or header.get("TIME-OBS") or "00:00:00"
    from astropy import units as u
    from astropy.coordinates import EarthLocation, SkyCoord
    from astropy.time import Time
    try:
        when = Time("{}T{}".format(str(date).strip()[:10], str(t).strip()), scale="utc")
        loc = EarthLocation.from_geodetic(lon=float(header.get("SITELONG", LCO["lon"])) * u.deg,
                                          lat=float(header.get("SITELAT", LCO["lat"])) * u.deg,
                                          height=float(header.get("SITEALT", LCO["height"])) * u.m)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            v = SkyCoord(ra=ra * u.deg, dec=dec * u.deg).radial_velocity_correction(
                kind="heliocentric", obstime=when, location=loc)
        return float(v.to(u.km / u.s).value)
    except Exception:
        return None


def sensitivity(spec):
    """flux / raw counts per pixel, from the noise planes (both pure noise, so smooth); None
    without raw noise."""
    if spec.get("rawerr") is None:
        return None
    re = np.asarray(spec["rawerr"], float)
    s = np.where(re > 0, np.asarray(spec["err"], float) / np.where(re > 0, re, 1.0), np.nan)
    ok = np.isfinite(s) & (s > 0)
    if ok.sum() < 50:
        return None
    from scipy.ndimage import median_filter
    filled = np.interp(np.arange(s.size), np.flatnonzero(ok), s[ok])
    return median_filter(filled, size=25, mode="nearest")


def gauss_fit(x, y):
    """(amplitude, centre, sigma, background) of a Gaussian + constant, or None."""
    from scipy.optimize import curve_fit
    ok = np.isfinite(y)
    if ok.sum() < 8:
        return None
    x, y = x[ok], y[ok]
    b0 = np.median(np.r_[y[:3], y[-3:]])
    i = int(np.argmax(y))
    try:
        p, _ = curve_fit(lambda xx, a, c, s, b: a * np.exp(-0.5 * ((xx - c) / s) ** 2) + b, x, y,
                         p0=[y[i] - b0, x[i], 2.5, b0], maxfev=4000)
    except Exception:
        return None
    return p[0], p[1], abs(p[2]), p[3]


def sky_lines(wave, sky, lo=5200.0, hi=9700.0, n_max=40, half=12.0, iso=25.0):
    """[(centre, FWHM)] of isolated night-sky lines (nothing above 30% of the line between
    ``half`` and ``iso`` A from it), Gaussian-fitted within +-``half`` A on the sky spectrum."""
    sky = np.asarray(sky, float)
    ok = np.isfinite(sky) & (wave > lo) & (wave < hi)
    if ok.sum() < 100:
        return []
    from scipy.ndimage import median_filter
    base = median_filter(np.where(np.isfinite(sky), sky, 0.0), size=61, mode="nearest")
    resid = np.where(ok, sky - base, 0.0)
    noise = 1.4826 * np.median(np.abs(resid[ok] - np.median(resid[ok])))
    step = float(np.median(np.diff(wave)))
    peaks = [i for i in range(2, wave.size - 2) if ok[i] and resid[i] > 20 * noise
             and resid[i] == resid[max(0, i - int(half / step)):i + int(half / step) + 1].max()]
    peaks.sort(key=lambda i: -resid[i])
    out = []
    for i in peaks[:n_max]:
        win = (wave > wave[i] - half) & (wave < wave[i] + half)
        others = (np.abs(wave - wave[i]) > half) & (np.abs(wave - wave[i]) < iso)
        if others.any() and resid[others].max() > 0.3 * resid[i]:
            continue
        g = gauss_fit(wave[win], sky[win])
        if g is None or not (0.4 * step < g[2] < 6.0 * step) or abs(g[1] - wave[i]) > 2 * step:
            continue
        out.append((float(g[1]), float(2.3548 * g[2])))
    return sorted(out)


def lsf_from_sky(wave, sky):
    """(c0, c1, n_lines, rms) of FWHM = c0 + c1 (lambda/1000 - 7) from the sky lines, or None."""
    lines = sky_lines(wave, sky)
    if len(lines) < 4:
        return None
    lam = np.array([l[0] for l in lines])
    fw = np.array([l[1] for l in lines])
    med = np.median(fw)
    keep = np.abs(fw - med) < 3 * max(1.4826 * np.median(np.abs(fw - med)), 0.05 * med)
    lam, fw = lam[keep], fw[keep]
    if lam.size < 4:
        return None
    x = lam / 1000.0 - 7.0
    if np.ptp(x) > 1.5 and lam.size >= 6:
        c1, c0 = np.polyfit(x, fw, 1)
    else:
        c0, c1 = float(np.median(fw)), 0.0
    rms = float(np.std(fw - (c0 + c1 * x)))
    return float(c0), float(c1), int(lam.size), rms


def lsf_string(c0, c1, scale=1.0):
    """markhor.lines.lsf_sigma spec of FWHM = scale (c0 + c1 (lambda/1000 - 7))."""
    return "fwhm_poly:{:.4f},{:.5f}".format(scale * c0, scale * c1)


def medium_check(wave, sky):
    """'vacuum' | 'air' | None from the [OI] sky-line centroids (median offset to each list)."""
    if sky is None:
        return None, None
    d_air, d_vac = [], []
    for air, vac in OI_SKY:
        win = (wave > vac - 10) & (wave < vac + 10)
        if win.sum() < 6:
            continue
        g = gauss_fit(wave[win], np.asarray(sky, float)[win])
        if g is None or g[0] <= 0:
            continue
        d_air.append(g[1] - air)
        d_vac.append(g[1] - vac)
    if not d_vac:
        return None, None
    ma, mv = float(np.median(d_air)), float(np.median(d_vac))
    return ("vacuum" if abs(mv) < abs(ma) else "air"), mv


def line_windows(wave, z, half_kms=1500.0):
    """Pixels within +-half_kms of the strong emission lines at z (vacuum)."""
    from markhor import lines as L
    m = np.zeros(wave.shape, bool)
    for name in ("OII_3727", "OII_3729", "NeIII_3869", "Hdelta", "Hgamma", "Hbeta", "OIII_4960", "OIII_5008",
                 "OI_6302", "NII_6549", "Halpha", "NII_6585", "SII_6718", "SII_6732"):
        lam = L.rest_wavelength(name) * (1.0 + z)
        m |= np.abs(wave - lam) < lam * half_kms / C_KMS
    return m


def noise_model(wave, flux, err, sky, use, z):
    """(noise factor n, sky fraction f): ERR'^2 = (n ERR)^2 + (f SKY)^2 from the scatter of the
    line-free residuals around a running median, in bins of sky / ERR."""
    from scipy.ndimage import median_filter
    sel = use & ~line_windows(wave, z) & np.isfinite(flux) & (err > 0)
    if sel.sum() < 200:
        return 1.0, 0.0
    f = np.where(sel, flux, np.nan)
    idx = np.flatnonzero(sel)
    cont = np.full(f.shape, np.nan)
    cont[idx] = median_filter(f[idx], size=41, mode="nearest")
    r = (flux - cont)[sel] / err[sel]
    s = (np.asarray(sky, float)[sel] / err[sel]) if sky is not None else np.zeros(r.size)
    s = np.where(np.isfinite(s), s, 0.0)
    q = np.quantile(s, np.linspace(0, 1, 9))
    A, b = [], []
    for lo, hi in zip(q[:-1], q[1:]):
        m = (s >= lo) & (s <= hi)
        if m.sum() < 30:
            continue
        mad = 1.4826 * np.median(np.abs(r[m] - np.median(r[m])))
        A.append([1.0, float(np.mean(s[m] ** 2))])
        b.append(mad ** 2)
    if len(A) < 2:
        return 1.0, 0.0
    from scipy.optimize import nnls
    coef, _ = nnls(np.array(A), np.array(b))
    n = math.sqrt(max(coef[0], 0.0)) if coef[0] > 0 else 1.0
    fsky = math.sqrt(max(coef[1], 0.0)) if sky is not None else 0.0
    return float(np.clip(n, 0.5, 5.0)), float(min(fsky, 0.2))


def dropouts(wave, flux, err, use, min_pix=DROP_MIN_PIX, frac=DROP_FRAC, nsig=DROP_SIGMA, half_a=DROP_HALF_A):
    """Boolean mask of extraction dropouts (see DROP_*): pixels far below the running median of the
    usable pixels within +-half_a, in runs of at least min_pix; the median is of a positive continuum
    only (a spectrum whose local median is not > 3 errors gets no dropouts)."""
    wave, flux, err = (np.asarray(a, float) for a in (wave, flux, err))
    out = np.zeros(wave.size, bool)
    idx = np.flatnonzero(use)
    if idx.size < 3 * min_pix:
        return out
    w, f, e = wave[idx], flux[idx], err[idx]
    lo = np.searchsorted(w, w - half_a)
    hi = np.searchsorted(w, w + half_a)
    med = np.array([np.median(f[a:b]) for a, b in zip(lo, hi)])
    low = (med > 3.0 * e) & (f < frac * med) & (f < med - nsig * e)
    # runs of consecutive usable pixels
    k = 0
    while k < low.size:
        if not low[k]:
            k += 1
            continue
        j = k
        while j + 1 < low.size and low[j + 1] and idx[j + 1] == idx[j] + 1:
            j += 1
        if j - k + 1 >= min_pix:
            out[idx[k:j + 1]] = True
        k = j + 1
    return out


def prepare(spec, slit, z, ra, dec):
    """Masks, corrections and the LSF: the arrays and header keys of spectrum_1d.fits."""
    inst = str(slit.get("instrument"))
    known = INSTRUMENTS.get(inst)
    if known is None and not slit.get("lsf_fwhm"):
        # another instrument works with its line-spread function given
        raise SlitError("unknown slit.instrument {!r} (known: {}); for another instrument set "
                        "slit.lsf_fwhm".format(inst, ", ".join(INSTRUMENTS)))
    wave = np.asarray(spec["wave"], float)
    flux = np.asarray(spec["flux"], float)
    err = np.asarray(spec["err"], float)
    keys = []
    # wavelength medium: the reductions are vacuum. The [OI] sky lines are recorded as a check (a
    # few reductions sit 1-2 A off, inside linefit's dz prior); a sky off by more than
    # SKY_ALIGN_A is not on the spectrum's frame and is not used at all
    sky_raw = spec.get("sky")
    med, dvac = medium_check(wave, sky_raw)
    medium = str(slit.get("medium") or "vacuum")
    if dvac is not None and abs(dvac) > SKY_ALIGN_A:
        keys.append(("SKYALIGN", False, "the sky's [OI] lines are {:+.1f} A off: sky not used".format(dvac)))
        sky_raw, med = None, None
    if medium == "air":
        from markhor import lines as L
        wave = L.air_to_vac(wave)
    keys += [("SKYMED", med or "none", "medium of the [OI] sky lines (none: no sky spectrum)"),
             ("SKYDVAC", round(dvac, 3) if dvac is not None else 0.0, "[OI] centroid - vacuum wavelength [A]")]
    # heliocentric correction
    auto = str(slit.get("heliocentric", "auto")) == "auto"
    if auto and str(slit.get("format")) == "table" and not ("SITELONG" in spec["header"] and "SITELAT" in spec["header"]):
        # a table from any instrument: without the site in its header it is taken as given (the
        # named formats come from one observatory, whose position is the fallback)
        auto = False
    v = heliocentric_kms(spec["header"], ra, dec) if auto else None
    if v is not None:
        wave = wave * (1.0 + v / C_KMS)
    keys += [("HELIOCOR", v is not None, "heliocentric correction applied to WAVE"),
             ("HELIOVEL", round(v, 3) if v is not None else 0.0, "heliocentric correction [km/s]")]
    # masks
    bits = np.zeros(wave.size, dtype=np.int16)
    invalid = ~(np.isfinite(flux) & np.isfinite(err) & (err > 0) & (flux != 0))
    bits[invalid] |= BIT_INVALID
    if spec.get("tool_good") is not None:
        bits[~spec["tool_good"]] |= BIT_TOOL
    # without a range (and for an instrument not in INSTRUMENTS) the whole spectrum is trusted
    lo, hi = slit.get("trusted_range") or (known["trusted"] if known else
                                           (float(np.nanmin(wave)), float(np.nanmax(wave))))
    bits[(wave < float(lo)) | (wave > float(hi))] |= BIT_RANGE
    if str(slit.get("telluric", "mask")) == "mask" and str(slit.get("flux", "relative")) == "relative":
        for a, b in TELLURIC_VAC:
            bits[(wave >= a) & (wave <= b)] |= BIT_TELLURIC
    drop = dropouts(wave, flux, err, bits == 0)
    bits[drop] |= BIT_DROPOUT
    keys.append(("NDROPOUT", int(drop.sum()), "pixels masked as extraction dropouts (MASKBITS 16)"))
    use = bits == 0
    if use.sum() < 100:
        raise SlitError("only {} usable pixels".format(int(use.sum())))
    keys += [("TRUSTLO", float(lo), "trusted range low [A]"), ("TRUSTHI", float(hi), "trusted range high [A]")]
    # the sky in the fluxed spectrum's units, and the empirical noise
    s = sensitivity(spec)
    sky = (np.asarray(sky_raw, float) * s) if (sky_raw is not None and s is not None) else None
    nfac, fsky = noise_model(wave, flux, err, sky, use, z)
    err_new = np.sqrt((nfac * err) ** 2 + ((fsky * sky) ** 2 if sky is not None else 0.0))
    err_new[~use] = 0.0
    keys += [("NOISEFAC", round(nfac, 4), "pipeline noise x this (line-free residual scatter)"),
             ("SKYFRAC", round(fsky, 4), "fraction of the sky added to the noise in quadrature")]
    # LSF
    meas = lsf_from_sky(wave, sky_raw) if sky_raw is not None else None
    floor = float(slit.get("lsf_floor") or 1.0)
    if meas is not None:
        c0, c1, nl, rms = meas
        src = "sky"
    else:
        c0, c1, nl, rms = float(slit.get("lsf_fwhm") or known["fwhm"]), 0.0, 0, 0.0
        src = "config" if slit.get("lsf_fwhm") else "nominal"
    keys += [("LSF", lsf_string(c0, c1, floor), "fitted LSF: lsf_floor x the measured FWHM"),
             ("LSFMEAS", lsf_string(c0, c1), "FWHM(lambda) = c0 + c1 (lambda/1000 - 7) [A]"),
             ("LSFSRC", src, "sky (fitted sky lines) | config | nominal"),
             ("LSFNLINE", nl, "sky lines behind LSFMEAS"), ("LSFRMS", round(rms, 3), "rms of the sky FWHM fit [A]"),
             ("LSFFLOOR", floor, "slit.lsf_floor")]
    return {"wave": wave, "flux": np.where(invalid, 0.0, flux), "err": err_new, "err_pipe": np.where(invalid, 0.0, err),
            "sky": sky if sky is not None else np.zeros(wave.size), "maskbits": bits,
            "model": spec.get("model") if spec.get("model") is not None else np.zeros(wave.size),
            "keys": keys, "lsf": (c0, c1), "use": use}


# ---------------------------------------------------------------------------
# the stage
# ---------------------------------------------------------------------------

def write_fits(path, res, cfg, slit, spec_header):
    from astropy.io import fits
    relative = str(slit.get("flux", "relative")) == "relative"
    unit = "relative" if relative else "erg/s/cm2/Angstrom"
    cols = [fits.Column(name="WAVE", format="D", unit="Angstrom", array=res["wave"])]
    for name, key in (("FLUX", "flux"), ("ERR", "err"), ("ERR_PIPE", "err_pipe"), ("SKY", "sky"), ("MODEL", "model")):
        cols.append(fits.Column(name=name, format="D", array=np.asarray(res[key], float)))
    cols.append(fits.Column(name="MASKBITS", format="I", array=res["maskbits"]))
    table = fits.BinTableHDU.from_columns(cols, name="SPECTRUM")
    keys = [
        ("SPECSRC", "slit", "spectrum_source: an LDSS3/IMACS/DESI 1-D spectrum (markhor.slitspec)"),
        ("AIRORVAC", "vac", "wavelength medium of WAVE"),
        ("CALIBRAT", False, "spectrophotometric calibration applied"),
        ("FLUXCAL", "relative" if relative else "absolute", "relative: sensitivity-corrected, arbitrary scale"),
        ("FLUXUNIT", unit, "unit of FLUX, ERR"),
        ("NOTCH", "none", "no AO notch"),
        ("Z", float(cfg.z), "systemic redshift (config)"),
        ("INSTRUME", str(slit.get("instrument")), "slit.instrument"),
        ("SLITMASK", str(slit.get("mask") or ""), "slit.mask"),
        ("SPECFMT", str(slit.get("format")), "slit.format"),
        ("SPECFILE", str(slit.get("file"))[-68:], "slit.file (end)"),
        ("SPECMEMB", str(slit.get("member") or "")[-68:], "slit.member (end)"),
        ("AUXFILE", str(slit.get("aux_file") or "")[-68:], "slit.aux_file (end)"),
        ("EXPTIME", float(spec_header.get("EXPTIME", 0.0) or 0.0), "exposure time [s] (header)"),
        ("DATEOBS", str(spec_header.get("UT-DATE") or spec_header.get("DATE-OBS") or ""), "date (header)"),
        ("RA", float(cfg.target.ra), "target RA [deg]"),
        ("DEC", float(cfg.target.dec), "target Dec [deg]"),
        ("TARGET", str(cfg.name), ""),
    ] + list(res["keys"])
    primary = fits.PrimaryHDU()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fits.verify.VerifyWarning)
        for hdr in (primary.header, table.header):
            for key, value, comment in keys:
                hdr[key] = (value, comment)
        table.header["COMMENT"] = "Slit spectrum, relative flux scale (markhor spectrum stage, slitspec)"
        fits.HDUList([primary, table]).writeto(str(path), overwrite=True)


def plot(path, res, cfg, slit):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from markhor import lines as L
    wave, flux, err, use = res["wave"], res["flux"], res["err"], res["use"]
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), gridspec_kw={"height_ratios": [3, 1.2, 1.2], "hspace": 0.3})
    ax = axes[0]
    ax.plot(wave, np.where(use, flux, np.nan), color="k", lw=0.5, label="flux (used)")
    ax.plot(wave, np.where(use, np.nan, flux), color="0.75", lw=0.5, label="masked")
    ax.plot(wave, np.where(use, err, np.nan), color="tab:red", lw=0.5, label="ERR (empirical)")
    if np.any(res["model"]):
        ax.plot(wave, res["model"], color="tab:blue", lw=0.6, alpha=0.6, label="redshift-tool template")
    good = flux[use]
    lo, hi = np.percentile(good, [1, 99.5]) if good.size else (0, 1)
    ax.set_ylim(lo - 0.2 * (hi - lo), hi + 0.3 * (hi - lo))
    for name in ("OII_3727", "Hbeta", "OIII_5008", "Halpha", "NII_6585", "SII_6718"):
        lam = L.rest_wavelength(name) * (1 + cfg.z)
        if wave[0] < lam < wave[-1]:
            ax.axvline(lam, color="tab:green", lw=0.6, ls=":")
            ax.text(lam, ax.get_ylim()[1], name.split("_")[0], fontsize=7, rotation=90, va="top", color="tab:green")
    for a, b in TELLURIC_VAC:
        ax.axvspan(a, b, color="tab:orange", alpha=0.12)
    hdr = dict((k, v) for k, v, _ in res["keys"])
    ax.set_title("{}: {} {} slit spectrum ({}), z = {:.4f}; heliocentric {}; noise x{:.2f}, sky frac {:.3f}\n"
                 "what to look for: the lines at the green markers, masked regions (grey; tellurics orange), "
                 "ERR tracking the scatter".format(cfg.name, slit.get("instrument"), slit.get("mask"), slit.get("format"),
                                                   cfg.z, "{:+.1f} km/s".format(hdr["HELIOVEL"]) if hdr["HELIOCOR"] else "not applied",
                                                   hdr["NOISEFAC"], hdr["SKYFRAC"]), fontsize=9)
    ax.set_ylabel("flux ({})".format("relative" if str(slit.get("flux", "relative")) == "relative" else "erg/s/cm2/A"))
    ax.legend(fontsize=7, ncol=4)
    ax = axes[1]
    ax.plot(wave, res["sky"], color="tab:purple", lw=0.5)
    ax.set_ylabel("sky (flux units)")
    ax.set_xlim(axes[0].get_xlim())
    ax = axes[2]
    c0, c1 = res["lsf"]
    lam = np.linspace(wave[0], wave[-1], 50)
    ax.plot(lam, c0 + c1 * (lam / 1000 - 7), color="k", label="FWHM ({}): {}".format(hdr["LSFSRC"], hdr["LSFMEAS"]))
    ax.plot(lam, hdr["LSFFLOOR"] * (c0 + c1 * (lam / 1000 - 7)), color="k", ls="--", label="fitted LSF (x{:.2f})".format(hdr["LSFFLOOR"]))
    if res.get("sky_lines"):
        ax.plot([l[0] for l in res["sky_lines"]], [l[1] for l in res["sky_lines"]], "o", color="tab:purple", ms=3, label="sky lines")
    ax.set_xlim(axes[0].get_xlim())
    ax.set_ylabel("FWHM [A]")
    ax.set_xlabel("vacuum wavelength [A]")
    ax.legend(fontsize=7)
    fig.savefig(str(path))
    plt.close(fig)


def run_stage(ctx):
    cfg = ctx.cfg
    slit = cfg.slit.to_dict() if hasattr(cfg.slit, "to_dict") else dict(cfg.slit)
    spec = read(slit)
    res = prepare(spec, slit, float(cfg.z), float(cfg.target.ra), float(cfg.target.dec))
    if spec.get("sky") is not None:
        res["sky_lines"] = sky_lines(res["wave"], spec["sky"])
    write_fits(ctx.product("spectrum"), res, cfg, slit, spec["header"])
    plot(ctx.product("slit_plot"), res, cfg, slit)
    hdr = dict((k, v) for k, v, _ in res["keys"])
    ctx.log.info("%s %s (%s): %d of %d pixels used, %.0f-%.0f A; heliocentric %s; noise x%.2f, sky frac %.3f; "
                 "LSF %s (%s, %d sky lines)", slit.get("instrument"), slit.get("mask"), slit.get("format"),
                 int(res["use"].sum()), res["wave"].size, hdr["TRUSTLO"], hdr["TRUSTHI"],
                 "{:+.1f} km/s".format(hdr["HELIOVEL"]) if hdr["HELIOCOR"] else "not applied",
                 hdr["NOISEFAC"], hdr["SKYFRAC"], hdr["LSFMEAS"], hdr["LSFSRC"], hdr["LSFNLINE"])
    return {"source": "slit", "instrument": slit.get("instrument"), "mask": slit.get("mask"), "format": slit.get("format"),
            "n_used": int(res["use"].sum()), "heliocentric_kms": hdr["HELIOVEL"] if hdr["HELIOCOR"] else None,
            "noise_factor": hdr["NOISEFAC"], "sky_frac": hdr["SKYFRAC"], "lsf_measured": hdr["LSFMEAS"],
            "lsf_source": hdr["LSFSRC"], "sky_medium": hdr["SKYMED"]}
