"""The wavelength medium of a MUSE cube, measured from the night-sky lines in its variance.

CTYPE3 is not trusted: the CUBS cubes say AWAV, but their wavelength axis is vacuum. The
sky lines are the cube's own wavelength reference. Each line's centroid in the median STAT
spectrum of the central spaxels is compared with its air and its vacuum wavelength, both
moved to the frame the pipeline resampled to (``rvcorr``; MUSE default: barycentric, from
each exposure's DATE-OBS). The medium is the one whose median residual is near zero::

    vacuum cube:  resid_vac ~ 0.0 A,  resid_air ~ +1.5 (5577 A) ... +2.5 A (8900 A)

Kept importable under Python 3.7.
"""

import re
from collections import OrderedDict

import numpy as np

from markhor import lines as L

# Strong, isolated sky lines, air wavelengths [A] ([OI] 5577/6300/6364 and OH).
SKY_AIR = [5577.339, 6300.304, 6363.776, 7316.282, 7340.885, 7913.708, 8344.602, 8399.170,
           8430.174, 8827.096, 8885.850, 8919.600]
HALF_PLANES = 7          # planes read on each side of a line
CENTROID_HALF = 2        # centroid over the peak plane +- this many planes
BOX = 100                # central BOX x BOX spaxels (clipped to the cube)
MAX_RESID = 0.5          # [A] the chosen medium's |median residual| must be below this
MIN_SEPARATION = 1.0     # [A] ... and the other medium's at least this much larger
PARANAL = (-24.627, -70.404, 2648.0)   # lat, lon [deg], height [m] if ESO TEL GEO* is absent


class MediumError(ValueError):
    pass


def header_medium(header):
    """'air' (CTYPE3 AWAV), 'vacuum' (WAVE) or None -- what the header claims."""
    return {"AWAV": "air", "WAVE": "vacuum"}.get(str(header.get("CTYPE3", "")).strip().upper()[:4])


def rvcorr(primary):
    """The pipeline's ``rvcorr`` parameter (bary, helio, geo, none) or None if not recorded."""
    names = {}
    for k, v in primary.items():
        m = re.match(r"ESO PRO REC(\d+) PARAM(\d+) NAME$", str(k))
        if m and str(v).strip().lower() == "rvcorr":
            names[m.groups()] = True
    for rec, par in names:
        val = primary.get("ESO PRO REC{} PARAM{} VALUE".format(rec, par))
        if val is not None:
            return str(val).strip().lower()
    return None


def exposure_dates(primary):
    """DATE-OBS of every combined exposure (ESO DRS MUSE OFFSETn), else the header's DATE-OBS."""
    dates = [v for k, v in primary.items() if re.match(r"ESO DRS MUSE OFFSET\d+ DATE-OBS$", str(k))]
    if not dates and primary.get("DATE-OBS"):
        dates = [primary["DATE-OBS"]]
    return dates


def frame_velocity(primary, data_header=None):
    """(v [km/s], rvcorr) of the correction the pipeline applied to the wavelengths.

    The sky, at rest at the telescope, appears at lambda (1 + v/c) in the corrected cube.
    """
    kind = rvcorr(primary)
    if kind in (None, "none"):
        return 0.0, kind
    from astropy import units as u
    from astropy.coordinates import EarthLocation, SkyCoord
    from astropy.time import Time
    h = primary
    ra, dec = h.get("RA"), h.get("DEC")
    if (ra is None or dec is None) and data_header is not None:
        ra, dec = data_header.get("CRVAL1"), data_header.get("CRVAL2")
    dates = exposure_dates(h)
    if ra is None or dec is None or not dates:
        raise MediumError("rvcorr = {} but no RA/DEC or DATE-OBS to recompute it".format(kind))
    lat = h.get("ESO TEL GEOLAT", PARANAL[0])
    lon = h.get("ESO TEL GEOLON", PARANAL[1])
    height = h.get("ESO TEL GEOELEV", PARANAL[2])
    loc = EarthLocation(lat=float(lat) * u.deg, lon=float(lon) * u.deg, height=float(height) * u.m)
    coord = SkyCoord(float(ra) * u.deg, float(dec) * u.deg)
    astropy_kind = {"bary": "barycentric", "helio": "heliocentric"}.get(kind)
    if astropy_kind is None:
        raise MediumError("unknown rvcorr = {!r}".format(kind))
    v = [coord.radial_velocity_correction(astropy_kind, obstime=Time(d), location=loc).to(u.km / u.s).value
         for d in dates]
    return float(np.mean(v)), kind


def sky_centroids(stat_section, shape, wave, sky=SKY_AIR, box=BOX, offset=0.0):
    """{sky line (air): centroid [A] of the STAT peak near it} for lines inside ``wave``.

    ``shape`` is the cube's (n_wave, ny, nx) (an astropy section may not know it);
    ``offset`` [A] centres the search window (lines move by up to ~3 A between media).
    """
    nw, ny, nx = shape
    y0, y1 = max(ny // 2 - box // 2, 0), min(ny // 2 + box // 2, ny)
    x0, x1 = max(nx // 2 - box // 2, 0), min(nx // 2 + box // 2, nx)
    out = OrderedDict()
    for s in sky:
        k = int(np.argmin(np.abs(wave - (s + offset))))
        if k - HALF_PLANES < 0 or k + HALF_PLANES + 1 > nw:
            continue
        sub = np.asarray(stat_section[k - HALF_PLANES:k + HALF_PLANES + 1, y0:y1, x0:x1], dtype=float)
        sub[~np.isfinite(sub) | (sub <= 0)] = np.nan
        with np.errstate(all="ignore"):
            prof = np.nanmedian(sub.reshape(sub.shape[0], -1), axis=1)
        if not np.all(np.isfinite(prof)):
            continue                        # AO notch or blank planes
        w = wave[k - HALF_PLANES:k + HALF_PLANES + 1]
        p = prof - prof.min()
        j = int(np.argmax(p))
        if j < CENTROID_HALF or j > len(p) - 1 - CENTROID_HALF:
            continue                        # peak at the window edge: no clean line
        sl = slice(j - CENTROID_HALF, j + CENTROID_HALF + 1)
        out[s] = float(np.sum(w[sl] * p[sl]) / np.sum(p[sl]))
    return out


def measure(path, data_ext="DATA", stat_ext="STAT"):
    """The cube's wavelength medium from its sky lines.

    Returns an OrderedDict: medium, header_medium, resid_air, resid_vac (median residual
    [A]), scatter (of the chosen medium's residuals [A]), n_lines, v_frame [km/s], rvcorr.
    Raises MediumError when neither medium fits (see MAX_RESID, MIN_SEPARATION).
    """
    from astropy.io import fits
    from markhor.extract import wave_axis

    with fits.open(str(path), memmap=False) as hdul:
        primary = hdul[0].header
        dh = hdul[data_ext].header
        wave = wave_axis(dh)
        v, kind = frame_velocity(primary, dh)
        f = 1.0 + v / L.C_KMS
        sh = hdul[stat_ext].header
        shape = tuple(int(sh["NAXIS{}".format(k)]) for k in (3, 2, 1))
        cents = sky_centroids(hdul[stat_ext].section, shape, wave, offset=1.0)
    if len(cents) < 3:
        raise MediumError("{}: only {} sky lines measurable in STAT".format(path, len(cents)))
    air = np.array(list(cents.keys()))
    c = np.array(list(cents.values()))
    r_air = c - air * f
    r_vac = c - np.asarray(L.air_to_vac(air), dtype=float) * f
    ra, rv = float(np.median(r_air)), float(np.median(r_vac))
    medium, best, other = ("vacuum", rv, ra) if abs(rv) < abs(ra) else ("air", ra, rv)
    res = OrderedDict([
        ("medium", medium), ("header_medium", header_medium(dh)),
        ("resid_air", round(ra, 3)), ("resid_vac", round(rv, 3)),
        ("scatter", round(float(np.std(r_vac if medium == "vacuum" else r_air)), 3)),
        ("n_lines", int(len(cents))), ("v_frame", round(v, 2)), ("rvcorr", kind),
    ])
    if abs(best) > MAX_RESID or abs(other) - abs(best) < MIN_SEPARATION:
        raise MediumError("{}: sky lines fit neither medium clearly (median residual air {:+.2f} A, "
                          "vacuum {:+.2f} A, rvcorr {})".format(path, ra, rv, kind))
    return res


def describe(res):
    """One-line provenance for the field file."""
    claim = res["header_medium"]
    note = ""
    if claim and claim != res["medium"]:
        note = "; CTYPE3 says {}, which is wrong".format(claim)
    return "sky lines in STAT: median residual vacuum {:+.2f} A, air {:+.2f} A ({} lines, rvcorr {}){}".format(
        res["resid_vac"], res["resid_air"], res["n_lines"], res["rvcorr"], note)
