"""Shared image helpers: loading, astrometric WCS correction, segmentation reprojection.

Used by the astrometry, photometry, spectrum and figure stages so that every stage places
the SExtractor segment on a grid the same way.
"""

import json

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS


def load_image(path, hdu=None):
    """(data [float], header, WCS) of ``hdu`` (name or index) or the first 2-D HDU."""
    with fits.open(str(path)) as hdul:
        if hdu is not None:
            h = hdul[hdu]
            if h.data is None or h.data.ndim != 2:
                raise ValueError("{}[{}] is not a 2-D image".format(path, hdu))
        else:
            h = next((x for x in hdul if x.data is not None and x.data.ndim == 2), None)
            if h is None:
                raise ValueError("no 2-D image HDU in {}".format(path))
        data = np.array(h.data, dtype=float)
        header = h.header.copy()
    return data, header, WCS(header)


def corrected_wcs(wcs, dra_arcsec, ddec_arcsec):
    """Copy of ``wcs`` with CRVAL shifted to remove a (dRA cos dec, dDec) offset in arcsec.

    Same operation as the pre-markhor photometry/astrometry_offset_helper.get_corrected_wcs:
    the measured offset (band minus reference) is subtracted from CRVAL.
    """
    if not dra_arcsec and not ddec_arcsec:
        return wcs
    out = wcs.deepcopy()
    dec_rad = np.deg2rad(out.wcs.crval[1])
    crval = np.array(out.wcs.crval, dtype=float)
    crval[0] -= dra_arcsec / 3600.0 / np.cos(dec_rad)
    crval[1] -= ddec_arcsec / 3600.0
    # Assigning the attribute (not editing crval in place) and calling set() makes wcslib
    # recompute its cached celestial transform. An in-place edit, as in the pre-markhor
    # helper, is silently ignored by all_pix2world; it only took effect there because
    # Cutout2D later reassigns crpix, which triggers the recompute.
    out.wcs.crval = crval
    out.wcs.set()
    return out


def load_offsets(path):
    """{band: (dra_arcsec, ddec_arcsec)} from astrometry/offsets.json (plus 'muse' if measured)."""
    with open(str(path)) as fh:
        d = json.load(fh)
    out = {b: (float(v["dra_arcsec"]), float(v["ddec_arcsec"])) for b, v in d["offsets"].items()}
    if d.get("muse"):
        out["muse"] = (float(d["muse"]["dra_arcsec"]), float(d["muse"]["ddec_arcsec"]))
    return out


def reproject_segmap(seg_data, seg_wcs, target_wcs, shape):
    """Nearest-pixel reprojection of an integer segmentation map onto a target grid.

    Pixels that fall outside the segmentation map get 0. Same algorithm as the
    pre-markhor reproject_seg_to_image / contamination.py seg-on-MUSE lookup.
    """
    ny, nx = shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    ra, dec = target_wcs.all_pix2world(xx.ravel().astype(float), yy.ravel().astype(float), 0)
    sx, sy = seg_wcs.all_world2pix(ra, dec, 0)
    sxi = np.round(sx).astype(int)
    syi = np.round(sy).astype(int)
    seg_ny, seg_nx = seg_data.shape
    valid = (sxi >= 0) & (sxi < seg_nx) & (syi >= 0) & (syi < seg_ny)
    out = np.zeros(ny * nx, dtype=np.int32)
    out[valid] = seg_data[syi[valid], sxi[valid]]
    return out.reshape(ny, nx)


def segment_at(seg_data, seg_wcs, ra, dec):
    """Segment ID under (ra, dec) on the segmentation map's own grid."""
    sx, sy = seg_wcs.all_world2pix([ra], [dec], 0)
    x, y = int(round(float(sx[0]))), int(round(float(sy[0])))
    ny, nx = seg_data.shape
    if not (0 <= x < nx and 0 <= y < ny):
        raise ValueError("({}, {}) is outside the segmentation map".format(ra, dec))
    return int(seg_data[y, x])


def load_segmap(path):
    with fits.open(str(path)) as hdul:
        h = next(x for x in hdul if x.data is not None and x.data.ndim == 2)
        return np.asarray(h.data).astype(np.int32), WCS(h.header)


def paint_aperture(seg_data, seg_wcs, ra, dec, radius_arcsec):
    """Paint a circle of ``radius_arcsec`` at (ra, dec) into ``seg_data`` (in place) as a new
    segment; returns its id (one above the map's largest)."""
    from astropy.wcs.utils import proj_plane_pixel_scales
    sid = int(seg_data.max()) + 1
    x, y = seg_wcs.all_world2pix([ra], [dec], 0)
    x, y = float(x[0]), float(y[0])
    r = radius_arcsec / (float(np.mean(proj_plane_pixel_scales(seg_wcs.celestial))) * 3600.0)
    ny, nx = seg_data.shape
    x0, x1 = max(0, int(np.floor(x - r)) - 1), min(nx, int(np.ceil(x + r)) + 2)
    y0, y1 = max(0, int(np.floor(y - r)) - 1), min(ny, int(np.ceil(y + r)) + 2)
    if x0 >= x1 or y0 >= y1:
        raise ValueError("({}, {}) is outside the segmentation map".format(ra, dec))
    yy, xx = np.mgrid[y0:y1, x0:x1]
    inside = (xx - x) ** 2 + (yy - y) ** 2 <= r ** 2
    if not inside.any():
        raise ValueError("a {}\" aperture at ({}, {}) covers no segmentation pixel".format(radius_arcsec, ra, dec))
    seg_data[y0:y1, x0:x1][inside] = sid
    return sid


def aperture_centre(cfg, offsets=None):
    """(ra, dec) of the aperture on the segmentation map's reference frame.

    With ``segmap.aperture_frame: muse`` the target position was measured on the cube, whose WCS
    places objects at the reference position + the MUSE offset (offsets.json), so the offset is
    taken off. Without a MUSE offset the position is used as it is (and the caller warns).
    """
    ra, dec = float(cfg.target.ra), float(cfg.target.dec)
    if cfg.segmap.aperture_frame == "muse" and offsets and offsets.get("muse"):
        dra, ddec = offsets["muse"]
        ra -= dra / 3600.0 / np.cos(np.radians(dec))
        dec -= ddec / 3600.0
    return ra, dec


def target_segmap(cfg, offsets=None):
    """(seg_data, seg_wcs, seg_id) of the target.

    The SExtractor map and the target's segment; with ``segmap.aperture_arcsec`` the map gets
    a circle of that radius at the target (aperture_centre) painted in as a new segment
    (paint_aperture). ``offsets`` is load_offsets() of astrometry/offsets.json.
    """
    seg_data, seg_wcs = load_segmap(cfg.segmap.file)
    radius = cfg.segmap.aperture_arcsec
    if radius is None:
        return seg_data, seg_wcs, target_segment_id(cfg, seg_data, seg_wcs)
    ra, dec = aperture_centre(cfg, offsets)
    sid = paint_aperture(seg_data, seg_wcs, ra, dec, float(radius))
    return seg_data, seg_wcs, sid


def target_segment_id(cfg, seg_data=None, seg_wcs=None):
    """cfg.segmap.segment_id, or the segment under the target position."""
    if cfg.segmap.segment_id is not None:
        return int(cfg.segmap.segment_id)
    if seg_data is None:
        seg_data, seg_wcs = load_segmap(cfg.segmap.file)
    sid = segment_at(seg_data, seg_wcs, float(cfg.target.ra), float(cfg.target.dec))
    if sid == 0:
        raise ValueError("target position falls on segmentation background (0); "
                         "set segmap.segment_id explicitly")
    return sid
