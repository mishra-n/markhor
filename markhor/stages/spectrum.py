"""spectrum: the target's MUSE spectrum, local background subtracted, with empirical errors.

Sums the cube over the target's SExtractor segment on the MUSE grid (or a circle), and
subtracts the mean spectrum of the background spaxels scaled to the number of galaxy
spaxels. The background region is ``spectrum.background`` (masked: HUDF style, every
segment grown by bkg_gap_arcsec and white-light continuum sources excluded; ring: the
legacy annulus) and the errors ``spectrum.errors`` (empirical: calibrated on copies of the
aperture on empty sky; propagated; legacy) -- see markhor.extract. Writes spectrum_1d.fits,
noise.npz (empirical errors) and the two diagnostics of the pre-markhor
spectrometry/contamination.py.

With ``muse.valid_spaxels: stat`` the spaxels without usable data (``extract.valid_spaxels``:
off the exposure footprint, STAT = 0) are dropped from the galaxy aperture -- a warning,
and an error above MAX_GAL_INVALID_FRAC of it -- and from the clean annulus; the counts
are NGALBAD / NANNBAD. ``stat_edge`` (a target on the cube's edge) drops them without the
limit, and also every galaxy spaxel that lacks data on more than MAX_PARTIAL_FRAC of the
wavelengths the aperture covers (``extract.aperture_coverage``): at the edge the footprint
moves with wavelength, so a spaxel valid on most sampled planes can miss hundreds, where
the sum would turn NaN. Leaving it out at every wavelength keeps one aperture at all of
them. Those count in NGALBAD and, of it, NGALPART. ``none`` is the pre-markhor behaviour:
every spaxel counts.

Guards:
- ``bkg_fraction_at_lines`` is sum(BKG) / sum(FLUX + BKG) within 3 LSF sigmas of the strong
  lines the spectrum covers (extract.GUARD_LINES), i.e. the share of the raw galaxy sum at
  the lines that the annulus background removed. Above BKG_FRACTION_WARN the line fluxes
  lean on the background estimate (e.g. a nearby QSO) and a warning is logged.
- NaN: FLUX or ERR non-finite on the wavelengths the aperture covers (a galaxy spaxel with
  finite DATA, so not the AO notch). A run of NAN_RUN_WARN pixels or more is a warning;
  more than MAX_NAN_FRAC of those wavelengths stops the stage, rather than writing a
  spectrum that bagpipes and linefit would cut short without a word.
"""

import time
import warnings

import numpy as np
from astropy.io import fits

from markhor import extract
from markhor.cosmo import arcsec_per_kpc
from markhor.imaging import (corrected_wcs, load_offsets, reproject_segmap, target_segmap)

# Largest fraction of the galaxy aperture that may be dropped as invalid spaxels.
MAX_GAL_INVALID_FRAC = 0.10
# stat_edge: a galaxy spaxel without data on more than this share of the wavelengths the
# aperture covers is left out at every wavelength. The MUSEQuBES edge spaxels miss 1.3-52%;
# sporadic holes inside the footprint miss < 0.3% (2026-10-13).
MAX_PARTIAL_FRAC = 0.005
# NaN guard: the stage fails when more than this share of the wavelengths the aperture covers
# is NaN in FLUX or ERR, and warns on a NaN run of NAN_RUN_WARN pixels or more.
MAX_NAN_FRAC = 0.05
NAN_RUN_WARN = 10
# |bkg_fraction_at_lines| (combined or of any one line) above which the stage warns, when
# the config has no spectrum.bkg_fraction_warn.
BKG_FRACTION_WARN = 0.25
# Half width of the line windows of the guard, in LSF sigmas.
BKG_FRACTION_NSIGMA = 3.0
# The option whose module (markhor.qsosub) is outside the core package (markhor.optional).
QSO_NMF_OPTION = "spectrum.qso_subtraction.method: nmf"


def run(ctx):
    cfg = ctx.cfg
    sp = cfg.spectrum
    z = cfg.z
    t0 = time.time()
    from markhor.registry import spectrum_source
    if spectrum_source(cfg) == "slit":
        from markhor import slitspec
        return slitspec.run_stage(ctx)
    if sp.extraction == "fwdmodel":
        from markhor import optional
        fwdmodel = optional.require("markhor.fwdmodel", "spectrum.extraction: fwdmodel")
        return fwdmodel.run_stage(ctx)

    info = extract.CubeInfo(cfg.muse.cube)
    medium = cfg.muse.wave_medium
    if info.header_medium and info.header_medium != medium:
        ctx.log.info("cube CTYPE3 says %s wavelengths; using muse.wave_medium = %s (the field's "
                     "sky-line measurement)", info.header_medium, medium)
    ny, nx = info.spatial_shape
    ctx.log.info("cube %s: %d x %d spaxels x %d wavelengths, unit %s",
                 info.path, nx, ny, info.shape[0], info.bunit)

    mode = extract.valid_spaxels_mode(cfg)
    valid = None
    if mode in extract.STAT_MODES:
        valid = extract.valid_spaxels(info, log=ctx.log)

    wcs, offset = _muse_wcs(ctx, info.wcs)
    ra, dec = float(cfg.target.ra), float(cfg.target.dec)

    ap_offsets = None
    if cfg.segmap.aperture_arcsec is not None and cfg.segmap.aperture_frame == "muse":
        ap_offsets = {"muse": tuple(offset)} if offset else load_offsets(ctx.require("astrometry", "offsets"))
    try:
        seg_data, seg_wcs, seg_id = target_segmap(cfg, ap_offsets)
    except ValueError:
        if sp.extraction == "segmap":
            raise
        from markhor.imaging import load_segmap
        seg_data, seg_wcs = load_segmap(cfg.segmap.file)
        seg_id = 0
        ctx.log.warning("target is on segmentation background; SEGID = 0")
    if cfg.segmap.aperture_arcsec is not None:
        ctx.log.info("no SExtractor segment: a %.2f\" circle at the target is segment %d",
                     float(cfg.segmap.aperture_arcsec), seg_id)
    seg_on_muse = reproject_segmap(seg_data, seg_wcs, wcs, (ny, nx))
    del seg_data

    cx, cy = extract.sky_to_pixel(wcs, ra, dec)
    pix = extract.pixel_scale_arcsec(wcs)
    as_per_kpc = arcsec_per_kpc(ctx.cosmo, z)
    r_in_kpc, r_out_kpc = [float(r) for r in sp.annulus_kpc]
    r_in, r_out = r_in_kpc * as_per_kpc, r_out_kpc * as_per_kpc
    ctx.log.info("cosmology %s: %.4f arcsec/kpc; annulus %.1f-%.1f kpc = %.2f-%.2f arcsec",
                 cfg.cosmology, as_per_kpc, r_in_kpc, r_out_kpc, r_in, r_out)

    centre_id = _centre_segment(seg_on_muse, cx, cy)
    aperture_as = None
    if sp.extraction == "segmap":
        galaxy = seg_on_muse == seg_id
        if centre_id != seg_id:
            ctx.log.warning("segment on the MUSE grid at the target is %s, not %d",
                            centre_id, seg_id)
    else:
        aperture_as = float(sp.aperture_kpc) * as_per_kpc
        galaxy = extract.circle_aperture_mask(wcs, (ny, nx), ra, dec, aperture_as)
        ctx.log.info("circular aperture %.2f kpc = %.2f arcsec", float(sp.aperture_kpc), aperture_as)
    bkg_mode = str(sp.get("background", "ring"))
    err_mode = str(sp.get("errors", "legacy"))
    qso_rec = _qso_subtraction(ctx, info, wcs, galaxy, cx, cy, pix, seg_on_muse)
    if info.model is not None:
        # the quasar core is invalid after the subtraction (NaN on read)
        core = np.zeros((ny, nx), dtype=bool)
        core[info.model.ys[info.model.core], info.model.xs[info.model.core]] = True
        valid = ~core if valid is None else (valid & ~core)
    n_gal_invalid = n_ann_invalid = n_gal_partial = None
    if valid is not None:
        galaxy, n_gal_invalid = _drop_invalid_galaxy(ctx, galaxy, valid, edge_ok=(mode == "stat_edge"))
    if mode == "stat_edge":
        galaxy, n_gal_partial = _drop_partly_covered(ctx, info, galaxy, n_gal_invalid)
        n_gal_invalid += n_gal_partial
    segments = (seg_on_muse != 0) | galaxy
    sources = None
    if bkg_mode == "ring":
        annulus = extract.annulus_mask((ny, nx), cx, cy, pix, r_in, r_out)
        clean = annulus & (seg_on_muse == 0)
        if valid is not None:
            n_ann_invalid = int(np.count_nonzero(clean & ~valid))
            clean = clean & valid
        bkg_radius = r_out
    else:
        gap_pix = float(sp.bkg_gap_arcsec) / pix
        sources = extract.continuum_sources(extract.continuum_image(info), valid)
        exclude = extract.grown_mask(segments, gap_pix) | sources
        clean, bkg_radius = extract.background_mask(
            exclude, cx, cy, pix, float(sp.bkg_radius_arcsec), valid, int(sp.bkg_min_spaxels),
            float(sp.bkg_max_radius_arcsec))
        annulus = extract.annulus_mask((ny, nx), cx, cy, pix, 0.0, bkg_radius)
        r_in, r_out, r_in_kpc, r_out_kpc = 0.0, bkg_radius, 0.0, bkg_radius / as_per_kpc
        if valid is not None:
            n_ann_invalid = int(np.count_nonzero(annulus & ~valid))
        if clean.sum() < int(sp.bkg_min_spaxels):
            ctx.log.warning("only %d background spaxels within %.1f\" (bkg_min_spaxels %d)",
                            clean.sum(), bkg_radius, int(sp.bkg_min_spaxels))
        ctx.log.info("background (masked): segments grown by %.2f\", %d white-light source "
                     "spaxels excluded, radius %.1f\"", float(sp.bkg_gap_arcsec),
                     int(sources.sum()), bkg_radius)
    ctx.log.info("galaxy: %d spaxels (%s, segment %d); background: %d spaxels (%s)%s",
                 galaxy.sum(), sp.extraction, seg_id, clean.sum(), bkg_mode,
                 "" if valid is None else "; invalid spaxels dropped: {} galaxy, {} background "
                 "region".format(n_gal_invalid, n_ann_invalid))

    margin = int(max(r_out, 1.0) * 2.5 / pix)     # contamination.py:261, the mask-figure crop
    cyi = int(round(cy))
    t1 = time.time()
    res = extract.extract_spectrum(info, galaxy, clean, subtract=bool(sp.subtract_contamination),
                                   extra_rows=range(cyi - margin, cyi + margin), log=ctx.log,
                                   errors="legacy" if err_mode == "legacy" else "propagated")
    ctx.log.info("read the cube in %.1f s", time.time() - t1)
    noise = _apply_errors(ctx, res, err_mode, info, galaxy, segments, sources, valid, cx, cy, pix)
    nan_frac, nan_runs = _nan_guard(ctx, res)
    bkg_frac, bkg_frac_lines = _bkg_fraction_guard(ctx, res)

    meta = {
        "medium": medium, "z": z, "seg_id": seg_id, "n_annulus": int(annulus.sum()),
        "r_in_kpc": r_in_kpc, "r_out_kpc": r_out_kpc, "aperture_as": aperture_as,
        "offset": offset, "valid_mode": mode, "n_gal_invalid": n_gal_invalid,
        "n_gal_partial": n_gal_partial,
        "n_ann_invalid": n_ann_invalid, "bkg_mode": bkg_mode, "bkg_radius": bkg_radius,
        "bkg_gap": float(sp.get("bkg_gap_arcsec") or 0.0) if bkg_mode == "masked" else 0.0,
        "err_mode": res["err_method"], "n_random": noise.get("n_apertures", 0),
    }
    _write_fits(ctx.product("spectrum"), res, cfg, info, meta)
    if qso_rec is not None:
        from markhor import optional
        qsosub = optional.require("markhor.qsosub", QSO_NMF_OPTION)
        qso_rec = qsosub.finish(ctx, info, qso_rec, galaxy, res["flux"], res["wave"])
        _qso_header(ctx.product("spectrum"), qso_rec)

    _plot_spectra(ctx.product("plot"), res, r_in_kpc, r_out_kpc)
    if noise.get("f") is not None:
        np.savez(str(ctx.product("noise")), wave=res["wave"], f=noise["f"], f_raw=noise["f_raw"],
                 nmad=noise["nmad"], sig_stat=noise["sig_stat"], percentiles=noise["percentiles"],
                 percentile_levels=np.array([2.5, 16, 50, 84, 97.5]), tail_frac=noise["tail_frac"],
                 sky=noise["sky"], n_apertures=np.int64(noise["n_apertures"]),
                 n_gal=np.int64(res["n_gal"]))
    if sp.extraction == "segmap":
        yx = np.where(galaxy)
        r_fig = np.sqrt(np.mean((yx[0] - cy) ** 2 + (yx[1] - cx) ** 2)) * pix
    else:
        r_fig = aperture_as
    white = res["white"] if valid is None else np.where(valid, res["white"], np.nan)
    _plot_masks(ctx.product("masks_plot"), white, seg_on_muse, seg_id, galaxy, annulus,
                clean, cx, cy, pix, r_fig, r_in, r_out, r_fig / as_per_kpc, r_in_kpc,
                r_out_kpc, sp.extraction)

    good = np.isfinite(res["flux"]) & np.isfinite(res["err"]) & (res["err"] > 0)
    snr = res["flux"][good] / res["err"][good]
    summary = {
        "extraction": sp.extraction,
        "segment_id": seg_id,
        "n_gal_spaxels": res["n_gal"],
        "n_annulus_spaxels": int(annulus.sum()),
        "n_clean_annulus_spaxels": res["n_clean"],
        "valid_spaxels": mode,
        "n_gal_invalid": n_gal_invalid,
        "n_gal_partial": n_gal_partial,
        "n_annulus_invalid": n_ann_invalid,
        "n_cube_invalid_spaxels": None if valid is None else int(np.count_nonzero(~valid)),
        "contamination_subtracted": res["subtracted"],
        "annulus_kpc": [r_in_kpc, r_out_kpc],
        "annulus_arcsec": [round(r_in, 4), round(r_out, 4)],
        "aperture_arcsec": aperture_as,
        "cosmology": cfg.cosmology,
        "muse_offset_arcsec": offset,
        "wave_range": [float(res["wave"][0]), float(res["wave"][-1])],
        "n_valid_pixels": int(good.sum()),
        "nan_frac": nan_frac,
        "nan_runs": nan_runs,
        "median_snr_per_pixel": float(np.median(snr)) if snr.size else None,
        "median_err_bg_over_err_muse": _median_ratio(res["err_bg"], res["err_muse"]),
        "background": bkg_mode,
        "bkg_radius_arcsec": round(float(bkg_radius), 3),
        "n_bkg_spaxels": res["n_clean"],
        "errors": res["err_method"],
        "n_empty_apertures": noise.get("n_apertures", 0),
        "median_noise_factor": _median(res["noise_factor"]),
        "median_err_over_err_prop": _median_ratio(res["err"], res["err_prop"]),
        "empty_aperture_tail_frac": (_median(noise["tail_frac"]) if noise.get("f") is not None
                                     else None),
        "bkg_fraction_at_lines": bkg_frac,
        "bkg_fraction_by_line": bkg_frac_lines,
        "seconds": round(time.time() - t0, 1),
    }
    if qso_rec is not None:
        summary["qso_subtraction"] = qso_rec
    ctx.log.info("wrote %s (%d valid pixels, median S/N %.2f per pixel)",
                 ctx.product("spectrum"), good.sum(), summary["median_snr_per_pixel"] or np.nan)
    return summary


def _qso_subtraction(ctx, info, wcs, galaxy, cx, cy, pix, seg_on_muse=None):
    """spectrum.qso_subtraction (markhor.qsosub): the quasar model of the spaxels this
    extraction can read -- the aperture and the background region around it -- set as
    ``info.model``. Returns the record (None when the method is none)."""
    qs = ctx.cfg.spectrum.get("qso_subtraction")
    if qs is None or str(qs.method or "none") == "none":
        return None            # what qsosub.prepare returns for it, without needing the module
    from markhor import optional
    qsosub = optional.require("markhor.qsosub", QSO_NMF_OPTION)
    ny, nx = info.spatial_shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    rr = np.hypot(xx - cx, yy - cy) * pix
    extent = float(rr[galaxy].max()) if galaxy.any() else 0.0
    region = rr <= extent + float(ctx.cfg.spectrum.bkg_max_radius_arcsec) + 1.0
    return qsosub.prepare(ctx, info, wcs, region, galaxy_mask=galaxy,
                          exclude_mask=qsosub.other_sources(seg_on_muse, galaxy, info, ctx, wcs))


def _qso_header(path, rec):
    if not rec or not rec.get("applied"):
        return
    with fits.open(str(path), mode="update") as hdul:
        for h in (hdul[0].header, hdul["SPECTRUM"].header):
            h["QSOSUB"] = ("nmf", "quasar light subtracted (markhor.qsosub, Helton+21)")
            h["QSOSEP"] = (round(rec["qso_sep_arcsec"], 3), "target - quasar separation [arcsec]")
            if rec.get("qso_frac_continuum") is not None:
                h["QSOFRAC"] = (round(rec["qso_frac_continuum"], 4), "quasar share removed, 6000-8500 A")


def _muse_wcs(ctx, wcs):
    """The MUSE WCS, shifted by the measured MUSE offset if spectrum.apply_astrometry."""
    if not ctx.cfg.spectrum.apply_astrometry:
        return wcs, None
    offsets = load_offsets(ctx.require("astrometry", "offsets"))
    if "muse" not in offsets:
        raise RuntimeError("spectrum.apply_astrometry is true but astrometry/offsets.json has "
                           "no MUSE offset (astrometry.include_muse: true measures it)")
    dra, ddec = offsets["muse"]
    ctx.log.info("applying the MUSE astrometric offset dRA cos(dec) = %.3f\", dDec = %.3f\"",
                 dra, ddec)
    out = corrected_wcs(wcs, dra, ddec)
    # corrected_wcs edits crval element-wise, which wcslib ignores until the next wcsset
    out.wcs.set()
    return out, [dra, ddec]


def _centre_segment(seg_on_muse, cx, cy):
    ix, iy = int(round(cx)), int(round(cy))
    ny, nx = seg_on_muse.shape
    if 0 <= ix < nx and 0 <= iy < ny:
        return int(seg_on_muse[iy, ix])
    return None


def _drop_invalid_galaxy(ctx, galaxy, valid, edge_ok=False):
    """(galaxy & valid, number dropped). Warns on any dropped spaxel and raises when more
    than MAX_GAL_INVALID_FRAC of the aperture is invalid, unless ``edge_ok``
    (muse.valid_spaxels: stat_edge, for a target known to straddle the cube's edge)."""
    n_total = int(np.count_nonzero(galaxy))
    n_bad = int(np.count_nonzero(galaxy & ~valid))
    if n_bad:
        frac = n_bad / float(n_total)
        msg = ("{} of the {} galaxy-aperture spaxels ({:.1%}) hold no valid data (STAT = 0 or "
               "non-finite: off the exposure footprint)".format(n_bad, n_total, frac))
        if frac > MAX_GAL_INVALID_FRAC and not edge_ok:
            raise RuntimeError(msg + "; that is more than {:.0%} of the aperture. Is the target "
                               "at the edge of the cube? (muse.valid_spaxels: none keeps every "
                               "spaxel)".format(MAX_GAL_INVALID_FRAC))
        ctx.log.warning("%s; they are left out of the sum", msg)
    return galaxy & valid, n_bad


def _drop_partly_covered(ctx, info, galaxy, n_off=0):
    """(galaxy without its partly covered spaxels, number dropped), for muse.valid_spaxels:
    stat_edge. A spaxel that lacks data on more than MAX_PARTIAL_FRAC of the wavelengths the
    aperture covers (extract.aperture_coverage) is left out at every wavelength; ``n_off``,
    the spaxels already dropped as off the footprint, only enters the log."""
    cov = extract.aperture_coverage(info, galaxy)
    frac = cov["missing"] / float(max(cov["n_covered"], 1))
    partial = galaxy & (frac > MAX_PARTIAL_FRAC)
    n = int(np.count_nonzero(partial))
    n_gal = int(np.count_nonzero(galaxy))
    if n:
        off, total = n + int(n_off or 0), n_gal + int(n_off or 0)
        ctx.log.warning("%d of the %d galaxy-aperture spaxels left lack data on %.1f-%.1f%% of the "
                        "%d wavelengths the aperture covers (more than %.1f%%: the footprint edge "
                        "moves with wavelength); they are left out at every wavelength. Off the "
                        "cube or partly covered: %d of %d spaxels (%.1f%%)", n, n_gal,
                        100 * frac[partial].min(), 100 * frac[partial].max(), cov["n_covered"],
                        100 * MAX_PARTIAL_FRAC, off, total, 100.0 * off / total)
    else:
        ctx.log.info("aperture coverage: each of the %d galaxy spaxels has data on all but at most "
                     "%.2f%% of the %d wavelengths the aperture covers", n_gal,
                     100 * frac[galaxy].max() if n_gal else 0.0, cov["n_covered"])
    return galaxy & ~partial, n


def _nan_guard(ctx, res):
    """(NaN fraction, [[lo, hi, n pixels] of the runs of NAN_RUN_WARN or more]): FLUX or ERR
    non-finite on the wavelengths the aperture covers (a galaxy spaxel with finite DATA, so
    not the AO notch). Warns on such a run; fails above MAX_NAN_FRAC."""
    covered = res["n_gal_finite"] > 0
    bad = covered & ~(np.isfinite(res["flux"]) & np.isfinite(res["err"]))
    n_cov, n_bad = int(np.count_nonzero(covered)), int(np.count_nonzero(bad))
    frac = n_bad / float(n_cov) if n_cov else 0.0
    runs = [[lo, hi, n] for lo, hi, n in extract.nan_runs(res["wave"], bad) if n >= NAN_RUN_WARN]
    msg = "{} of the {} wavelengths the aperture covers ({:.1%}) are NaN in FLUX or ERR{}".format(
        n_bad, n_cov, frac, "; runs of {}+ pixels: {}".format(NAN_RUN_WARN, ", ".join(
            "{:.0f}-{:.0f} A".format(lo, hi) for lo, hi, _ in runs)) if runs else "")
    if frac > MAX_NAN_FRAC:
        raise RuntimeError(msg + ": more than {:.0%}. Galaxy spaxels lack data on part of the "
                           "range (a footprint edge that moves with wavelength?); muse.valid_spaxels: "
                           "stat_edge leaves partly covered spaxels out".format(MAX_NAN_FRAC))
    if runs:
        ctx.log.warning(msg)
    return round(frac, 6), runs


def _bkg_fraction_guard(ctx, res):
    """(combined, {line: fraction}) of extract.bkg_fraction_at_lines; NaN -> None. Warns
    when the combined fraction or that of any line exceeds spectrum.bkg_fraction_warn in size."""
    cfg = ctx.cfg
    warn_at = float(cfg.spectrum.get("bkg_fraction_warn", BKG_FRACTION_WARN))
    combined, per_line = extract.bkg_fraction_at_lines(
        res["wave"], res["flux"], res["bkg"], cfg.z, medium=cfg.muse.wave_medium,
        lsf=cfg.muse.lsf, nsigma=BKG_FRACTION_NSIGMA)

    def num(v):
        return None if v is None or not np.isfinite(v) else float(v)

    combined = num(combined)
    per_line = dict((k, num(v)) for k, v in per_line.items())
    if not per_line:
        ctx.log.info("bkg_fraction_at_lines: the spectrum covers none of %s",
                     ", ".join(extract.GUARD_LINES))
        return None, per_line
    text = ", ".join("{} {}".format(k, "n/a" if v is None else "{:.3f}".format(v))
                     for k, v in per_line.items())
    values = [v for v in [combined] + list(per_line.values()) if v is not None]
    if any(abs(v) > warn_at for v in values):
        ctx.log.warning("bkg_fraction_at_lines = %s (%s): the annulus background is more than "
                        "%.0f%% of the raw galaxy sum at the lines, so the line fluxes lean on "
                        "the background estimate", "n/a" if combined is None else
                        "{:.3f}".format(combined), text, 100 * warn_at)
    else:
        ctx.log.info("bkg_fraction_at_lines = %s (%s)", "n/a" if combined is None else
                     "{:.3f}".format(combined), text)
    return combined, per_line


def _apply_errors(ctx, res, err_mode, info, galaxy, segments, sources, valid, cx, cy, pix):
    """Set res["err"] for spectrum.errors; keeps the propagated error as res["err_prop"].

    empirical: f(lambda) x ERR_MUSE from extract.empty_aperture_noise; with too few copies,
    the propagated error with STAT rescaled by f1^2 = std_bg^2 / mean STAT_bg (smoothed).
    """
    sp = ctx.cfg.spectrum
    res["err_prop"] = res["err"].copy()
    res["noise_factor"] = np.ones(res["err"].shape)
    res["err_method"] = err_mode
    if err_mode != "empirical":
        return {}
    if sources is None:     # background: ring has no source mask yet
        sources = extract.continuum_sources(extract.continuum_image(info), valid)
    t1 = time.time()
    noise = extract.empty_aperture_noise(
        info, galaxy, segments, sources, valid, cx, cy, pix,
        gap_arcsec=float(sp.bkg_gap_arcsec), radius_arcsec=float(sp.bkg_radius_arcsec),
        max_radius_arcsec=float(sp.bkg_max_radius_arcsec), min_spaxels=int(sp.bkg_min_spaxels),
        box_arcsec=float(sp.noise_box_arcsec), avoid_arcsec=float(sp.noise_avoid_arcsec),
        min_apertures=int(sp.noise_min_apertures), smooth_pix=int(sp.noise_smooth_pix),
        subtract=bool(res["subtracted"]), log=ctx.log)
    if noise.get("f") is not None:
        res["noise_factor"] = noise["f"]
        res["err"] = noise["f"] * res["err_muse"]
        ctx.log.info("empirical errors: %d empty apertures, noise factor f median %.2f "
                     "(16-84%% over wavelength %.2f-%.2f); err / propagated err median %.2f; "
                     "%.1f s", noise["n_apertures"], np.median(noise["f"]),
                     np.percentile(noise["f"], 16), np.percentile(noise["f"], 84),
                     _median_ratio(res["err"], res["err_prop"]) or np.nan, time.time() - t1)
        return noise
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.sqrt(res["bkg_std"] ** 2 / res["stat_bg_mean"])
    f1[~np.isfinite(f1)] = np.nan
    f1 = extract._running_nanmedian(f1, int(sp.noise_smooth_pix))
    f1 = np.where(np.isfinite(f1), f1, np.nanmedian(f1) if np.isfinite(f1).any() else 1.0)
    res["noise_factor"] = f1
    res["err"] = np.sqrt((f1 * res["err_muse"]) ** 2 + res["err_bg"] ** 2)
    res["err_method"] = "empirical_fallback"
    ctx.log.warning("only %d empty apertures (< %d): errors = propagated with STAT rescaled by "
                    "the background spaxels' scatter (f1 median %.2f)", noise.get("n_apertures", 0),
                    int(sp.noise_min_apertures), float(np.median(f1)))
    return noise


def _median(a):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if a.size else None


def _median_ratio(a, b):
    ok = np.isfinite(a) & np.isfinite(b) & (b > 0)
    return float(np.median(a[ok] / b[ok])) if ok.any() else None


def _write_fits(path, res, cfg, info, meta):
    unit = extract.FLAM_STR
    cols = [fits.Column(name="WAVE", format="D", unit="Angstrom", array=res["wave"])]
    for name, key in (("FLUX", "flux"), ("ERR", "err"), ("ERR_MUSE", "err_muse"),
                      ("ERR_BG", "err_bg"), ("BKG", "bkg")):
        cols.append(fits.Column(name=name, format="D", unit=unit, array=res[key]))
    if res.get("err_method", "legacy") != "legacy":
        cols.append(fits.Column(name="ERR_PROP", format="D", unit=unit, array=res["err_prop"]))
        cols.append(fits.Column(name="NOISEFAC", format="D", array=res["noise_factor"]))
    table = fits.BinTableHDU.from_columns(cols, name="SPECTRUM")

    keys = [
        ("AIRORVAC", "air" if meta["medium"] == "air" else "vac", "wavelength medium of WAVE"),
        ("CALIBRAT", False, "spectrophotometric calibration applied"),
        ("Z", meta["z"], "systemic redshift (config)"),
        ("SEGID", meta["seg_id"], "target segment in the segmentation map"),
        ("NGALPIX", res["n_gal"], "spaxels summed"),
        ("NANNPIX", res["n_clean"], "clean annulus spaxels (seg == 0)"),
        ("NANNTOT", meta["n_annulus"], "annulus spaxels before source masking"),
        ("VALIDSPX", meta["valid_mode"], "muse.valid_spaxels: stat | stat_edge | none"),
    ]
    if meta["n_gal_invalid"] is not None:
        keys += [
            ("NGALBAD", meta["n_gal_invalid"], "galaxy spaxels dropped as invalid"),
            ("NANNBAD", meta["n_ann_invalid"], "clean-annulus spaxels dropped as invalid"),
        ]
    if meta.get("n_gal_partial") is not None:
        keys.append(("NGALPART", meta["n_gal_partial"], "of NGALBAD: partly covered (stat_edge)"))
    keys += [
        ("ANNIN_KPC", meta["r_in_kpc"], "annulus inner radius [kpc]"),
        ("ANNOUT_KPC", meta["r_out_kpc"], "annulus outer radius [kpc]"),
        ("CONTSUB", res["subtracted"], "local background subtracted"),
        ("BKGMETH", meta.get("bkg_mode", "ring"), "background region: masked | ring"),
        ("BKGGAP", meta.get("bkg_gap", 0.0), "segments grown by this [arcsec] (masked)"),
        ("BKGRAD", round(float(meta.get("bkg_radius", meta["r_out_kpc"])), 4),
         "background region radius [arcsec]"),
        ("NBKG", res["n_clean"], "background spaxels"),
        ("ERRMETH", meta.get("err_mode", "legacy"), "ERR: empirical | propagated | legacy"),
        ("NRAND", meta.get("n_random", 0), "empty apertures behind the empirical ERR"),
        ("COSMO", str(cfg.cosmology), "cosmology for kpc -> arcsec"),
        ("FLUXUNIT", unit, "unit of FLUX, ERR*, BKG"),
        ("EXTRACT", str(cfg.spectrum.extraction), "segmap | circle | fwdmodel"),
        ("APER_KPC", float(cfg.spectrum.aperture_kpc) if meta["aperture_as"] else 0.0,
         "circle radius [kpc]; 0 for segmap"),
        ("ASTROM", meta["offset"] is not None, "MUSE astrometric offset applied"),
        ("MUSEDRA", meta["offset"][0] if meta["offset"] else 0.0, "dRA cos(dec) removed [arcsec]"),
        ("MUSEDDEC", meta["offset"][1] if meta["offset"] else 0.0, "dDec removed [arcsec]"),
        ("RA", float(cfg.target.ra), "target RA [deg]"),
        ("DEC", float(cfg.target.dec), "target Dec [deg]"),
        ("TARGET", str(cfg.name), ""),
        ("CUBEUNIT", info.bunit[:68], "BUNIT of the cube"),
    ]
    primary = fits.PrimaryHDU()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fits.verify.VerifyWarning)   # HIERARCH for >8 chars
        for hdr in (primary.header, table.header):
            for key, value, comment in keys:
                hdr[key] = (value, comment)
        table.header["COMMENT"] = "Uncalibrated observed-frame spectrum (markhor spectrum stage)"
        fits.HDUList([primary, table]).writeto(str(path), overwrite=True)


def _plot_spectra(path, res, r_in_kpc, r_out_kpc):
    """Port of contamination.py _save_contamination_figure."""
    import matplotlib.pyplot as plt

    wave, n = res["wave"], res["n_gal"]
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True, gridspec_kw={"hspace": 0.08})
    axes[0].plot(wave, res["bkg_mean"], color="steelblue", lw=0.5)
    axes[0].set_ylabel("mean annulus spectrum per\nspaxel [erg/s/cm$^2$/\u00c5]")
    axes[0].set_title("Local contamination: {:g}-{:g} kpc annulus, {} clean spaxels{}".format(
        r_in_kpc, r_out_kpc, res["n_clean"], "" if res["subtracted"] else " (NOT subtracted)"))
    axes[1].plot(wave, n * res["bkg_mean"], color="tab:red", lw=0.5, alpha=0.6)
    axes[1].set_ylabel("background x {} spaxels\n[erg/s/cm$^2$/Å]".format(n))
    axes[2].plot(wave, res["flux_raw"], color="k", lw=0.5, alpha=0.4, label="before")
    axes[2].plot(wave, res["flux"], color="tab:red", lw=0.5, alpha=0.6, label="after")
    axes[2].set_xlabel("wavelength [Å]")
    axes[2].set_ylabel("galaxy flux (sum)\n[erg/s/cm$^2$/Å]")
    axes[2].legend(loc="upper right")
    for ax in axes:
        ax.axhline(0, color="gray", lw=0.5, ls="--")
        ax.grid(alpha=0.3)
    fig.savefig(str(path))
    plt.close(fig)


def _plot_masks(path, white, seg, seg_id, galaxy, annulus, clean, cx, cy, pix, r_as, inner_as,
                outer_as, r_kpc, inner_kpc, outer_kpc, extraction):
    """Port of contamination.py _save_mask_figure (2x2 panels of the spaxel masks)."""
    import matplotlib.pyplot as plt
    from astropy.visualization import ZScaleInterval
    from matplotlib.patches import Circle, Patch

    margin = int(outer_as * 2.5 / pix)
    cyi, cxi = int(round(cy)), int(round(cx))
    ny, nx = white.shape
    y0, y1 = max(0, cyi - margin), min(ny, cyi + margin)
    x0, x1 = max(0, cxi - margin), min(nx, cxi + margin)
    wl = white[y0:y1, x0:x1]
    sg, gal, ann, cln = (a[y0:y1, x0:x1] for a in (seg, galaxy, annulus, clean))
    src = sg != 0
    ccx, ccy = cx - x0, cy - y0
    finite = np.isfinite(wl)
    vmin, vmax = ZScaleInterval().get_limits(wl[finite]) if finite.any() else (0.0, 1.0)

    def overlay(*layers):
        img = np.zeros(wl.shape + (4,))
        for mask, rgba in layers:
            img[mask] = rgba
        return img

    others = src & (sg != seg_id)
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    for ax in axes.flat:
        ax.imshow(wl, origin="lower", cmap="gray_r", vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])

    ax = axes[0, 0]
    title = ("Galaxy aperture (segment {})".format(seg_id) if extraction == "segmap"
             else "Galaxy aperture (circle, {:.1f} kpc)".format(r_kpc))
    ax.set_title(title, fontsize=12)
    ax.imshow(overlay((gal, [1, 0.3, 0, 0.35])), origin="lower", interpolation="nearest")
    ax.plot(ccx, ccy, "+", color="orangered", ms=10, mew=1.5)

    ax = axes[0, 1]
    ax.set_title("Detected sources (segmentation map)", fontsize=12)
    ax.imshow(overlay((sg == seg_id, [0, 0.6, 1, 0.4]), (others, [1, 0.2, 0.2, 0.4])),
              origin="lower", interpolation="nearest")
    ax.plot(ccx, ccy, "+", color="cyan", ms=10, mew=1.5)
    ax.legend(handles=[Patch(facecolor=(0, 0.6, 1, 0.4), label="target segment"),
                       Patch(facecolor=(1, 0.2, 0.2, 0.4), label="other sources")],
              loc="upper right", fontsize=9, framealpha=0.8)

    ax = axes[1, 0]
    ax.set_title("Spectral background region ({} spaxels)".format(int(cln.sum())), fontsize=12)
    ax.imshow(overlay((ann & src, [1, 0.2, 0.2, 0.25]), (cln, [0.2, 0.8, 0.2, 0.45])),
              origin="lower", interpolation="nearest")
    for r in (inner_as, outer_as):
        ax.add_patch(Circle((ccx, ccy), r / pix, fill=False, ec="white", lw=1.2, ls="--"))
    ax.add_patch(Circle((ccx, ccy), r_as / pix, fill=False, ec="orangered", lw=1))
    ax.legend(handles=[Patch(facecolor=(0.2, 0.8, 0.2, 0.45), label="clean annulus (used)"),
                       Patch(facecolor=(1, 0.2, 0.2, 0.25), label="source-masked (excluded)")],
              loc="upper right", fontsize=9, framealpha=0.8)

    ax = axes[1, 1]
    bg = sg == 0
    ax.set_title("Photometric background region ({} spaxels, seg = 0)".format(int(bg.sum())),
                 fontsize=12)
    ax.imshow(overlay((bg, [0.3, 0.5, 1.0, 0.3]), (sg == seg_id, [1, 0.5, 0, 0.35]),
                      (others, [1, 0.2, 0.2, 0.35])), origin="lower", interpolation="nearest")
    ax.legend(handles=[Patch(facecolor=(0.3, 0.5, 1.0, 0.3), label="background (seg = 0)"),
                       Patch(facecolor=(1, 0.5, 0, 0.35), label="target"),
                       Patch(facecolor=(1, 0.2, 0.2, 0.35), label="other sources")],
              loc="upper right", fontsize=9, framealpha=0.8)

    fig.suptitle("Contamination masks | annulus {:g}-{:g} kpc | galaxy: {}".format(
        inner_kpc, outer_kpc, extraction), fontsize=13, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(str(path))
    plt.close(fig)
