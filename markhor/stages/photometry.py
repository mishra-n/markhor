"""photometry: the target's flux in every band, dereddened.

photometry.method segment: the SExtractor segment summed in every band. fwdmodel (and auto where
a reviewed hst_segmap exists): the ground bands fitted with the HST F814W templates of the target
and its neighbours through each band's PSF kernel, F814W the grown HST segment (markhor.imgfwd);
the segment photometry is kept alongside (seg_fnu_ujy). A band the forward model cannot measure
keeps its segment photometry, with fwd_flag set.

Writes phot_raw.csv (docs/products.md), phot_diagnostic.pdf (each band's cutout with the segment
that was summed and the background pixels) and, for the forward model, phot_fwdmodel.pdf (data,
model and residual per band; the SED).

Every band is measured twice over: as AB magnitudes (nan when the flux is <= 0) and as
signed flux densities in uJy on the same calibration (markhor.photometry.count_rate_to_fnu),
which keep a non-detection as flux +- error. Dereddening is mag - A_lambda, i.e. the flux
times 10^(0.4 A_lambda).
"""

import math
from collections import OrderedDict

import numpy as np

from markhor import optional
from markhor.cosmo import arcsec_per_kpc
from markhor.imaging import corrected_wcs, load_image, load_offsets, target_segmap
from markhor.photometry import (empty_aperture_correction, galactic_extinction, halo_null_test,
                                segment_photometry)

# The options whose modules are outside the core package (markhor.optional).
QSO_PSF_OPTION = "photometry.qso_subtraction.method: psf"
FWD_OPTION = "photometry.method: fwdmodel"

FLUX_COLUMNS = ["fnu_ujy", "fnu_ujy_err", "fnu_dered_ujy", "fnu_dered_ujy_err"]
# photometry.qso_subtraction: the quasar light the PSF model took out of the segment, its spread
# over PSF variants, the scatter and median of rotated copies of the segment (halo_null_test; the
# larger of the two enters fnu_ujy_err), the quasar light's fraction of the flux, and the flag
QSO_COLUMNS = ["qso_sep_arcsec", "qso_fnu_ujy", "qso_sys_ujy", "qso_null_n", "qso_null_median_ujy",
               "qso_null_std_ujy", "qso_null_sym_ujy", "qso_frac", "qso_note", "qso_flag"]
# photometry.empty_apertures: copies of the segment on empty sky (random, or rotated about the
# quasar), their number, median (subtracted from the flux) and scatter (the flux error)
EA_COLUMNS = ["ea_method", "ea_n", "ea_median_ujy", "ea_scatter_ujy", "ea_applied"]
# photometry.method fwdmodel: the method of the row; the segment photometry for comparison; the
# forward model's formal error, noise factor and empty copies, the quasar's systematic (rotated
# copies), its share of the target's footprint and free-amplitude diagnostic, the fit's chi2/dof,
# shift, number of templates, neighbour light on the target, PSF FWHM, kernel and segment growth;
# fwd_flag (bagpipes.drop_flagged_bands acts on it) and fwd_note. QSO_ and EA_COLUMNS stay empty on
# forward-model rows.
FWD_COLUMNS = ["method", "seg_fnu_ujy", "seg_fnu_ujy_err", "fwd_fnu_formal_err_ujy", "fwd_noise_factor",
               "fwd_n_copies", "fwd_copy_median_ujy", "fwd_qso_sys_ujy", "fwd_n_rot", "fwd_rot_median_ujy",
               "fwd_qso_frac", "fwd_qso_amp_free", "fwd_chi2n", "fwd_dx_arcsec", "fwd_dy_arcsec",
               "fwd_n_templates", "fwd_neigh_frac", "fwd_psf_fwhm", "fwd_kernel", "fwd_grow_arcsec",
               "fwd_note", "fwd_flag"]
FWD_TEXT = ("method", "fwd_kernel", "fwd_note", "fwd_flag")
COLUMNS = (["band", "label", "image", "segment_id", "npix", "bkg_per_pix", "flux", "flux_err",
            "mag_ab", "mag_ab_err", "a_lambda", "a_lambda_source", "mag_ab_dered",
            "mag_ab_dered_err"] + FLUX_COLUMNS + ["dra_arcsec", "ddec_arcsec", "note"] + QSO_COLUMNS
           + EA_COLUMNS + FWD_COLUMNS)
# A band's psf_stretch: psfsize (imgfwd.psf_stretch): the stretch w of the band PSF and the DR10 psfsize
# at the target and at the band PSF's stars (1, nan, nan on the other forward-model rows). Written,
# after COLUMNS, only by a forward-model target with such a band.
STRETCH_COLUMNS = ["fwd_psf_stretch", "fwd_psfsize_arcsec", "fwd_psfsize_ref_arcsec"]


def deredden_flux(fnu, fnu_err, a_lambda):
    """(f, err) x 10^(0.4 A_lambda): the flux with Galactic extinction removed (mag - A)."""
    k = 10.0 ** (0.4 * float(a_lambda))
    return fnu * k, fnu_err * k


def phot_row(band, res, seg_id, a_lambda, a_source, dra, ddec, qso=None, ea=None, fwd=None):
    """One phot_raw.csv row from a segment_photometry result (``qso``: the QSO_COLUMNS; ``ea``:
    the record of photometry.empty_aperture_correction; ``fwd``: the FWD_COLUMNS of a
    forward-model row, ``res`` then holding its flux -- fwd_result)."""
    fnu_dered, fnu_dered_err = deredden_flux(res["fnu_ujy"], res["fnu_ujy_err"], a_lambda)
    qso = qso or {}
    fwd = fwd or {"method": "segment", "seg_fnu_ujy": res["fnu_ujy"], "seg_fnu_ujy_err": res["fnu_ujy_err"]}
    if ea:
        f = res["fnu_per_cr"]
        ea_vals = [ea["method"], ea["n"], ea["median"] * f, ea["scatter"] * f, bool(ea["applied"])]
    else:
        ea_vals = ["", 0, np.nan, np.nan, False]
    return OrderedDict([
        ("band", band.key), ("label", band.label), ("image", band.image),
        ("segment_id", seg_id), ("npix", res["npix"]), ("bkg_per_pix", res["bkg_per_pix"]),
        ("flux", res["flux"]), ("flux_err", res["flux_err"]),
        ("mag_ab", res["mag_ab"]), ("mag_ab_err", res["mag_ab_err"]),
        ("a_lambda", a_lambda), ("a_lambda_source", a_source),
        ("mag_ab_dered", res["mag_ab"] - a_lambda), ("mag_ab_dered_err", res["mag_ab_err"]),
        ("fnu_ujy", res["fnu_ujy"]), ("fnu_ujy_err", res["fnu_ujy_err"]),
        ("fnu_dered_ujy", fnu_dered), ("fnu_dered_ujy_err", fnu_dered_err),
        ("dra_arcsec", dra), ("ddec_arcsec", ddec), ("note", res["note"]),
    ] + [(c, qso.get(c, "" if c in ("qso_flag", "qso_note") else np.nan)) for c in QSO_COLUMNS]
        + list(zip(EA_COLUMNS, ea_vals))
        + [(c, fwd.get(c, "" if c in FWD_TEXT else np.nan)) for c in FWD_COLUMNS + STRETCH_COLUMNS])


def fwd_result(res, r, band, header):
    """A copy of the segment_photometry result ``res`` with the forward model's flux (imgfwd
    measure_band / measure_hst record ``r``, count rates) in its place."""
    from markhor.photometry import ab_mag
    out = dict(res)
    k = res["fnu_per_cr"]
    out["flux"], out["flux_err"] = float(r["cr"]), float(r["cr_err"])
    out["mag_ab"], note = ab_mag(out["flux"], header, band.mag_method, band.zp)
    out["mag_ab_err"] = 2.5 / math.log(10.0) * out["flux_err"] / out["flux"] if out["flux"] > 0 else np.nan
    out["fnu_ujy"], out["fnu_ujy_err"] = out["flux"] * k, out["flux_err"] * k
    out["npix"] = int(r["npix"])
    out["bkg_per_pix"] = float(r.get("bkg_per_pix", res["bkg_per_pix"]))
    out["note"] = "forward model; " + note
    return out


def fwd_columns(r, res_seg, fnu_per_cr, opts):
    """The FWD_COLUMNS of a forward-model row (``r``: the imgfwd record; ``res_seg``: the segment
    result kept for comparison)."""
    k = fnu_per_cr
    fit = r.get("fit")
    row = {"method": "fwdmodel", "seg_fnu_ujy": res_seg["fnu_ujy"], "seg_fnu_ujy_err": res_seg["fnu_ujy_err"],
           "fwd_n_copies": int(r["n_copies"]), "fwd_copy_median_ujy": r["copy_median"] * k,
           "fwd_grow_arcsec": float(opts["grow_arcsec"]), "fwd_note": "; ".join(r.get("notes", [])),
           "fwd_flag": "; ".join(r.get("flags", []))}
    if fit is not None:
        row.update({"fwd_fnu_formal_err_ujy": r["cr_err_formal"] * k, "fwd_noise_factor": r["noise_factor"],
                    "fwd_qso_sys_ujy": r["qso_sys"] * k, "fwd_n_rot": r["n_rot"],
                    "fwd_rot_median_ujy": r["rot_median"] * k, "fwd_qso_frac": r["qso_frac"],
                    "fwd_qso_amp_free": r["qso_amp"], "fwd_chi2n": fit["chi2n"],
                    "fwd_dx_arcsec": fit["dx"] * r["scale"], "fwd_dy_arcsec": fit["dy"] * r["scale"],
                    "fwd_n_templates": fit["n_templates"], "fwd_neigh_frac": r["neigh_frac"],
                    "fwd_psf_fwhm": r["fwhm"], "fwd_kernel": str(opts["kernel"])})
    if "psf_w" in r:
        row.update({"fwd_psf_stretch": r["psf_w"], "fwd_psfsize_arcsec": r["psfsize"],
                    "fwd_psfsize_ref_arcsec": r["psfsize_ref"]})
    return row


def qso_setup(ctx):
    """photometry.qso_subtraction for this target: None when off, else a dict with
    ``applied`` (the target is within max_sep_arcsec of its field's quasar) and the separation."""
    qs = ctx.cfg.photometry.get("qso_subtraction")
    method = "none" if qs is None else str(qs.method or "none")
    if method == "none":
        return None
    if method != "psf":
        raise ValueError("photometry.qso_subtraction.method must be none or psf, not {!r}".format(method))
    from astropy.coordinates import SkyCoord
    _cubs_qso = optional.require("markhor.fluxcal", QSO_PSF_OPTION)._cubs_qso
    qso = _cubs_qso().get(ctx.cfg.target.field)
    if qso is None:
        ctx.log.warning("no quasar position for field %s: no quasar subtraction", ctx.cfg.target.field)
        return None
    sep = float(SkyCoord(float(ctx.cfg.target.ra), float(ctx.cfg.target.dec), unit="deg").separation(
        SkyCoord(*qso, unit="deg")).arcsec)
    applied = sep <= float(qs.max_sep_arcsec)
    ctx.log.info("quasar %.1f\" away: %s", sep, "PSF subtraction and a local background" if applied else
                 "beyond photometry.qso_subtraction.max_sep_arcsec, no subtraction")
    return {"applied": applied, "sep": sep, "cfg": qs}


def qso_band_model(ctx, band):
    """The band's quasar PSF model (markhor.groundpsf / markhor.hstpsf) as segment_photometry's
    ``qso`` argument plus its centre and core radius, or (None, reason)."""
    groundpsf = optional.require("markhor.groundpsf", QSO_PSF_OPTION)
    hstpsf = optional.require("markhor.hstpsf", QSO_PSF_OPTION)
    from markhor.registry import qso_model_path
    field = ctx.cfg.target.field
    path, image = qso_model_path(field, ctx.settings, band)
    if path is None:
        return None, "no quasar model for this band"
    if image is not None and str(image) != str(band.image):
        return None, "the quasar model is of {}, not {}".format(image, band.image)
    if not path.is_file():
        return None, "no quasar model ({}; run `markhor field {}-psf {}`)".format(
            path, "hst" if band.space else "ground", field)
    d = np.load(str(path))
    if "image" in d.files and str(d["image"]) != str(band.image):
        return None, "the quasar model is of {}, not {}".format(d["image"], band.image)
    core = hstpsf.CORE_ARCSEC if band.space else groundpsf.CORE_ARCSEC
    return {"models": [d["model"]] + list(d["variants"]), "origin": tuple(int(v) for v in d["origin"]),
            "centre": tuple(float(v) for v in d["centre"]), "core_arcsec": core, "path": str(path)}, ""


def add_null_error(res, null):
    """Replace the PSF-variant term of the flux error by the rotated copies' excess scatter
    (beyond the pixel noise already in it), or the excess rms of the 90/180/270 deg copies
    (a spike residual at the target's position angle), when larger; flux_err/fnu_ujy_err
    updated."""
    if null is None:
        return
    stat2 = (res["bkg_std"] * res["conv"]) ** 2 * res["npix"]
    excess = math.sqrt(max(0.0, null["std"] ** 2 - stat2))
    if null["n_sym"]:
        excess = max(excess, math.sqrt(max(0.0, null["sym_rms"] ** 2 - stat2)))
    if excess <= res["qso_sys"]:
        return
    err = math.sqrt(max(0.0, (res["fnu_ujy_err"] / res["fnu_per_cr"]) ** 2 - res["qso_sys"] ** 2) + excess ** 2)
    res["qso_sys"] = excess
    res["qso_sys_ujy"] = excess * res["fnu_per_cr"]
    res["fnu_ujy_err"] = err * res["fnu_per_cr"]
    if np.isfinite(res["flux_err"]):
        res["flux_err"] = err
        res["mag_ab_err"] = 2.5 / np.log(10.0) * err / res["flux"]


def qso_flags(res, band, header, data, model, qcfg, scale, null):
    """(qso_frac, qso_flag, note) of a quasar-subtracted band. The flag (which
    bagpipes.drop_flagged_bands acts on) marks a measurement the subtraction cannot support:
    the segment on the quasar's unmodelled core or saturation bleed; quasar light above
    max_qso_frac of the flux (or a PSF-variant spread above max_variant_spread of it) with
    too few rotated copies to measure the subtraction's error (halo_null_test); or copies at
    90/180/270 deg (on the spikes if the target is) off the other copies by > 3 sigma and > half
    the flux error. The quasar fraction and variant spread alone are noted, not flagged: the
    error carries them."""
    groundpsf = optional.require("markhor.groundpsf", QSO_PSF_OPTION)
    flags, notes = [], []
    flux = res["flux"]
    frac = res["qso_flux"] / abs(flux) if flux != 0 else np.inf
    spread = res["qso_var"] / abs(flux) if flux != 0 else np.inf
    heavy = frac > float(qcfg.max_qso_frac) or flux <= 0 < res["qso_flux"]
    wobbly = spread > float(qcfg.max_variant_spread)
    if heavy:
        notes.append("quasar light {:.0%} of the flux".format(frac) if np.isfinite(frac) and flux > 0
                     else "flux <= 0 after subtraction")
    if wobbly:
        notes.append("PSF-variant spread {:.0%} of the flux".format(spread))
    x0, x1, y0, y1 = res["bounds"]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    cx, cy = model["centre"]
    seg = res["mask"]
    if seg.any() and float(np.min(np.hypot(xx[seg] - cx, yy[seg] - cy))) * scale < model["core_arcsec"] + 0.5:
        flags.append("segment within {:.1f}\" of the quasar centre".format(model["core_arcsec"] + 0.5))
    if not band.space:
        sat = groundpsf.band_saturation(header, data)
        bleed = groundpsf._grow(np.asarray(data[y0:y1, x0:x1]) > 0.7 * sat, groundpsf.BLEED_GROW_ARCSEC / scale)
        if (bleed & seg).any():
            flags.append("segment on a saturation bleed")
    if null is None:
        if heavy or wobbly:
            flags.append("too few rotated copies to check the subtraction ({})".format("; ".join(notes)))
    else:
        # The copies' median is not flagged: far from any quasar it is as large in F814W (the
        # median background of a drizzled image sits below its mean; correlated noise), so it
        # measures the background estimate rather than the subtraction. The 90/180/270 deg copies
        # against the others isolate a spike residual at the target's angle.
        err_flux = res["fnu_ujy_err"] / res["fnu_per_cr"]
        stat = res["bkg_std"] * res["conv"] * math.sqrt(res["npix"])
        scatter = max(stat, null["std"])
        excess = null["sym_mean"] - null["median"] if null["n_sym"] else np.nan
        if null["n_sym"] >= 2 and abs(excess) > 3 * scatter / math.sqrt(null["n_sym"]) and \
                abs(excess) > 0.5 * err_flux:
            flags.append("copies at 90/180/270 deg off the others by {:+.2g} (a spike residual; flux error "
                         "{:.2g})".format(excess, err_flux))
    return frac, "; ".join(flags), "; ".join(notes)


def run(ctx):
    import pandas as pd

    cfg = ctx.cfg
    from markhor.registry import photometry_source
    if photometry_source(cfg) == "table":
        from markhor import phottable
        return phottable.run_stage(ctx)
    pcfg = cfg.photometry
    offsets = {}
    if pcfg.apply_astrometry or (cfg.segmap.aperture_arcsec is not None and cfg.segmap.aperture_frame == "muse"):
        offsets = load_offsets(ctx.require("astrometry", "offsets"))
    seg_data, seg_wcs, seg_id = target_segmap(cfg, offsets)
    ra, dec = float(cfg.target.ra), float(cfg.target.dec)
    if cfg.segmap.aperture_arcsec is not None:
        from markhor.imaging import aperture_centre
        ara, adec = aperture_centre(cfg, offsets)
        ctx.log.info("no SExtractor segment: a %.2f\" circle at (%.6f, %.6f) is segment %d (%s frame%s)",
                     float(cfg.segmap.aperture_arcsec), ara, adec, seg_id, cfg.segmap.aperture_frame,
                     ", MUSE offset removed" if (ara, adec) != (ra, dec) else "")
        if cfg.segmap.aperture_frame == "muse" and "muse" not in offsets:
            ctx.log.warning("no MUSE offset in astrometry/offsets.json: the aperture sits at the MUSE position")
    size_arcsec = float(pcfg.cutout_kpc) * arcsec_per_kpc(ctx.cosmo, cfg.z)
    ctx.log.info("segment %d of %s; %.0f kpc cutout = %.2f\"", seg_id, cfg.segmap.file,
                 pcfg.cutout_kpc, size_arcsec)

    if pcfg.apply_astrometry:
        missing = [k for k in cfg.band_keys if k not in offsets]
        if missing:
            raise RuntimeError("astrometry/offsets.json has no offset for {}".format(missing))

    source = cfg.reddening.source
    qso = qso_setup(ctx)
    qso_summary = {}
    method = str(pcfg.method)
    seg_ids = [int(i) for i in (cfg.hst_segmap.seg_ids or [])]
    use_fwd = method == "fwdmodel" or (method == "auto" and bool(seg_ids))
    tc = fopts = None
    fwd_panels, fwd_sed, fwd_summary = [], [], {}
    if use_fwd:
        imgfwd = optional.require("markhor.imgfwd", FWD_OPTION)
        fwd_offsets = offsets or load_offsets(ctx.require("astrometry", "offsets"))
        tc = imgfwd.TargetContext(cfg, ctx.settings, fwd_offsets, seg_ids,
                                  near_qso=bool(qso is not None and qso["applied"]))
        fopts = pcfg.fwdmodel.to_dict()
        fopts["grow_arcsec"] = float(cfg.hst_segmap.grow_arcsec or 0.0)
        if qso is not None:
            fopts["max_qso_frac"] = float(qso["cfg"].max_qso_frac)
        ctx.log.info("forward model: HST segments %s grown %.2f\", %s kernel, %.1f\" fit radius%s", seg_ids,
                     fopts["grow_arcsec"], fopts["kernel"], float(fopts["fit_radius_arcsec"]),
                     ", quasar subtracted at its wing fit" if tc.near_qso else "")
    elif ctx.product("fwd_plot").exists():
        ctx.product("fwd_plot").unlink()
    ea_cfg = pcfg.empty_apertures
    ea_bands = set(cfg.band_keys) if list(ea_cfg.bands or []) == ["all"] else set(ea_cfg.bands or [])
    rows, stamps = [], []
    for i_band, band in enumerate(cfg.bands_list):
        data, header, wcs = load_image(band.image, band.hdu)
        dra, ddec = offsets.get(band.key, (0.0, 0.0)) if pcfg.apply_astrometry else (0.0, 0.0)
        # The segmentation map lives on the astrometric reference frame, and offsets.json
        # says how far this band's WCS places objects from that frame (band minus
        # reference). corrected_wcs removes it, so this band's pixel -> sky lands in the
        # reference frame; the segment's sky footprint is then reprojected onto the pixels
        # that actually hold its light.
        wcs = corrected_wcs(wcs, dra, ddec)
        model, why, qrow, local = None, "", None, None
        if qso is not None and qso["applied"]:
            model, why = qso_band_model(ctx, band)
            local = [float(v) for v in qso["cfg"].local_bkg_arcsec]
        res = segment_photometry(data, header, wcs, seg_data, seg_wcs, seg_id, ra, dec,
                                 size_arcsec, band.flux_method, band.mag_method, band.zp,
                                 clip_sigma=pcfg.bkg_clip_sigma, bkg_seed=int(pcfg.bkg_seed),
                                 qso=model, local_bkg_arcsec=local)
        null = None
        if qso is not None and qso["applied"]:
            from markhor.astrometry import pixel_scale_arcsec
            if model is not None:
                null = halo_null_test(data, wcs, seg_data, seg_wcs, res, model, local,
                                      clip_sigma=pcfg.bkg_clip_sigma)
                add_null_error(res, null)
        ea = None
        if band.key in ea_bands:
            ea = empty_aperture_correction(
                res, header, band.mag_method, band.zp, np.random.default_rng([int(pcfg.bkg_seed), i_band]),
                null=null, n=int(ea_cfg.n_copies), min_copies=int(ea_cfg.min_copies),
                max_overlap=float(ea_cfg.max_overlap), subtract_median=bool(ea_cfg.subtract_median))
            ctx.log.info("%-11s empty sky: %d copies (%s), median %+.4g uJy %s, scatter %.4g uJy as the error%s",
                         band.key, ea["n"], ea["method"], ea["median"] * res["fnu_per_cr"],
                         "subtracted" if ea["applied"] and ea_cfg.subtract_median else "not subtracted",
                         ea["scatter"] * res["fnu_per_cr"], "" if ea["applied"] else " -- too few, not applied")
        if qso is not None and qso["applied"]:
            from markhor.astrometry import pixel_scale_arcsec
            if model is not None:
                frac, flag, qnote = qso_flags(res, band, header, data, model, qso["cfg"],
                                              pixel_scale_arcsec(wcs), null)
            else:
                frac, flag, qnote = np.nan, "quasar not subtracted: " + why, ""
                ctx.log.warning("%s: %s", band.key, flag)
            fnu_per_cr = res["fnu_per_cr"]
            qrow = {"qso_sep_arcsec": qso["sep"], "qso_fnu_ujy": res["qso_fnu_ujy"],
                    "qso_sys_ujy": res["qso_sys_ujy"], "qso_frac": frac, "qso_flag": flag, "qso_note": qnote,
                    "qso_null_n": null["n"] if null else 0,
                    "qso_null_median_ujy": null["median"] * fnu_per_cr if null else np.nan,
                    "qso_null_std_ujy": null["std"] * fnu_per_cr if null else np.nan,
                    "qso_null_sym_ujy": null["sym_mean"] * fnu_per_cr if null and null["n_sym"] else np.nan}
            qso_summary[band.key] = {"qso_frac": sig_figs(frac), "flag": flag}
            ctx.log.info("%-11s quasar PSF: %.4g uJy taken out of the segment (%.0f%% of the flux); "
                         "PSF variants spread %.4g uJy, %d rotated copies %.4g uJy (median %+.4g; at "
                         "90/180/270 deg %+.4g): %.4g uJy in the error%s", band.key, res["qso_fnu_ujy"],
                         100 * frac, res["qso_var"] * fnu_per_cr, qrow["qso_null_n"], qrow["qso_null_std_ujy"],
                         qrow["qso_null_median_ujy"], qrow["qso_null_sym_ujy"], res["qso_sys_ujy"],
                         "  FLAG: " + flag if flag else "")
        fwd = None
        if use_fwd:
            fwd, res, qrow, ea = forward_band(ctx, tc, band, data, header, wcs, res, qrow, ea, fopts, i_band,
                                              fwd_panels, fwd_sed, fwd_summary)
        del data
        catalog_a = ctx.catalog["a_lambda"] if (source == "catalog" and band.a_lambda is None) else None
        a_lambda, a_source = galactic_extinction(band, source, catalog_a)
        row = phot_row(band, res, seg_id, a_lambda, a_source, dra, ddec, qso=qrow, ea=ea, fwd=fwd)
        rows.append(row)
        stamps.append((band, res))
        ctx.log.info("%-11s npix %5d  bkg %.4g +- %.4g  flux %.4g +- %.4g  AB %.4f +- %.4f  "
                     "A=%.3f (%s)  offset (%+.4f, %+.4f)\"  [%s]", band.key, res["npix"],
                     res["bkg_per_pix"], res["bkg_std"], res["flux"], res["flux_err"],
                     res["mag_ab"], res["mag_ab_err"], a_lambda, a_source, dra, ddec, res["note"])
        ctx.log.info("%-11s f_nu %.4g +- %.4g uJy (S/N %.1f), dereddened %.4g +- %.4g uJy",
                     band.key, row["fnu_ujy"], row["fnu_ujy_err"],
                     snr(row["fnu_ujy"], row["fnu_ujy_err"]), row["fnu_dered_ujy"],
                     row["fnu_dered_ujy_err"])
        if not np.isfinite(row["mag_ab"]):
            ctx.log.warning("%s: no magnitude (%s); the band keeps only its flux, %.4g +- %.4g uJy",
                            band.key, res["note"], row["fnu_ujy"], row["fnu_ujy_err"])

    stretch = use_fwd and any(imgfwd.psf_stretch_mode(b) != "off" for b in cfg.bands_list if not b.space)
    table = pd.DataFrame(rows, columns=COLUMNS + (STRETCH_COLUMNS if stretch else []))
    table.to_csv(str(ctx.product("table")), index=False)
    plot_stamps(ctx.product("plot"), stamps, seg_id, cfg, size_arcsec, bool(pcfg.apply_astrometry),
                log=ctx.log)
    if use_fwd:
        fwdplots = optional.require("markhor.fwdplots", FWD_OPTION)
        fwdplots.target_page(ctx.product("fwd_plot"), cfg.name, fwd_panels, fwd_sed)
    return {"segment_id": seg_id, "aperture_arcsec": cfg.segmap.aperture_arcsec,
            "method": "fwdmodel" if use_fwd else "segment",
            "fwdmodel": fwd_summary if use_fwd else None,
            "qso_subtraction": None if qso is None else {"applied": qso["applied"],
                                                         "qso_sep_arcsec": round(qso["sep"], 2),
                                                         "bands": qso_summary},
            "apply_astrometry": bool(pcfg.apply_astrometry),
            "mag_ab": {r["band"]: round(float(r["mag_ab"]), 4) for r in rows},
            "mag_ab_dered": {r["band"]: round(float(r["mag_ab_dered"]), 4) for r in rows},
            "fnu_dered_ujy": {r["band"]: sig_figs(r["fnu_dered_ujy"]) for r in rows},
            "fnu_dered_ujy_err": {r["band"]: sig_figs(r["fnu_dered_ujy_err"]) for r in rows}}


def forward_band(ctx, tc, band, data, header, wcs, res, qrow, ea, opts, i_band, panels, sed, summary):
    """The forward model of one band (markhor.imgfwd): (FWD_COLUMNS, result, QSO_COLUMNS, EA record)
    of the row. The segment result ``res`` becomes seg_fnu_ujy; a band the forward model cannot
    measure keeps it, with fwd_flag set. ``panels``/``sed``/``summary`` collect the review page."""
    imgfwd = optional.require("markhor.imgfwd", FWD_OPTION)
    rng = np.random.default_rng([int(ctx.cfg.photometry.bkg_seed), 100 + i_band])
    try:
        r = imgfwd.measure_hst(tc, band, opts, rng) if band.space else \
            imgfwd.measure_band(tc, band, data, header, wcs, opts, rng)
        if not band.space and band.get("clip_pass"):
            # a second fit with the outliers outside the target masked, from a fresh generator of the seed
            r = imgfwd.clip_pass(tc, band, data, header, wcs, opts, r,
                                 np.random.default_rng([int(ctx.cfg.photometry.bkg_seed), 100 + i_band]))
    except Exception as exc:
        why = "forward model failed ({}: {}); segment photometry kept".format(type(exc).__name__, exc)
        ctx.log.warning("%s: %s", band.key, why)
        summary[band.key] = {"flag": why}
        sed.append((band.key, np.nan, np.nan, res["fnu_ujy"], res["fnu_ujy_err"]))
        return ({"method": "segment", "seg_fnu_ujy": res["fnu_ujy"], "seg_fnu_ujy_err": res["fnu_ujy_err"],
                 "fwd_flag": why}, res, qrow, ea)
    k = res["fnu_per_cr"]
    cols = fwd_columns(r, res, k, opts)
    out = fwd_result(res, r, band, header)
    ea_out = None
    if band.space:                  # the grown segment's empty copies: their median and scatter applied
        ea_out = {"method": "random", "n": int(r["n_copies"]), "median": r["copy_median"],
                  "scatter": r["cr_err"], "applied": bool(np.isfinite(r["copy_median"]))}
    else:
        panels.append((band, r["fit"], r["scale"], out["fnu_ujy"], out["fnu_ujy_err"]))
    sed.append((band.key, out["fnu_ujy"], out["fnu_ujy_err"], res["fnu_ujy"], res["fnu_ujy_err"]))
    summary[band.key] = {"fnu_ujy": sig_figs(out["fnu_ujy"]), "fnu_ujy_err": sig_figs(out["fnu_ujy_err"]),
                         "seg_fnu_ujy": sig_figs(res["fnu_ujy"]), "chi2n": sig_figs(cols.get("fwd_chi2n", np.nan), 3),
                         "flag": cols["fwd_flag"]}
    if band.space:
        ctx.log.info("%-11s forward model: grown HST segment %.4g +- %.4g uJy (%d px; %d empty copies, median "
                     "%+.4g uJy subtracted); segment photometry %.4g +- %.4g uJy", band.key, out["fnu_ujy"],
                     out["fnu_ujy_err"], out["npix"], r["n_copies"], r["copy_median"] * k, res["fnu_ujy"],
                     res["fnu_ujy_err"])
    else:
        qtxt = ""
        if np.isfinite(r["qso_frac"]):
            qtxt = "; quasar {:.2f}x the target in its footprint, systematic {:.4g} uJy ({} copies about it)".format(
                r["qso_frac"], cols["fwd_qso_sys_ujy"], r["n_rot"])
        ctx.log.info("%-11s forward model: %.4g +- %.4g uJy (formal %.4g x noise factor %.2f from %d empty copies%s), "
                     "chi2/dof %.2f, shift (%+.2f, %+.2f)\", "
                     "%d templates, neighbours %.0f%% of the target, PSF FWHM %.2f\"; segment photometry %.4g "
                     "+- %.4g uJy%s%s", band.key, out["fnu_ujy"], out["fnu_ujy_err"], cols["fwd_fnu_formal_err_ujy"],
                     r["noise_factor"], r["n_copies"], qtxt, cols["fwd_chi2n"],
                     cols["fwd_dx_arcsec"], cols["fwd_dy_arcsec"], cols["fwd_n_templates"],
                     100 * cols["fwd_neigh_frac"], cols["fwd_psf_fwhm"], res["fnu_ujy"], res["fnu_ujy_err"],
                     "  note: " + cols["fwd_note"] if cols["fwd_note"] else "",
                     "  FLAG: " + cols["fwd_flag"] if cols["fwd_flag"] else "")
    return cols, out, None, ea_out


def snr(f, err):
    """f / err, nan unless err > 0."""
    return f / err if err > 0 else np.nan


def sig_figs(x, digits=6):
    """``x`` rounded to ``digits`` significant figures (non-finite values unchanged)."""
    x = float(x)
    return float("{:.{}g}".format(x, digits)) if np.isfinite(x) else x


# ---------------------------------------------------------------------------
# diagnostic figure
# ---------------------------------------------------------------------------

def plot_stamps(path, stamps, seg_id, cfg, size_arcsec, applied, log=None):
    """One stamp per band on its own pixel grid: segment contour and background pixels."""
    try:
        _plot_stamps(path, stamps, seg_id, cfg, size_arcsec, applied, usetex=True)
    except Exception as exc:  # a LaTeX failure must not lose the diagnostic
        if log is not None:
            log.warning("usetex rendering failed (%s); plotting without LaTeX", exc)
        _plot_stamps(path, stamps, seg_id, cfg, size_arcsec, applied, usetex=False)


def _plot_stamps(path, stamps, seg_id, cfg, size_arcsec, applied, usetex):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from astropy.visualization import ImageNormalize, ZScaleInterval

    from markhor.plots.style import tex_escape

    order = [k for k in cfg.stamp_order if any(b.key == k for b, _ in stamps)]
    by_key = {b.key: (b, r) for b, r in stamps}
    n = len(order)
    ncol = min(n, 6)
    nrow = int(np.ceil(n / float(ncol)))
    bkg_cmap = ListedColormap([(0, 0, 0, 0), (0.2, 0.5, 1.0, 0.25)])
    rc = {"text.usetex": usetex, "font.family": "serif", "font.size": 12}
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(3.6 * ncol, 4.0 * nrow))
        for i, key in enumerate(order):
            band, res = by_key[key]
            ax = fig.add_subplot(nrow, ncol, i + 1, projection=res["cut_wcs"])
            cut = res["cut"]
            finite = cut[np.isfinite(cut)]
            norm = ImageNormalize(finite if finite.size else np.zeros(1), interval=ZScaleInterval())
            ax.imshow(cut, origin="lower", cmap="Greys", norm=norm)
            ax.imshow(res["bkg_mask"].astype(float), origin="lower", cmap=bkg_cmap, vmin=0, vmax=1,
                      interpolation="nearest")
            if res["mask"].any():
                ax.contour(res["mask"].astype(float), levels=[0.5], colors="red", linewidths=1.2)
            label = band.label if usetex else band.label.replace("$", "")
            ax.set_title(label, fontsize=13)
            pm = r"$\pm$" if usetex else "+-"
            if np.isfinite(res["mag_ab"]):
                txt = "AB {:.3f} {} {:.3f}\n{} px".format(res["mag_ab"], pm, res["mag_ab_err"],
                                                          res["npix"])
            else:                       # flux <= 0: no magnitude, show the flux
                ujy = r"$\mu$Jy" if usetex else "uJy"
                txt = "{:.3g} {} {:.3g} {}\n{} px".format(res["fnu_ujy"], pm, res["fnu_ujy_err"],
                                                          ujy, res["npix"])
            ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", ha="left", fontsize=10,
                    color="k", bbox=dict(facecolor="white", alpha=0.7, lw=0))
            for coord in ax.coords:
                coord.set_ticklabel_visible(False)
                coord.set_ticks_visible(False)
                coord.set_axislabel("")
        esc = tex_escape if usetex else str
        arc = r"$''$" if usetex else '"'
        fig.suptitle("segment {} of {}; {:.0f} kpc = {:.1f}{} cutouts; blue: background pixels; "
                     "astrometric offsets {}".format(
                         seg_id, esc(cfg.segmap.file.split("/")[-1]), cfg.photometry.cutout_kpc,
                         size_arcsec, arc, "applied" if applied else "not applied"), fontsize=12)
        fig.tight_layout()
        fig.savefig(str(path))
        plt.close(fig)
