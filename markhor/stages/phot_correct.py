"""phot_correct: emission-line correction, template peg check and space-band peg.

1. Emission lines: every band's dereddened magnitude is made fainter by the line flux its
   filter passes, from linefit/ews.csv (photometry.emline_correction).
2. Peg check: the via - reference colour predicted by templates at the target redshift
   must be within tolerance, or the peg would absorb a real colour (markhor.peg_check).
3. Peg: offset = m_corr[reference] - m_corr[via] is added to photometry.peg.apply_to;
   errors are unchanged (photometry/peg_f814w.py).

The same corrections act multiplicatively on the signed fluxes of phot_raw.csv, so a band
with flux <= 0 (whose magnitudes are nan) keeps a flux +- error for bagpipes.photometry: flux:

    fnu_corr_ujy  = fnu_dered_ujy 10^(-0.4 emline_corr); the error scales the same way,
                    plus |fnu_corr_ujy| 0.4 ln10 emline_corr_err in quadrature
    fnu_final_ujy = fnu_corr_ujy 10^(-0.4 peg_offset); the error scales the same way
    fnu_noline_ujy = fnu_dered_ujy 10^(-0.4 peg_offset): the peg without the line correction,
                    for bagpipes.lines_in_sed (the peg offset is still measured on the
                    line-corrected magnitudes: it is an aperture correction)

For a positive flux, -2.5 log10(fnu_final_ujy) + 23.9 = mag_final and the relative
errors match. The peg offset itself still comes from the via and reference magnitudes;
when either band has no magnitude (flux <= 0) the peg is not possible: peg_check.json
records ``peg_possible: false``, no band is shifted, and a warning is logged.

Writes phot_bagpipes.csv (bagpipes fits mag_final or fnu_final_ujy, per
bagpipes.photometry) and peg_check.json.
"""

import numpy as np

from markhor import peg_check
from markhor.filters import load_filter
from markhor.photometry import EW_CAP_FACTOR, EW_CAP_MARGIN, emission_line_correction, line_flux_ratio

FLUX_IN = ("fnu_dered_ujy", "fnu_dered_ujy_err")      # from phot_raw.csv
LN10_OVER_2P5 = 0.4 * np.log(10.0)                     # d ln f / d mag (absolute value)


def has_fluxes(table):
    """True if the phot_raw table carries the dereddened flux columns."""
    return all(c in table.columns for c in FLUX_IN)


def correct_flux(fnu, fnu_err, dmag, dmag_err=0.0):
    """A magnitude correction ``dmag`` (+- ``dmag_err``) applied to signed fluxes.

    Returns (f 10^(-0.4 dmag), err): the flux error is scaled by the same factor and the
    correction's own error is added in quadrature relative to |f|,
    |f 10^(-0.4 dmag)| 0.4 ln10 dmag_err, as the magnitude errors add.
    """
    k = 10.0 ** (-0.4 * np.asarray(dmag, dtype=float))
    f = np.asarray(fnu, dtype=float) * k
    err = np.hypot(np.asarray(fnu_err, dtype=float) * k,
                   np.abs(f) * LN10_OVER_2P5 * np.asarray(dmag_err, dtype=float))
    return f, err


def emission_lines(ctx, table, curves):
    """Add ew_in_band, emline_corr(_err), mag_ab_corr(_err) to the phot_raw table in place,
    and fnu_corr_ujy(_err) when it has fluxes."""
    corr = np.zeros(len(table))
    corr_err = np.zeros(len(table))
    ew_band = np.zeros(len(table))
    method = np.array(["ew"] * len(table), dtype=object)
    from markhor.registry import applicable
    if ctx.cfg.photometry.emline_correction and not applicable("linefit", ctx.cfg):
        ctx.log.info("no spectrum (spectrum_source none): no emission-line correction")
    elif ctx.cfg.photometry.emline_correction:
        import pandas as pd
        ews = pd.read_csv(str(ctx.require("linefit", "ews")), float_precision="round_trip")
        good = np.isfinite(ews["ew_obs"]) & np.isfinite(ews["wave_obs"])
        if (~good).any():
            ctx.log.warning("skipping lines with non-finite EW: %s", list(ews.loc[~good, "line"]))
        ews = ews[good]
        # Symmetrised EW errors, as emission_line_correct_photometry.py:117.
        ew_err = 0.5 * (ews["ew_obs_err_lo"].values + ews["ew_obs_err_hi"].values)
        ctx.log.info("emission lines: %s", ", ".join("{} {:.1f} A (EW {:.2f} A)".format(
            r.line, r.wave_obs, r.ew_obs) for r in ews.itertuples()))
        has_flux = "fnu_ujy" in table.columns and "flux" in ews.columns
        line_flux = ews["flux"].values if "flux" in ews.columns else None
        from markhor.registry import spectrum_source
        if has_flux and spectrum_source(ctx.cfg) == "slit" and str(ctx.cfg.slit.get("flux", "relative")) == "relative":
            # the cap compares line fluxes with the photometry; a relative slit spectrum's would need its
            # continuum for the scale, which is used nowhere (user, 2026-10-12): EW-based correction only
            ctx.log.info("slit spectrum (relative flux): EW-based line correction without the flux-based cap")
            has_flux = False
        for i, band in enumerate(table["band"]):
            corr[i], corr_err[i], ew_band[i] = emission_line_correction(
                curves[band], ews["wave_obs"].values, ews["ew_obs"].values, ew_err,
                norm=ctx.cfg.photometry.emline_norm)
            if not has_flux or corr[i] <= 0:
                continue
            r_ew = 10.0 ** (corr[i] / 2.5) - 1.0
            r_flux = line_flux_ratio(curves[band], ews["wave_obs"].values, line_flux,
                                     table["fnu_ujy"].iloc[i])
            if np.isfinite(r_flux) and r_ew > EW_CAP_FACTOR * r_flux and r_ew - r_flux > EW_CAP_MARGIN:
                new = 2.5 * np.log10(1.0 + r_flux)
                ctx.log.warning("%s: the EW-based line correction %+.3f mag (line/continuum %.2f) is %.0fx "
                                "the flux-based %.3f (%.3f): the EW rests on an unmeasured continuum; "
                                "using the flux-based correction %+.3f mag", band, corr[i], r_ew,
                                r_ew / r_flux, r_flux, new, new)
                corr_err[i] = corr_err[i] * new / corr[i]
                corr[i] = new
                method[i] = "flux (EW {:.2f} vs flux {:.3f})".format(r_ew, r_flux)
    else:
        ctx.log.info("photometry.emline_correction is false: no emission-line correction")
    table["emline_method"] = method
    table["ew_in_band"] = ew_band
    table["emline_corr"] = corr
    table["emline_corr_err"] = corr_err
    table["mag_ab_corr"] = table["mag_ab_dered"] + corr
    table["mag_ab_corr_err"] = np.hypot(table["mag_ab_dered_err"], corr_err)
    if has_fluxes(table):
        f, e = correct_flux(table["fnu_dered_ujy"].values, table["fnu_dered_ujy_err"].values,
                            corr, corr_err)
        table["fnu_corr_ujy"] = f
        table["fnu_corr_ujy_err"] = e
    for band, c, e, w in zip(table["band"], corr, corr_err, ew_band):
        ctx.log.info("%-11s EW in band %7.2f A  correction %+.4f +- %.4f mag", band, w, c, e)


def run_check(ctx, table, curves):
    """The peg_check.json record: a 'skipped' record when peg.reference is null, a
    'not possible' one (peg_possible false) when the via or reference band has no
    magnitude, else markhor.peg_check.check_peg's record plus peg_possible true."""
    cfg = ctx.cfg
    peg = cfg.photometry.peg
    ref, via = peg.reference, peg.via
    if ref is None:
        return {"z": cfg.z, "via": via, "reference": None, "templates": None,
                "template_mean": None, "template_spread": None, "compare_curves": None,
                "measured_offset": None, "tolerance_mag": peg.check.tolerance_mag,
                "passed": None, "verdict": "skipped: photometry.peg.reference is null (no peg)",
                "peg_enabled": False, "peg_possible": None}
    if via is None:
        raise ValueError("photometry.peg.via must be set when photometry.peg.reference is")
    mags = dict(zip(table["band"], table["mag_ab_corr"]))
    unmeasured = [b for b in (via, ref) if not np.isfinite(mags[b])]
    if unmeasured:
        return not_possible_record(cfg, table, unmeasured)
    measured = float(mags[ref] - mags[via])
    errs = dict(zip(table["band"], table["mag_ab_corr_err"]))
    measured_err = float(np.hypot(errs[ref], errs[via]))
    root = peg_check.pyobs_root(ctx.settings)
    templates = {name: peg_check.load_template(name, root) for name in peg.check.templates}
    cc = peg.check.compare_curves
    cc = cc.to_dict() if hasattr(cc, "to_dict") else dict(cc or {})
    compare = {band: peg_check.load_pyobs_filter(name, root) for band, name in cc.items()
               if band in (via, ref)}
    rec = peg_check.check_peg(templates, cfg.z, via, ref, curves[via], curves[ref], measured,
                              peg.check.tolerance_mag, compare=compare or None,
                              peg_enabled=bool(peg.enabled))
    rec["peg_possible"] = True
    # the measured F814W - i against the templates' i - F814W: ~0 when both bands measure the same
    # light (total, forward-modelled fluxes); the old segment offsets were aperture loss
    if rec.get("template_mean") is not None and rec.get("measured_offset") is not None:
        rec["residual_offset"] = float(rec["measured_offset"] + rec["template_mean"])
    rec["measured_offset_err"] = measured_err
    for name, col in rec["templates"].items():
        extra = ""
        if rec["compare_curves"]:
            extra = "  (pyobs curves {:+.4f})".format(rec["compare_curves"][name])
        ctx.log.info("template %-11s %s - %s = %+.4f mag%s", name, via, ref, col, extra)
    return rec


def not_possible_record(cfg, table, bands):
    """The peg_check.json record when a via/reference band has no magnitude (flux <= 0)."""
    peg = cfg.photometry.peg
    rows = table.set_index("band")
    what = []
    for b in bands:
        if "fnu_corr_ujy" in rows.columns:
            what.append("{} f_nu = {:.3g} +- {:.3g} uJy".format(
                b, rows.at[b, "fnu_corr_ujy"], rows.at[b, "fnu_corr_ujy_err"]))
        else:
            what.append("{} mag_ab_corr = {}".format(b, rows.at[b, "mag_ab_corr"]))
    verdict = ("not possible: the {} - {} offset needs both magnitudes, and {} has none "
               "(flux <= 0: {}); no peg applied").format(
        peg.reference, peg.via, " and ".join(bands), "; ".join(what))
    return {"z": cfg.z, "via": peg.via, "reference": peg.reference, "templates": None,
            "template_mean": None, "template_spread": None, "compare_curves": None,
            "measured_offset": None, "tolerance_mag": peg.check.tolerance_mag,
            "passed": None, "verdict": verdict, "peg_enabled": bool(peg.enabled),
            "peg_possible": False}


def run(ctx):
    import pandas as pd

    cfg = ctx.cfg
    peg = cfg.photometry.peg
    table = pd.read_csv(str(ctx.require("photometry", "table")), float_precision="round_trip")
    fluxes = has_fluxes(table)
    if not fluxes:
        ctx.log.warning("photometry/phot_raw.csv has no %s columns (written before they existed): "
                        "no flux columns here; rerun photometry to get them", ", ".join(FLUX_IN))
    curves = {b: load_filter(cfg.band(b).filter_curve, name=b) for b in table["band"]}
    emission_lines(ctx, table, curves)

    rec = run_check(ctx, table, curves)
    enabled = peg.enabled
    if enabled == "auto":
        # the peg transfers an aperture correction; forward-modelled fluxes are totals already
        meth = table.set_index("band")["method"] if "method" in table.columns else None
        enabled = not (meth is not None and peg.reference in meth.index and peg.via in meth.index
                       and str(meth[peg.via]) == "fwdmodel")
        rec["peg_auto"] = "off: forward-modelled photometry" if not enabled else "on: segment photometry"
    apply = bool(enabled and peg.reference is not None and rec["peg_possible"])
    skip = None
    if apply:
        off, off_err = rec["measured_offset"], rec.get("measured_offset_err", 0.0)
        if abs(off) > float(peg.max_offset_mag):
            skip = "|{} - {}| = {:.3f} mag > max_offset_mag {:.2f}: not an aperture correction".format(
                peg.reference, peg.via, abs(off), float(peg.max_offset_mag))
        elif off_err > float(peg.max_offset_err_mag):
            skip = "the {} - {} offset is uncertain by {:.3f} mag > max_offset_err_mag {:.2f}".format(
                peg.reference, peg.via, off_err, float(peg.max_offset_err_mag))
    if skip:
        apply = False
        ctx.log.warning("peg not applied: %s", skip)
    rec["peg_applied"] = apply
    rec["peg_skip_reason"] = skip
    ctx.write_json("peg_check", rec)
    if rec["peg_possible"] is False:
        ctx.log.warning("peg: %s", rec["verdict"])
    elif rec["passed"] is False:
        if peg.check.on_fail == "error":
            if ctx.product("table").exists():      # never leave an earlier table for sed_fit
                ctx.product("table").unlink()
            raise RuntimeError("peg check failed: " + rec["verdict"])
        ctx.log.warning("peg check: %s", rec["verdict"])
    else:
        ctx.log.info("peg check: %s", rec["verdict"])

    offset = np.zeros(len(table))
    offset_err = np.zeros(len(table))
    pegged = np.zeros(len(table), dtype=bool)
    if apply:
        targets = [b for b in cfg.peg_apply_to if b != peg.reference]
        if len(targets) != len(cfg.peg_apply_to):
            ctx.log.warning("photometry.peg.apply_to lists the reference %s; it is not shifted",
                            peg.reference)
        pegged = table["band"].isin(targets).values
        offset[pegged] = rec["measured_offset"]
        if peg.propagate_error:
            offset_err[pegged] = rec.get("measured_offset_err", 0.0)
        ctx.log.info("peg: %+.4f +- %.4f mag (%s - %s) added to %s", rec["measured_offset"],
                     rec.get("measured_offset_err", 0.0), peg.reference, peg.via,
                     ", ".join(table["band"][pegged]))
    table["peg_offset"] = offset
    table["peg_offset_err"] = offset_err
    table["pegged"] = pegged
    table["mag_final"] = table["mag_ab_corr"] + offset
    table["mag_final_err"] = np.hypot(table["mag_ab_corr_err"], offset_err)
    if fluxes:
        f, e = correct_flux(table["fnu_corr_ujy"].values, table["fnu_corr_ujy_err"].values, offset,
                            offset_err)
        table["fnu_final_ujy"] = f
        table["fnu_final_ujy_err"] = e
        # the peg alone, for a model that carries the lines (bagpipes.lines_in_sed)
        f, e = correct_flux(table["fnu_dered_ujy"].values, table["fnu_dered_ujy_err"].values, offset,
                            offset_err)
        table["fnu_noline_ujy"] = f
        table["fnu_noline_ujy_err"] = e
        for band, fb, eb in zip(table["band"], f, e):
            ctx.log.info("%-11s f_nu final %.4g +- %.4g uJy (S/N %.1f)", band, fb, eb,
                         fb / eb if eb > 0 else np.nan)
    table.to_csv(str(ctx.product("table")), index=False)

    out = {"peg_check": rec,
           "mag_final": {b: round(float(m), 4) for b, m in zip(table["band"], table["mag_final"])},
           "emline_corr": {b: round(float(c), 4) for b, c in zip(table["band"], table["emline_corr"])}}
    if fluxes:
        out["fnu_final_ujy"] = {b: float("{:.6g}".format(f))
                                for b, f in zip(table["band"], table["fnu_final_ujy"])}
    return out
