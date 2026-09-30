"""phot_correct: emission-line correction, template peg check and space-band peg.

1. Emission lines: every band's dereddened magnitude is made fainter by the line flux its
   filter passes, from linefit/ews.csv (photometry.emline_correction).
2. Peg check: the via - reference colour predicted by templates at the target redshift
   must be within tolerance, or the peg would absorb a real colour (markhor.peg_check).
3. Peg: offset = m_corr[reference] - m_corr[via] is added to photometry.peg.apply_to;
   errors are unchanged (photometry/peg_f814w.py).

Writes phot_bagpipes.csv (mag_final is what bagpipes fits) and peg_check.json.
"""

import numpy as np

from markhor import peg_check
from markhor.filters import load_filter
from markhor.photometry import emission_line_correction


def emission_lines(ctx, table, curves):
    """Add ew_in_band, emline_corr, mag_ab_corr(_err) to the phot_raw table in place."""
    corr = np.zeros(len(table))
    corr_err = np.zeros(len(table))
    ew_band = np.zeros(len(table))
    if ctx.cfg.photometry.emline_correction:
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
        for i, band in enumerate(table["band"]):
            corr[i], corr_err[i], ew_band[i] = emission_line_correction(
                curves[band], ews["wave_obs"].values, ews["ew_obs"].values, ew_err,
                norm=ctx.cfg.photometry.emline_norm)
    else:
        ctx.log.info("photometry.emline_correction is false: no emission-line correction")
    table["ew_in_band"] = ew_band
    table["emline_corr"] = corr
    table["mag_ab_corr"] = table["mag_ab_dered"] + corr
    table["mag_ab_corr_err"] = np.hypot(table["mag_ab_dered_err"], corr_err)
    for band, c, e, w in zip(table["band"], corr, corr_err, ew_band):
        ctx.log.info("%-11s EW in band %7.2f A  correction %+.4f +- %.4f mag", band, w, c, e)


def run_check(ctx, table, curves):
    """The peg_check.json record, or a 'skipped' record when peg.reference is null."""
    cfg = ctx.cfg
    peg = cfg.photometry.peg
    ref, via = peg.reference, peg.via
    if ref is None:
        return {"z": cfg.z, "via": via, "reference": None, "templates": None,
                "template_mean": None, "template_spread": None, "compare_curves": None,
                "measured_offset": None, "tolerance_mag": peg.check.tolerance_mag,
                "passed": None, "verdict": "skipped: photometry.peg.reference is null (no peg)",
                "peg_enabled": False}
    if via is None:
        raise ValueError("photometry.peg.via must be set when photometry.peg.reference is")
    mags = dict(zip(table["band"], table["mag_ab_corr"]))
    measured = float(mags[ref] - mags[via])
    if not np.isfinite(measured):
        raise RuntimeError("no {} - {} offset: magnitudes {:.3f}, {:.3f} (see photometry/phot_raw.csv)"
                           .format(ref, via, mags[ref], mags[via]))
    root = peg_check.pyobs_root(ctx.settings)
    templates = {name: peg_check.load_template(name, root) for name in peg.check.templates}
    cc = peg.check.compare_curves
    cc = cc.to_dict() if hasattr(cc, "to_dict") else dict(cc or {})
    compare = {band: peg_check.load_pyobs_filter(name, root) for band, name in cc.items()
               if band in (via, ref)}
    rec = peg_check.check_peg(templates, cfg.z, via, ref, curves[via], curves[ref], measured,
                              peg.check.tolerance_mag, compare=compare or None,
                              peg_enabled=bool(peg.enabled))
    for name, col in rec["templates"].items():
        extra = ""
        if rec["compare_curves"]:
            extra = "  (pyobs curves {:+.4f})".format(rec["compare_curves"][name])
        ctx.log.info("template %-11s %s - %s = %+.4f mag%s", name, via, ref, col, extra)
    return rec


def run(ctx):
    import pandas as pd

    cfg = ctx.cfg
    peg = cfg.photometry.peg
    table = pd.read_csv(str(ctx.require("photometry", "table")), float_precision="round_trip")
    curves = {b: load_filter(cfg.band(b).filter_curve, name=b) for b in table["band"]}
    emission_lines(ctx, table, curves)

    rec = run_check(ctx, table, curves)
    ctx.write_json("peg_check", rec)
    if rec["passed"] is False:
        if peg.check.on_fail == "error":
            if ctx.product("table").exists():      # never leave an earlier table for sed_fit
                ctx.product("table").unlink()
            raise RuntimeError("peg check failed: " + rec["verdict"])
        ctx.log.warning("peg check: %s", rec["verdict"])
    else:
        ctx.log.info("peg check: %s", rec["verdict"])

    offset = np.zeros(len(table))
    pegged = np.zeros(len(table), dtype=bool)
    if peg.enabled and peg.reference is not None:
        targets = [b for b in cfg.peg_apply_to if b != peg.reference]
        if len(targets) != len(cfg.peg_apply_to):
            ctx.log.warning("photometry.peg.apply_to lists the reference %s; it is not shifted",
                            peg.reference)
        pegged = table["band"].isin(targets).values
        offset[pegged] = rec["measured_offset"]
        ctx.log.info("peg: %+.4f mag (%s - %s) added to %s", rec["measured_offset"], peg.reference,
                     peg.via, ", ".join(table["band"][pegged]))
    table["peg_offset"] = offset
    table["pegged"] = pegged
    table["mag_final"] = table["mag_ab_corr"] + offset
    table["mag_final_err"] = table["mag_ab_corr_err"]
    table.to_csv(str(ctx.product("table")), index=False)

    return {"peg_check": rec,
            "mag_final": {b: round(float(m), 4) for b, m in zip(table["band"], table["mag_final"])},
            "emline_corr": {b: round(float(c), 4) for b, c in zip(table["band"], table["emline_corr"])}}
