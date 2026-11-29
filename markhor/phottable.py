"""The photometry stage for ``photometry_source: table``: ready fluxes or magnitudes, no images.

The table (``phot_table.file``) is a CSV file with a header line and one row per band:

    band          a key of the target's ``bands`` (a band then needs only ``key`` and ``filter_curve``)
    fnu_ujy       total flux density in microjansky (may be negative), with
    fnu_ujy_err   its 1 sigma error (> 0); or instead
    mag_ab        AB magnitude, with
    mag_ab_err    its error (the flux pair is used when a row has both)
    a_lambda      optional: Galactic extinction of the band [mag]
    note          optional: free text, copied to phot_raw.csv

Lines starting with ``#`` are comments. The fluxes are as observed, Galactic extinction still in
them, unless ``phot_table.dereddened`` is true. A band's extinction is, in this order: the table's
``a_lambda``, the band's ``a_lambda`` in the config; a band with neither is an error, since there is
no catalogue to look it up in. For a dereddened table the extinction is zero and any ``a_lambda``
is ignored. Rows of bands the target does not list are skipped; a listed band without a row is an
error.

Writes phot_raw.csv with the columns of the image photometry (markhor.stages.photometry.COLUMNS), so
phot_correct and the SED fit read it unchanged. The columns that only an image gives are empty and
``method`` is ``table``.
"""

import csv
import math
from collections import OrderedDict

import numpy as np

from markhor.photometry import UJY_AB_ZP

TABLE_COLUMNS = ("band", "fnu_ujy", "fnu_ujy_err", "mag_ab", "mag_ab_err", "a_lambda", "note")
MAG_PER_LN = 2.5 / math.log(10.0)


class PhotTableError(ValueError):
    pass


def _number(row, key):
    """The float of a cell, or None when it is empty, missing or not finite."""
    text = (row.get(key) or "").strip()
    if not text or text.lower() in ("nan", "none", "null", "--"):
        return None
    try:
        value = float(text)
    except ValueError:
        raise PhotTableError("band {!r}: {} = {!r} is not a number".format(row.get("band"), key, text))
    return value if math.isfinite(value) else None


def read_table(path):
    """The rows of a photometry table as dicts (band, fnu_ujy, fnu_ujy_err, mag_ab, mag_ab_err,
    a_lambda, note; None where a cell is empty), in file order. PhotTableError lists what is wrong."""
    with open(str(path)) as fh:
        lines = [line for line in fh if line.strip() and not line.lstrip().startswith("#")]
    if not lines:
        raise PhotTableError("{}: no header line".format(path))
    reader = csv.DictReader(lines, skipinitialspace=True)
    header = [h.strip().lower() for h in (reader.fieldnames or [])]
    reader.fieldnames = header
    if "band" not in header:
        raise PhotTableError("{}: no 'band' column (columns: {})".format(path, ", ".join(header)))
    has_flux = "fnu_ujy" in header and "fnu_ujy_err" in header
    has_mag = "mag_ab" in header and "mag_ab_err" in header
    if not (has_flux or has_mag):
        raise PhotTableError("{}: needs fnu_ujy and fnu_ujy_err, or mag_ab and mag_ab_err".format(path))
    rows, seen = [], set()
    for raw in reader:
        band = (raw.get("band") or "").strip()
        if not band:
            continue
        if band in seen:
            raise PhotTableError("{}: band {!r} has more than one row".format(path, band))
        seen.add(band)
        row = {"band": band, "note": (raw.get("note") or "").strip()}
        for key in ("fnu_ujy", "fnu_ujy_err", "mag_ab", "mag_ab_err", "a_lambda"):
            row[key] = _number(dict(raw, band=band), key)
        rows.append(row)
    return rows


def flux_and_mag(row):
    """(fnu_ujy, fnu_ujy_err, mag_ab, mag_ab_err, source) of a table row: the flux pair when the row
    has it, else the magnitude pair converted with the AB zero point of a microjansky (23.9).
    The magnitude of a flux <= 0 is nan."""
    f, fe, m, me = row["fnu_ujy"], row["fnu_ujy_err"], row["mag_ab"], row["mag_ab_err"]
    if f is not None and fe is not None:
        if fe <= 0:
            raise PhotTableError("band {!r}: fnu_ujy_err must be > 0".format(row["band"]))
        if f > 0:
            return f, fe, UJY_AB_ZP - 2.5 * math.log10(f), MAG_PER_LN * fe / f, "flux"
        return f, fe, float("nan"), float("nan"), "flux"
    if m is not None and me is not None:
        if me <= 0:
            raise PhotTableError("band {!r}: mag_ab_err must be > 0".format(row["band"]))
        f = 10.0 ** ((UJY_AB_ZP - m) / 2.5)
        return f, f * me / MAG_PER_LN, m, me, "mag"
    raise PhotTableError("band {!r}: needs fnu_ujy with fnu_ujy_err, or mag_ab with mag_ab_err".format(row["band"]))


def extinction(band, row, dereddened):
    """(A_lambda, provenance) of a band: zero for a dereddened table; else the table's a_lambda,
    else the band's a_lambda in the config."""
    if dereddened:
        return 0.0, "dereddened table"
    if row["a_lambda"] is not None:
        return float(row["a_lambda"]), "table"
    if band.a_lambda is not None:
        return float(band.a_lambda), "config"
    raise PhotTableError("band {!r}: no Galactic extinction: give a_lambda in the table or in the band's "
                         "config, or set phot_table.dereddened: true".format(band.key))


def table_rows(cfg, rows, log=None):
    """phot_raw.csv rows (COLUMNS of markhor.stages.photometry) for the target's bands."""
    from markhor.stages.photometry import COLUMNS, FWD_TEXT, deredden_flux
    dereddened = bool(cfg.phot_table.get("dereddened", False))
    by_band = OrderedDict((r["band"], r) for r in rows)
    missing = [k for k in cfg.band_keys if k not in by_band]
    if missing:
        raise PhotTableError("{} has no row for band(s) {} (rows: {})".format(
            cfg.phot_table.file, ", ".join(missing), ", ".join(by_band) or "none"))
    extra = [k for k in by_band if k not in cfg.band_keys]
    if extra and log is not None:
        log.info("table rows of bands the target does not list, skipped: %s", ", ".join(extra))
    text = set(FWD_TEXT) | {"band", "label", "image", "a_lambda_source", "note", "qso_note", "qso_flag",
                            "ea_method"}
    out = []
    for band in cfg.bands_list:
        r = by_band[band.key]
        fnu, err, mag, mag_err, source = flux_and_mag(r)
        a_lambda, a_source = extinction(band, r, dereddened)
        if dereddened and (r["a_lambda"] is not None or band.a_lambda is not None) and log is not None:
            log.info("%s: a_lambda ignored (phot_table.dereddened)", band.key)
        fnu_dered, err_dered = deredden_flux(fnu, err, a_lambda)
        note = "table ({})".format(source) + ("; " + r["note"] if r["note"] else "")
        row = OrderedDict((c, "" if c in text else np.nan) for c in COLUMNS)
        row.update({
            "band": band.key, "label": band.label, "image": "",
            "mag_ab": mag, "mag_ab_err": mag_err, "a_lambda": a_lambda, "a_lambda_source": a_source,
            "mag_ab_dered": mag - a_lambda, "mag_ab_dered_err": mag_err,
            "fnu_ujy": fnu, "fnu_ujy_err": err, "fnu_dered_ujy": fnu_dered, "fnu_dered_ujy_err": err_dered,
            "note": note, "ea_n": 0, "ea_applied": False, "method": "table",
        })
        out.append(row)
    return out


def run_stage(ctx):
    import pandas as pd
    from markhor.stages.photometry import COLUMNS, sig_figs, snr
    cfg = ctx.cfg
    path = cfg.phot_table.file
    rows = table_rows(cfg, read_table(path), log=ctx.log)
    ctx.log.info("photometry from the table %s (%s)", path,
                 "already dereddened" if cfg.phot_table.get("dereddened", False) else "observed fluxes")
    for row in rows:
        ctx.log.info("%-11s f_nu %.4g +- %.4g uJy (S/N %.1f)  AB %.4f +- %.4f  A=%.3f (%s), dereddened "
                     "%.4g +- %.4g uJy", row["band"], row["fnu_ujy"], row["fnu_ujy_err"],
                     snr(row["fnu_ujy"], row["fnu_ujy_err"]), row["mag_ab"], row["mag_ab_err"],
                     row["a_lambda"], row["a_lambda_source"], row["fnu_dered_ujy"], row["fnu_dered_ujy_err"])
        if not np.isfinite(row["mag_ab"]):
            ctx.log.warning("%s: no magnitude (flux <= 0); the band keeps only its flux", row["band"])
    pd.DataFrame(rows, columns=COLUMNS).to_csv(str(ctx.product("table")), index=False)
    return {"segment_id": None, "aperture_arcsec": None, "method": "table", "fwdmodel": None,
            "qso_subtraction": None, "apply_astrometry": False, "table": str(path),
            "dereddened": bool(cfg.phot_table.get("dereddened", False)),
            "mag_ab": {r["band"]: round(float(r["mag_ab"]), 4) for r in rows},
            "mag_ab_dered": {r["band"]: round(float(r["mag_ab_dered"]), 4) for r in rows},
            "fnu_dered_ujy": {r["band"]: sig_figs(r["fnu_dered_ujy"]) for r in rows},
            "fnu_dered_ujy_err": {r["band"]: sig_figs(r["fnu_dered_ujy_err"]) for r in rows}}
