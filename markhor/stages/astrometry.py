"""astrometry: per-band WCS offsets relative to the reference band.

Writes offsets.json (docs/products.md), sources.csv (every candidate source with its
position, S/N, validity, centroid and offset in each image) and offsets.pdf (the
per-source offsets behind each band's clipped mean).

The MUSE white light leaves out the spaxels without valid data when
``muse.valid_spaxels: stat`` (markhor.extract.valid_spaxels): they are NaN.
"""

from collections import OrderedDict

import numpy as np

from markhor import astrometry as A
from markhor import extract
from markhor.imaging import load_image

MUSE = "muse"


def muse_image(cfg, log=None):
    """(white light, WCS, number of spaxels set to NaN as invalid or None) of cfg.muse.cube."""
    valid = None
    if extract.valid_spaxels_mode(cfg) in extract.STAT_MODES:
        valid = extract.valid_spaxels(cfg.muse.cube, log=log)
    data, wcs = A.muse_whitelight(cfg.muse.cube, valid=valid)
    n_invalid = None if valid is None else int(np.count_nonzero(~valid))
    if log is not None and valid is not None:
        log.info("MUSE white light: %d invalid spaxels set to NaN (muse.valid_spaxels: stat)",
                 n_invalid)
    return data, wcs, n_invalid


def detect_band(cfg):
    """astrometry.detect_band, else the first space band, else the reference."""
    if cfg.astrometry.detect_band:
        return cfg.astrometry.detect_band
    space = cfg.space_band_keys
    return space[0] if space else cfg.astrometry_reference


def overrides(cfg):
    """{key: (dra, ddec)} from astrometry.override (band keys or 'muse')."""
    ov = cfg.astrometry.override
    ov = ov.to_dict() if hasattr(ov, "to_dict") else dict(ov or {})
    out = {}
    for key, val in ov.items():
        if key not in cfg.band_keys and key != MUSE:
            raise ValueError("astrometry.override: '{}' is not a band key or 'muse'".format(key))
        if key == cfg.astrometry_reference:
            raise ValueError("astrometry.override: the reference band '{}' defines the frame "
                             "and has no offset".format(key))
        if not isinstance(val, (list, tuple)) or len(val) != 2:
            raise ValueError("astrometry.override.{} must be [dra_arcsec, ddec_arcsec]".format(key))
        out[key] = (float(val[0]), float(val[1]))
    return out


def field_hash(cfg):
    """sha1 of everything the offsets depend on: each band's key, image, HDU and space flag, the
    MUSE cube and spaxel mode, and every astrometry key but `source`. A target copies a field
    run's offsets only when the two agree."""
    import hashlib
    import json
    ast = cfg.to_dict().get("astrometry") or {}
    ast = {k: v for k, v in ast.items() if k != "source"}
    # stat_edge masks the white light exactly as stat does
    mode = extract.valid_spaxels_mode(cfg)
    payload = {"bands": [[b.key, b.image, b.hdu, bool(b.space)] for b in cfg.bands_list],
               "muse": [cfg.muse.cube, "stat" if mode in extract.STAT_MODES else mode], "astrometry": ast}
    return hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def copy_field_run(ctx):
    """astrometry.source: field -- the offsets of the field-level run, checked and copied."""
    import json
    import shutil
    from markhor.manifest import fingerprint, same_fingerprint
    from markhor.registry import field_run_name
    cfg = ctx.cfg
    field = cfg.target.field
    run_dir = ctx.settings.output_root / field_run_name(field) / "astrometry"
    cmd = "python -m markhor field astrometry {}".format(field)
    manifest = run_dir / "manifest.json"
    if not manifest.exists():
        raise RuntimeError("no field astrometry for {} ({} is missing); run `{}`".format(field, manifest, cmd))
    with open(str(manifest)) as fh:
        man = json.load(fh)
    if man.get("status") != "ok":
        raise RuntimeError("the field astrometry of {} failed ({}); rerun `{}`".format(field, run_dir, cmd))
    mine = field_hash(cfg)
    theirs = (man.get("summary") or {}).get("field_hash")
    if theirs != mine:
        raise RuntimeError("the field astrometry of {} used other images, cube or astrometry settings "
                           "(field hash {} vs this target's {}); rerun `{}`".format(field, theirs, mine, cmd))
    for fp in man.get("inputs") or []:
        if not same_fingerprint(fp, fingerprint(fp["path"])):
            raise RuntimeError("{} changed since the field astrometry of {}; rerun `{}`".format(
                fp["path"], field, cmd))
    copied = []
    for key in ("offsets", "sources", "plot"):
        src = run_dir / ctx.product(key).name
        if src.exists():
            shutil.copyfile(str(src), str(ctx.product(key)))
            copied.append(src.name)
        elif ctx.product(key).exists():
            ctx.product(key).unlink()
    ctx.log.info("copied %s from the field run %s (measured %s)", ", ".join(copied), run_dir,
                 man.get("finished"))
    with open(str(ctx.product("offsets"))) as fh:
        off = json.load(fh)
    summary = {"reference": off.get("reference"), "detect_band": off.get("detect_band"),
               "source": "field", "field_run": str(run_dir), "field_hash": mine,
               "offsets": {k: [round(v["dra_arcsec"], 4), round(v["ddec_arcsec"], 4), v["n_sources"],
                               v["source"]] for k, v in (off.get("offsets") or {}).items() if v}}
    if off.get("muse"):
        m = off["muse"]
        summary["muse"] = [round(m["dra_arcsec"], 4), round(m["ddec_arcsec"], 4), m["n_sources"], m["source"]]
    return summary


def _entry(dra, ddec, dra_err, ddec_err, n, source):
    return OrderedDict([("dra_arcsec", dra), ("ddec_arcsec", ddec), ("dra_err", dra_err),
                        ("ddec_err", ddec_err), ("n_sources", int(n)), ("source", source)])


def run(ctx):
    cfg = ctx.cfg
    acfg = cfg.astrometry
    if acfg.source == "field":
        return copy_field_run(ctx)
    ref = cfg.astrometry_reference
    det = detect_band(cfg)
    ov = overrides(cfg)
    include_muse = bool(acfg.include_muse and cfg.muse.cube)      # no cube (slit / photometry only): no MUSE image
    keys = cfg.band_keys + ([MUSE] if include_muse else [])

    measured, info = {}, {}
    n_muse_invalid = None
    if acfg.compute:
        images = OrderedDict()
        for b in cfg.bands_list:
            data, _, wcs = load_image(b.image, b.hdu)
            images[b.key] = (data, wcs)
        if include_muse:
            ctx.log.info("MUSE white light from %s", cfg.muse.cube)
            data, wcs, n_muse_invalid = muse_image(cfg, log=ctx.log)
            images[MUSE] = (data, wcs)
        cat = ctx.catalog
        has_qso = cat["qso_ra"] is not None and cat["qso_dec"] is not None
        if has_qso:
            ctx.log.info("reference %s, detection on %s; QSO at (%.6f, %.6f) from the %s",
                         ref, det, cat["qso_ra"], cat["qso_dec"], cat["qso_source"])
        else:
            ctx.log.info("reference %s, detection on %s; no quasar position (target.qso): no exclusion",
                         ref, det)
        region, vmasks = None, {}
        if MUSE in images:
            foot = np.isfinite(images[MUSE][0]) & (images[MUSE][0] != 0)
            vmasks[MUSE] = foot
            if str(acfg.region) == "muse":
                region = (foot, images[MUSE][1], float(acfg.region_margin_arcsec))
        elif str(acfg.region) == "muse":
            ctx.log.warning("astrometry.region: muse without the MUSE image: every source is used")
        drift = {k: float(acfg.max_drift_arcsec) for k in images}
        drift[det] = float(acfg.max_drift_detect_arcsec)
        sources, measured, info = A.measure_offsets(
            images, det, ref, qso=(cat["qso_ra"], cat["qso_dec"]) if has_qso else None,
            detect_nsigma=acfg.detect_nsigma, detect_npix=acfg.detect_npix,
            snr_min=acfg.snr_min, exclude_qso_arcsec=acfg.exclude_qso_arcsec,
            min_separation_arcsec=acfg.min_separation_arcsec,
            centroid_box_arcsec=acfg.centroid_box_arcsec,
            centroid_iterations=acfg.centroid_iterations, aperture_arcsec=acfg.aperture_arcsec,
            saturation_frac=acfg.saturation_frac, max_drift_arcsec=drift, region_mask=region,
            valid_masks=vmasks, log=ctx.log)
        del images
        import pandas as pd
        pd.DataFrame(sources).to_csv(str(ctx.product("sources")), index=False)
    else:
        ctx.log.warning("astrometry.compute is false: offsets are astrometry.override, zero elsewhere")
        for key in ("sources", "plot"):         # stale products of an earlier measurement
            if ctx.product(key).exists():
                ctx.product(key).unlink()

    offsets, muse = OrderedDict(), None
    for key in keys:
        m = measured.get(key)
        if key == ref:
            entry = _entry(0.0, 0.0, 0.0, 0.0, m["n"] if m else 0, "reference")
        elif key in ov:
            entry = _entry(ov[key][0], ov[key][1], 0.0, 0.0, 0, "override")
            if m:
                ctx.log.info("%s: override (%+.4f, %+.4f)\" replaces measured (%+.4f, %+.4f)\" "
                             "from %d sources", key, ov[key][0], ov[key][1], m["dra"], m["ddec"], m["n"])
        elif m is None:
            entry = None if key == MUSE else _entry(0.0, 0.0, 0.0, 0.0, 0, "override")
        elif m["n"] < A.MIN_SOURCES or not np.isfinite(m["dra_err"]):
            msg = "{}: only {} usable sources for the offset relative to {}".format(key, m["n"], ref)
            if key != MUSE:
                raise RuntimeError(msg + "; set astrometry.override.{} or relax the cuts".format(key))
            ctx.log.warning(msg + "; muse offset left null")
            entry = None
        else:
            entry = _entry(m["dra"], m["ddec"], m["dra_err"], m["ddec_err"], m["n"], "measured")
        if key == MUSE:
            muse = entry
        else:
            offsets[key] = entry
        if entry is not None:
            ctx.log.info("%-12s dRA cos(dec) = %+.4f +- %.4f\", dDec = %+.4f +- %.4f\"  (N=%d, %s)",
                         key, entry["dra_arcsec"], entry["dra_err"], entry["ddec_arcsec"],
                         entry["ddec_err"], entry["n_sources"], entry["source"])

    checks = muse_space_check(ctx, sources if measured else None, offsets, muse, det)
    ctx.write_json("offsets", OrderedDict([("reference", ref), ("detect_band", det),
                                           ("offsets", offsets), ("muse", muse), ("checks", checks)]))
    if measured:
        plot_offsets(ctx.product("plot"), sources, measured, ref, det, ov, info, cfg, ctx.catalog,
                     log=ctx.log)

    summary = {"reference": ref, "detect_band": det, "source": "target", "field_hash": field_hash(cfg),
               "offsets": {k: [round(v["dra_arcsec"], 4), round(v["ddec_arcsec"], 4),
                               v["n_sources"], v["source"]] for k, v in offsets.items()}}
    if muse is not None:
        summary["muse"] = [round(muse["dra_arcsec"], 4), round(muse["ddec_arcsec"], 4),
                           muse["n_sources"], muse["source"]]
    if info:
        summary.update({"n_detected": info["n_detected"], "n_candidates": info["n_candidates"],
                        "box_pix": {k: v["box_pix"] for k, v in info["pixels"].items()}})
    if n_muse_invalid is not None:
        summary["muse_invalid_spaxels"] = n_muse_invalid
    if checks:
        summary["muse_minus_space"] = checks
    return summary


def muse_space_check(ctx, sources, offsets, muse, space):
    """The MUSE - ``space`` offset measured directly from the centroids, against the one the
    offsets imply (muse minus offsets[space]). MUSE and HST are both tied to Gaia, so a
    difference above astrometry.max_muse_space_arcsec means one of the two chained offsets
    is wrong: the stage fails (or warns, astrometry.muse_space_on_fail: warn)."""
    acfg = ctx.cfg.astrometry
    if sources is None or muse is None or offsets.get(space) is None or "valid_" + MUSE not in sources:
        return None
    d = A.direct_offset(sources, MUSE, space)
    implied = (muse["dra_arcsec"] - offsets[space]["dra_arcsec"],
               muse["ddec_arcsec"] - offsets[space]["ddec_arcsec"])
    diff = float(np.hypot(d["dra"] - implied[0], d["ddec"] - implied[1]))
    rec = OrderedDict([("band", space), ("direct", [d["dra"], d["ddec"]]), ("direct_n", d["n"]),
                       ("direct_err", [d["dra_err"], d["ddec_err"]]), ("implied", list(implied)),
                       ("difference_arcsec", diff), ("max_arcsec", float(acfg.max_muse_space_arcsec))])
    msg = ("MUSE - {}: direct ({:+.3f}, {:+.3f})\" from {} sources, implied by the offsets "
           "({:+.3f}, {:+.3f})\": they differ by {:.3f}\"".format(space, d["dra"], d["ddec"], d["n"],
                                                                  implied[0], implied[1], diff))
    if not diff <= float(acfg.max_muse_space_arcsec):
        if str(acfg.muse_space_on_fail) == "error":
            raise RuntimeError(msg + " > astrometry.max_muse_space_arcsec; the offsets are inconsistent")
        ctx.log.warning(msg)
    else:
        ctx.log.info(msg)
    return rec


# ---------------------------------------------------------------------------
# diagnostic figure
# ---------------------------------------------------------------------------

def plot_offsets(path, sources, measured, ref, det, ov, info, cfg, catalog, log=None):
    """Source map plus one per-source offset scatter per image; usetex with a plain fallback."""
    try:
        _plot_offsets(path, sources, measured, ref, det, ov, info, cfg, catalog, usetex=True)
    except Exception as exc:  # a LaTeX failure must not lose the diagnostic
        if log is not None:
            log.warning("usetex rendering failed (%s); plotting without LaTeX", exc)
        _plot_offsets(path, sources, measured, ref, det, ov, info, cfg, catalog, usetex=False)


def _plot_offsets(path, sources, measured, ref, det, ov, info, cfg, catalog, usetex):
    import matplotlib.pyplot as plt
    from markhor.plots.style import interior_ticks, tex_escape

    keys = [k for k in measured if k != ref]
    ncol = min(4, len(keys) + 1)
    nrow = int(np.ceil((len(keys) + 1) / float(ncol)))
    esc = tex_escape if usetex else (lambda s: str(s))
    arc = r"$''$" if usetex else '"'
    rc = {"text.usetex": usetex, "font.family": "serif", "font.size": 11}
    with plt.rc_context(rc):
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 4.2 * nrow), squeeze=False)
        axes = axes.ravel()

        ax = axes[0]
        ra0, dec0 = float(cfg.target.ra), float(cfg.target.dec)
        cosd = np.cos(np.deg2rad(dec0))
        sx = (np.asarray(sources["ra"]) - ra0) * cosd * 60.0
        sy = (np.asarray(sources["dec"]) - dec0) * 60.0
        used_any = np.zeros(sx.size, dtype=bool)
        for k in keys:
            used_any |= np.asarray(sources["used_" + k], dtype=bool)
        ax.scatter(sx, sy, s=4, c="0.75", lw=0, label="candidates")
        ax.scatter(sx[used_any], sy[used_any], s=6, c="k", lw=0, label="used")
        if catalog["qso_ra"] is not None and catalog["qso_dec"] is not None:
            qx = (catalog["qso_ra"] - ra0) * cosd * 60.0
            qy = (catalog["qso_dec"] - dec0) * 60.0
            ax.add_patch(plt.Circle((qx, qy), cfg.astrometry.exclude_qso_arcsec / 60.0, fill=False,
                                    ls="--", color="C3"))
        ax.plot(0, 0, marker="*", color="C1", ms=12, ls="none", label="target")
        ax.set_aspect("equal", adjustable="datalim")
        ax.invert_xaxis()
        ax.set_xlabel(r"$\Delta\alpha\cos\delta$ [arcmin]" if usetex else "dRA cos(dec) [arcmin]")
        ax.set_ylabel(r"$\Delta\delta$ [arcmin]" if usetex else "dDec [arcmin]")
        ax.set_title("detected on {} ({} candidates)".format(esc(det), info["n_candidates"]))
        ax.legend(loc="lower left", fontsize=8, frameon=False)
        interior_ticks(ax)

        for ax, k in zip(axes[1:], keys):
            m = measured[k]
            dra = np.asarray(sources["dra_" + k], dtype=float)
            ddec = np.asarray(sources["ddec_" + k], dtype=float)
            used = np.asarray(sources["used_" + k], dtype=bool)
            clipped = np.isfinite(dra) & ~used
            ax.scatter(dra[clipped], ddec[clipped], s=10, marker="x", c="0.6", lw=0.8,
                       label="clipped ({})".format(int(clipped.sum())))
            ax.scatter(dra[used], ddec[used], s=8, c="C0", lw=0, alpha=0.6,
                       label="used ({})".format(m["n"]))
            ax.axhline(0, color="0.5", lw=0.6, ls=":")
            ax.axvline(0, color="0.5", lw=0.6, ls=":")
            if m["n"]:
                ax.errorbar(m["dra"], m["ddec"], xerr=m["dra_err"], yerr=m["ddec_err"], color="C3",
                            marker="+", ms=12, mew=2, capsize=3, label="clipped mean")
            if k in ov:
                ax.plot(ov[k][0], ov[k][1], "D", color="C1", ms=7, mfc="none", label="override")
            lim = 1.0
            if used.sum() > 2:
                lim = float(np.clip(4.0 * max(m["dra_std"], m["ddec_std"]), 0.1, 3.0))
            cx, cy = (m["dra"], m["ddec"]) if m["n"] else (0.0, 0.0)
            ax.set_xlim(cx - lim, cx + lim)
            ax.set_ylim(cy - lim, cy + lim)
            ax.set_aspect("equal")
            ax.set_title("{} $-$ {}".format(esc(k), esc(ref)) if usetex else "{} - {}".format(k, ref))
            ax.set_xlabel(r"$\Delta\alpha\cos\delta$ [arcsec]" if usetex else "dRA cos(dec) [arcsec]")
            ax.set_ylabel(r"$\Delta\delta$ [arcsec]" if usetex else "dDec [arcsec]")
            if m["n"]:
                txt = "({:+.3f}, {:+.3f}){}\n$\\pm$({:.3f}, {:.3f}){}\nscatter ({:.2f}, {:.2f}){}".format(
                    m["dra"], m["ddec"], arc, m["dra_err"], m["ddec_err"], arc,
                    m["dra_std"], m["ddec_std"], arc)
                if not usetex:
                    txt = txt.replace("$\\pm$", "+-")
                ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", ha="left", fontsize=9)
            ax.legend(loc="lower right", fontsize=7, frameon=False)
            interior_ticks(ax)
        for ax in axes[len(keys) + 1:]:
            ax.set_visible(False)
        box = ", ".join("{} {}".format(esc(k), v["box_pix"]) for k, v in info["pixels"].items())
        fig.suptitle("offsets relative to {}; centroid box {}{} = [{}] px".format(
            esc(ref), cfg.astrometry.centroid_box_arcsec, arc, box), fontsize=12)
        fig.tight_layout()
        fig.savefig(str(path))
        plt.close(fig)
