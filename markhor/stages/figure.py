"""figure: the combined summary figure, <name>_summary.pdf.

Reads only stage products and the target config:

    astrometry/offsets.json        per-band WCS corrections for the stamps
    sed_products/sed_panel.npz     SED panel arrays
    spectrum/spectrum_1d.fits      data in the emission-line windows
    linefit/chain.npz              line model (via markhor.linefit.model.evaluate)
    environment/environment.npz    environment map (when the environment stage is part of the DAG)
    sfr/sfr.json                   main-sequence panel
    ism/ism.json                   optional: metallicity / class text box on the SFMS panel
                                   (figure.ism_annotation); the figure is drawn without it
                                   when the ism stage has not run

and draws them with markhor.plots.summary (PDF; with LaTeX when it is installed, see
markhor.plots.style.tex_available). The line panels are chosen by
figure.line_priority unless figure.line_panels lists them (lines_panel.panel_lines).
"""

import json

import numpy as np

import astropy.units as u
from astropy.coordinates import SkyCoord

from markhor.imaging import load_offsets
from markhor.plots import cutouts, lines_panel, sed, style, summary


class TexFailure(RuntimeError):
    """LaTeX is installed but could not typeset the figure (a missing font or package)."""


def run(ctx):
    usetex = style.tex_available()
    if not usetex:
        ctx.log.info("no LaTeX: the summary is drawn with matplotlib's own text layout")
    try:
        return _run(ctx, usetex)
    except TexFailure as exc:
        # as the other stages' plots: fall back to matplotlib's own text layout. Everything is built
        # again, because the labels were escaped for LaTeX.
        ctx.log.warning("LaTeX could not typeset the summary (%s); drawing it with matplotlib's own text "
                        "layout (MARKHOR_USETEX=0 skips the attempt)", str(exc).strip().splitlines()[0][:200])
        return _run(ctx, False)


def _run(ctx, usetex):
    cfg = ctx.cfg
    log = ctx.log
    style.set_tex(usetex)

    # --- stamps -------------------------------------------------------------
    from markhor.registry import photometry_source
    center = SkyCoord(ra=float(cfg.target.ra) * u.deg, dec=float(cfg.target.dec) * u.deg)
    if photometry_source(cfg) == "table":
        log.info("photometry from a table (photometry_source table): no image stamps")
        stamp_ref, stamps, ref_wcs = None, [], None
    else:
        offsets = load_offsets(ctx.require("astrometry", "offsets"))
        stamp_ref = cfg.figure.stamp_reference or cfg.astrometry_reference
        stamps = cutouts.load_stamps(cfg, offsets)
        ref_wcs = cutouts.reference_wcs(cfg, offsets, stamp_ref)
        uncorrected = [s.key for s in stamps if s.key not in offsets]
        if uncorrected:
            log.warning("no astrometric offset for %s; drawn with the header WCS", uncorrected)

    # --- SED + filters --------------------------------------------------------
    sed_panel = sed.load_sed_panel(ctx.require("sed_products", "panel"))
    sed_bands = sed.sed_band_order(sed_panel, cfg)
    curves = sed.filter_curves(cfg, sed_bands)
    mismatch = sed.band_order_mismatch(sed_panel, curves)
    if mismatch > sed.BAND_ORDER_TOLERANCE:
        log.warning("SED photometry does not line up with the filter curves %s "
                    "(worst |phot_x/pivot - 1| = %.3f): band colours may be mismatched",
                    sed_bands, mismatch)

    # --- emission lines -------------------------------------------------------
    from markhor.registry import applicable
    names, panels, medium = [], [], None
    if applicable("spectrum", cfg):
        spec_path = ctx.require("spectrum", "spectrum")
        wave, flux, err = lines_panel.load_spectrum(spec_path)
        chain = lines_panel.load_chain(ctx.require("linefit", "chain"))
        priority = cfg.figure.get("line_priority")
        names = lines_panel.panel_lines(chain, cfg.figure.line_panels,
                                        priority=list(priority) if priority else None)
        not_fitted = [n for n in names if n not in lines_panel.chain_lines(chain)]
        if not_fitted:
            log.warning("figure.line_panels lists %s, which the line fit does not model", not_fitted)
        medium = str(chain["medium"]) if "medium" in chain else cfg.muse.wave_medium
        panels = lines_panel.compute_emission_line_panel_data(
            wave, flux, err, chain, names, half_width=float(cfg.figure.line_panel_half_width),
            n_samples=int(cfg.figure.line_band_samples), seed=int(cfg.figure.seed), medium=medium)
        _calibrate_relative_panels(ctx, spec_path, panels)
    else:
        log.info("no spectrum (spectrum_source none): no emission-line panels")

    # --- environment + SFMS ---------------------------------------------------
    from markhor.registry import STAGES
    env = None
    if "environment" in STAGES:
        from markhor.plots import environment
        env = environment.load_environment(ctx.require("environment", "data"))
    sfr = ctx.read_json("sfr", "summary") if applicable("sfr", cfg) else _sfr_from_sed(ctx)
    ism = _read_ism(ctx) if cfg.figure.get("ism_annotation", True) else None

    options = summary.figure_options(cfg)
    data = summary.SummaryData(
        stamps=stamps, ref_wcs=ref_wcs, center=center, z=cfg.z, cosmo=ctx.cosmo,
        sed_panel=sed_panel, filter_curves=curves, line_panels=panels, environment=env,
        sfr=sfr, options=options, ism=ism, line_note=_line_note(ctx))
    out = ctx.product("summary")
    try:
        summary.render_summary(data, out, usetex=usetex)
    except Exception as exc:
        if not usetex:
            raise
        raise TexFailure(str(exc))
    log.info("wrote %s", out)

    in_view = None
    if env is not None:
        half = float(cfg.environment.panel_half_width_kpc)
        in_view = [abs(x) <= half and abs(y) <= half
                   for x, y in zip(env["dra_outer_kpc"], env["ddec_outer_kpc"])]
    return {
        "output": str(out),
        "stamps": [s.key for s in stamps],
        "stamp_reference": stamp_ref,
        "sed_bands": sed_bands,
        "sed_xlim": [float(v) for v in summary.sed_xlim(data)],
        "band_order_mismatch": float(mismatch),
        "line_panels": names,
        "line_medium": medium,
        "line_ylim": [float(v) for v in lines_panel.auto_ylim(panels)] if panels else None,
        "n_neighbours_in_view": None if in_view is None else int(sum(in_view)),
        "sfms_logm_range": [float(v) for v in summary.sfms_range(data)],
        "ism_annotation": bool(ism and options["ism_annotation"]),
    }


NOTE_REASONS = (("outside coverage", "not covered"), ("on sky line", "sky line"), ("valid pixels", "masked"),
                ("no usable pixels", "masked"), ("notch", "notch"))


def _note_name(name):
    """A line's short TeX name for the note: H$\alpha$, [OIII]5008, ..."""
    greek = {"Halpha": r"H$\alpha$", "Hbeta": r"H$\beta$", "Hgamma": r"H$\gamma$", "Hdelta": r"H$\delta$"}
    if name in greek:
        return greek[name]
    ion, _, wl = str(name).partition("_")
    return "[{}]{}".format(ion, wl) if ion.startswith(("O", "N", "S", "Ne", "Ar")) else "{}{}".format(ion, wl)


def _join_doublets(names):
    """'[OIII]4960, [OIII]5008' -> '[OIII]4960,5008' (same ion, in order)."""
    out = []
    for n in names:
        ion, _, wl = n.partition("]")
        if out and wl and out[-1].startswith(ion + "]"):
            out[-1] += "," + wl
        else:
            out.append(n)
    return out


def _line_note(ctx):
    """Which lines a slit spectrum gives (fitted; dropped, by reason), or why a photometry-only
    target has none -- for the summary figure (None for MUSE targets, whose panels say it)."""
    from markhor.registry import spectrum_source
    from markhor.plots.style import tex_escape
    cfg = ctx.cfg
    src = spectrum_source(cfg)
    if src == "muse":
        return None
    named = bool(cfg.slit.get("instrument"))        # False: a 1-D spectrum of no named instrument, or none
    inst = tex_escape(str(cfg.slit.get("instrument") or "slit").replace("_", " "))
    mask = tex_escape(str(cfg.slit.get("mask") or ""))
    if src == "none" and not named:
        return "Photometry only: no spectrum, no emission lines"
    if src == "none":
        return "No {} spectrum of this galaxy on local disk{}:\nphotometry only, no emission lines".format(
            inst, " (mask {})".format(mask) if mask else "")
    lf = ctx.read_json("linefit", "summary")
    scale_note = ""
    p = ctx.optional("sed_products", "calib")
    if p is not None:
        with np.load(str(p), allow_pickle=False) as d:
            if "scale_measured" in d.files and not bool(d["scale_measured"]):
                scale_note = " [no flux scale: continuum too faint for EWs; axes indicative, no line SFR]"
    fitted = _join_doublets([_note_name(n) for n in (lf.get("lines") or [])])
    by_reason = {}
    for n, why in (lf.get("dropped") or {}).items():
        short = next((s for k, s in NOTE_REASONS if k in str(why)), " ".join(str(why).split()[:2]))
        by_reason.setdefault(short, []).append(_note_name(n))
    dropped = "; ".join("{}: {}".format(k, ", ".join(_join_doublets(v))) for k, v in by_reason.items())
    tail = ("not fitted -- " + dropped) if dropped else ""
    if not named:
        import textwrap
        first = "1-D spectrum{} -- lines fitted: {}".format(scale_note, ", ".join(fitted) or "none")
        return "\n".join(textwrap.wrap(first, 92) + ([tail] if tail else []))
    return "{} {} slit spectrum{} -- lines fitted: {}\n{}".format(
        inst, mask, scale_note, ", ".join(fitted) or "none", tail)


def _calibrate_relative_panels(ctx, spec_path, panels):
    """A relatively calibrated (slit) spectrum's line panels on the calibrated scale: data, band
    and best fit times the median calibration of the panel's line as calib_lines applied it (per
    line under slit_calib.line_scale per_line), else sed_products/calib_samples.npz's at the line."""
    from astropy.io import fits
    from markhor.sed.calib import calib_factor, load_calib
    hdr = fits.getheader(str(spec_path), "SPECTRUM")
    if str(hdr.get("FLUXCAL", "")).strip() != "relative" or not panels:
        return
    path = ctx.require("sed_products", "calib")
    coefs, domain, frame = load_calib(path)
    with np.load(str(path), allow_pickle=False) as d:
        measured = bool(d["scale_measured"]) if "scale_measured" in d.files else True
        k_med = float(d["k_median"]) if "k_median" in d.files else None
    per_line = {}
    post = ctx.optional("calib_lines", "posteriors")
    if measured and post is not None:
        with np.load(str(post), allow_pickle=False) as d:
            if "line_scale_mode" in d.files:
                per_line = {str(n): float(np.median(d["calib"][:, j])) for j, n in enumerate(d["lines"])}
    for p in panels:
        # without a measured scale the lines stay relative; the panels show them at the (noisy)
        # median scale so the axis is indicative (the note says so)
        if p.get("name") in per_line:
            c = per_line[p["name"]]
        elif measured or k_med is None:
            c = float(np.median(calib_factor(coefs, domain, [p["center"]], **frame)))
        else:
            c = k_med
        for key in ("flux_win", "err_win", "p155", "p845", "best_fit"):
            p[key] = np.asarray(p[key], dtype=float) * c
    ctx.log.info("slit spectrum: line panels scaled by the calibration at each line")


def _sfr_from_sed(ctx):
    """The SFMS panel's sfr dict without a line SFR (spectrum_source none): the SED values."""
    from markhor import sfr as S
    ss = ctx.read_json("sed_products", "summary")
    rel = str(ctx.cfg.sfr.get("main_sequence") or "boogaard2018")
    p = S.main_sequence_params(rel)
    ms = {"relation": rel, "sigma": float(p["sigma"]),
          "coefficients": {k: p[k] for k in ("a", "b", "c", "logm0", "z0")}}
    return {"logmstar": ss.get("logmstar"), "logsfr_sed": ss.get("logsfr"), "main_sequence": ms}


def _read_ism(ctx):
    """ism/ism.json, or None when the ism stage has not run (or wrote something unreadable)."""
    p = ctx.optional("ism", "summary")
    if p is None:
        ctx.log.info("no ism/ism.json: the SFMS panel is drawn without the ISM annotation")
        return None
    try:
        with open(str(p)) as fh:
            return json.load(fh)
    except (IOError, OSError, ValueError) as exc:
        ctx.log.warning("could not read %s (%s); no ISM annotation", p, exc)
        return None
