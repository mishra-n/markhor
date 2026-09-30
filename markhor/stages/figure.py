"""figure: the combined summary figure, <name>_summary.pdf.

Reads only stage products and the target config:

    astrometry/offsets.json        per-band WCS corrections for the stamps
    sed_products/sed_panel.npz     SED panel arrays
    spectrum/spectrum_1d.fits      data in the emission-line windows
    linefit/chain.npz              line model (via markhor.linefit.model.evaluate)
    environment/environment.npz    environment map
    sfr/sfr.json                   main-sequence panel
    ism/ism.json                   optional: metallicity / class text box on the SFMS panel
                                   (figure.ism_annotation); the figure is drawn without it
                                   when the ism stage has not run

and draws them with markhor.plots.summary (usetex, PDF). The line panels are chosen by
figure.line_priority unless figure.line_panels lists them (lines_panel.panel_lines).
"""

import json

import astropy.units as u
from astropy.coordinates import SkyCoord

from markhor.imaging import load_offsets
from markhor.plots import cutouts, environment, lines_panel, sed, summary


def run(ctx):
    cfg = ctx.cfg
    log = ctx.log

    # --- stamps -------------------------------------------------------------
    offsets = load_offsets(ctx.require("astrometry", "offsets"))
    stamp_ref = cfg.figure.stamp_reference or cfg.astrometry_reference
    stamps = cutouts.load_stamps(cfg, offsets)
    ref_wcs = cutouts.reference_wcs(cfg, offsets, stamp_ref)
    center = SkyCoord(ra=float(cfg.target.ra) * u.deg, dec=float(cfg.target.dec) * u.deg)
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
    wave, flux, err = lines_panel.load_spectrum(ctx.require("spectrum", "spectrum"))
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

    # --- environment + SFMS ---------------------------------------------------
    env = environment.load_environment(ctx.require("environment", "data"))
    sfr = ctx.read_json("sfr", "summary")
    ism = _read_ism(ctx) if cfg.figure.get("ism_annotation", True) else None

    options = summary.figure_options(cfg)
    data = summary.SummaryData(
        stamps=stamps, ref_wcs=ref_wcs, center=center, z=cfg.z, cosmo=ctx.cosmo,
        sed_panel=sed_panel, filter_curves=curves, line_panels=panels, environment=env,
        sfr=sfr, options=options, ism=ism)
    out = ctx.product("summary")
    summary.render_summary(data, out)
    log.info("wrote %s", out)

    half = float(cfg.environment.panel_half_width_kpc)
    in_view = [abs(x) <= half and abs(y) <= half
               for x, y in zip(env["dra_outer_kpc"], env["ddec_outer_kpc"])]
    return {
        "output": str(out),
        "stamps": [s.key for s in stamps],
        "stamp_reference": stamp_ref,
        "sed_bands": sed_bands,
        "band_order_mismatch": float(mismatch),
        "line_panels": names,
        "line_medium": medium,
        "line_ylim": [float(v) for v in lines_panel.auto_ylim(panels)] if panels else None,
        "n_neighbours_in_view": int(sum(in_view)),
        "sfms_logm_range": [float(v) for v in summary.sfms_range(data)],
        "ism_annotation": bool(ism and options["ism_annotation"]),
    }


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
