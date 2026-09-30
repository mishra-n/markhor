"""photometry: SExtractor-segment photometry of the target in every band, dereddened.

Writes phot_raw.csv (docs/products.md) and phot_diagnostic.pdf (each band's cutout with
the segment that was summed and the background pixels).

Every band is measured twice over: as AB magnitudes (nan when the flux is <= 0) and as
signed flux densities in uJy on the same calibration (markhor.photometry.count_rate_to_fnu),
which keep a non-detection as flux +- error. Dereddening is mag - A_lambda, i.e. the flux
times 10^(0.4 A_lambda).
"""

from collections import OrderedDict

import numpy as np

from markhor.cosmo import arcsec_per_kpc
from markhor.imaging import corrected_wcs, load_image, load_offsets, target_segmap
from markhor.photometry import galactic_extinction, segment_photometry

FLUX_COLUMNS = ["fnu_ujy", "fnu_ujy_err", "fnu_dered_ujy", "fnu_dered_ujy_err"]
COLUMNS = (["band", "label", "image", "segment_id", "npix", "bkg_per_pix", "flux", "flux_err",
            "mag_ab", "mag_ab_err", "a_lambda", "a_lambda_source", "mag_ab_dered",
            "mag_ab_dered_err"] + FLUX_COLUMNS + ["dra_arcsec", "ddec_arcsec", "note"])


def deredden_flux(fnu, fnu_err, a_lambda):
    """(f, err) x 10^(0.4 A_lambda): the flux with Galactic extinction removed (mag - A)."""
    k = 10.0 ** (0.4 * float(a_lambda))
    return fnu * k, fnu_err * k


def phot_row(band, res, seg_id, a_lambda, a_source, dra, ddec):
    """One phot_raw.csv row from a segment_photometry result."""
    fnu_dered, fnu_dered_err = deredden_flux(res["fnu_ujy"], res["fnu_ujy_err"], a_lambda)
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
    ])


def run(ctx):
    import pandas as pd

    cfg = ctx.cfg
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
    rows, stamps = [], []
    for band in cfg.bands_list:
        data, header, wcs = load_image(band.image, band.hdu)
        dra, ddec = offsets.get(band.key, (0.0, 0.0)) if pcfg.apply_astrometry else (0.0, 0.0)
        # The segmentation map lives on the astrometric reference frame, and offsets.json
        # says how far this band's WCS places objects from that frame (band minus
        # reference). corrected_wcs removes it, so this band's pixel -> sky lands in the
        # reference frame; the segment's sky footprint is then reprojected onto the pixels
        # that actually hold its light.
        wcs = corrected_wcs(wcs, dra, ddec)
        res = segment_photometry(data, header, wcs, seg_data, seg_wcs, seg_id, ra, dec,
                                 size_arcsec, band.flux_method, band.mag_method, band.zp,
                                 clip_sigma=pcfg.bkg_clip_sigma, bkg_seed=int(pcfg.bkg_seed))
        del data
        catalog_a = ctx.catalog["a_lambda"] if (source == "catalog" and band.a_lambda is None) else None
        a_lambda, a_source = galactic_extinction(band, source, catalog_a)
        row = phot_row(band, res, seg_id, a_lambda, a_source, dra, ddec)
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

    table = pd.DataFrame(rows, columns=COLUMNS)
    table.to_csv(str(ctx.product("table")), index=False)
    plot_stamps(ctx.product("plot"), stamps, seg_id, cfg, size_arcsec, bool(pcfg.apply_astrometry),
                log=ctx.log)
    return {"segment_id": seg_id, "aperture_arcsec": cfg.segmap.aperture_arcsec,
            "apply_astrometry": bool(pcfg.apply_astrometry),
            "mag_ab": {r["band"]: round(float(r["mag_ab"]), 4) for r in rows},
            "mag_ab_dered": {r["band"]: round(float(r["mag_ab_dered"]), 4) for r in rows},
            "fnu_dered_ujy": {r["band"]: sig_figs(r["fnu_dered_ujy"]) for r in rows},
            "fnu_dered_ujy_err": {r["band"]: sig_figs(r["fnu_dered_ujy_err"]) for r in rows}}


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
