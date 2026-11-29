"""Multiband postage stamps on one reference grid: the summary figure's top row.

Port of the pre-markhor photometry/photometry_plotting.py: draw_multiband_cutouts, as the
paper figure called it (reference-WCS mode, astrometric correction on, no segmentation
overlay). Differences from the pre-markhor code:

* images, labels, the reference band and every size come from the target config;
* the per-band WCS correction comes from astrometry/offsets.json (markhor.imaging.
  corrected_wcs, the same CRVAL shift as get_corrected_wcs) and is also applied to the
  reference band, which is a no-op when the reference is the astrometric reference;
* the physical scale bar length is ``figure.scalebar_kpc`` (was a literal 20 kpc);
* a band that does not cover the target gets an empty, titled stamp instead of an error;
* the stamp titles are short, filter then instrument ('$g$ HSC', 'F814W';
  markhor.plots.style.short_title), so ten of them fit.
"""

import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.nddata import Cutout2D, NoOverlapError
from astropy.visualization import ImageNormalize, ZScaleInterval
from astropy.wcs.utils import proj_plane_pixel_scales
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

from markhor.cosmo import arcsec_per_kpc
from markhor.imaging import corrected_wcs, load_image
from markhor.plots.style import short_title


class Stamp(object):
    """One band's image, ready to draw: data plus its astrometry-corrected WCS; ``title``
    (default: the label) heads the stamp."""

    def __init__(self, key, label, data, wcs, title=None):
        self.key = key
        self.label = label
        self.data = data
        self.wcs = wcs
        self.title = title if title is not None else label

    def __repr__(self):
        return "Stamp({}, shape={})".format(self.key, np.shape(self.data))


def _offset(offsets, key):
    if not offsets or key not in offsets:
        return 0.0, 0.0
    return offsets[key]


def load_stamps(cfg, offsets=None, keys=None):
    """Stamps for ``keys`` (default ``cfg.stamp_order``), WCS corrected by ``offsets``.

    ``offsets`` is ``markhor.imaging.load_offsets(astrometry/offsets.json)``; a band it
    does not list is left uncorrected, as get_corrected_wcs did for unknown bands.
    """
    keys = cfg.stamp_order if keys is None else list(keys)
    out = []
    for key in keys:
        band = cfg.band(key)
        data, _, wcs = load_image(band.image, band.hdu)
        dra, ddec = _offset(offsets, key)
        out.append(Stamp(key, band.label, data, corrected_wcs(wcs, dra, ddec),
                         title=short_title(band.label, key)))
    return out


def reference_wcs(cfg, offsets=None, key=None):
    """Celestial WCS of the stamp grid: figure.stamp_reference, else astrometry.reference."""
    if key is None:
        key = cfg.figure.stamp_reference or cfg.astrometry_reference
    band = cfg.band(key)
    _, _, wcs = load_image(band.image, band.hdu)
    dra, ddec = _offset(offsets, key)
    return corrected_wcs(wcs, dra, ddec).celestial


def _hide_axes_decorations(ax):
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.tick_params(axis="both", which="both", length=0)
    if hasattr(ax, "coords"):
        for coord in ax.coords:
            coord.set_ticklabel_visible(False)
            coord.set_ticks_visible(False)
            coord.set_axislabel("")


def draw_multiband_cutouts(fig, cells, stamps, center, z, cosmo, ref_wcs, *,
                           size_kpc=50.0, circle_radius_kpc=8.0, arcsec_bar=2.0,
                           scalebar_kpc=20.0, cmap="Greys", title_fs=27, title_pad=10,
                           scalebar_fs=27, circle_lw=3.0):
    """Draw one stamp per entry of ``stamps`` into ``cells`` (indexable SubplotSpecs).

    The stamps need WCSAxes, so this takes a figure plus cells rather than ready-made
    axes. Every stamp is drawn on ``ref_wcs``, centred on ``center`` (a SkyCoord),
    ``size_kpc`` on a side, with a dash-dotted ``circle_radius_kpc`` circle; the last
    stamp carries a ``scalebar_kpc`` bar (upper right) and an ``arcsec_bar`` bar (lower
    right). The ``*_fs``/``*_lw`` defaults are the standalone figure's sizes.
    """
    if not isinstance(center, SkyCoord):
        center = SkyCoord(ra=center[0] * u.deg, dec=center[1] * u.deg)
    as_per_kpc = arcsec_per_kpc(cosmo, z)
    size_arcsec = size_kpc * as_per_kpc

    arcsec_per_pix = float(np.mean(proj_plane_pixel_scales(ref_wcs))) * 3600.0
    size_pix = max(2, int(np.round(size_arcsec / arcsec_per_pix)))
    cx, cy = ref_wcs.world_to_pixel(center)
    cx, cy = float(cx), float(cy)
    half = size_pix / 2.0

    n = len(stamps)
    axes = []
    for idx, stamp in enumerate(stamps, start=1):
        ax = fig.add_subplot(cells[idx - 1], projection=ref_wcs)
        try:
            # Cut 1.5x the view so the reprojected image still fills the window after
            # any rotation or shift between the band and the reference grid
            # (photometry_plotting.py:149).
            cutout = Cutout2D(stamp.data, position=center,
                              size=(1.5 * size_arcsec * u.arcsec, 1.5 * size_arcsec * u.arcsec),
                              wcs=stamp.wcs, mode="partial", fill_value=np.nan)
        except NoOverlapError:
            cutout = None
        if cutout is not None:
            norm = ImageNormalize(cutout.data, interval=ZScaleInterval())
            ax.imshow(cutout.data, origin="lower", cmap=cmap, norm=norm,
                      transform=ax.get_transform(cutout.wcs))
        else:
            ax.text(0.5, 0.5, "no coverage", transform=ax.transAxes, ha="center",
                    va="center", color="0.4", fontsize=0.5 * title_fs)
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)

        ax.set_title(stamp.title, fontsize=title_fs, pad=title_pad)
        _hide_axes_decorations(ax)

        if idx == n:
            _add_scalebars(ax, as_per_kpc, arcsec_per_pix, scalebar_kpc, arcsec_bar, scalebar_fs)

        if circle_radius_kpc:
            radius_pix = circle_radius_kpc * as_per_kpc / arcsec_per_pix
            ax.add_patch(Circle((cx, cy), radius_pix, edgecolor="red", facecolor="none",
                                lw=circle_lw, linestyle="-.", zorder=10))
        axes.append(ax)
    return axes


def _add_scalebars(ax, as_per_kpc, arcsec_per_pix, scalebar_kpc, arcsec_bar, fontsize):
    fontprops = FontProperties(size=fontsize)
    # Bar/label gap in points. The default (2) lets the double-prime of the arcsec label
    # touch its bar. The kpc label's text box carries ~1.4 pt more headroom above its
    # glyphs than the arcsec one, so the arcsec bar needs a slightly larger sep to
    # render an equal *visible* gap (photometry_plotting.py:214-220).
    label_sep = 5
    arcsec_label_sep = label_sep + 1.4
    if scalebar_kpc:
        ax.add_artist(AnchoredSizeBar(
            ax.transData, scalebar_kpc * as_per_kpc / arcsec_per_pix,
            r"${:g} \rm \, kpc$".format(scalebar_kpc), loc="upper right", pad=0.5,
            sep=label_sep, color="red", frameon=False, size_vertical=0.3, prop=fontprops))
    if arcsec_bar:
        ax.add_artist(AnchoredSizeBar(
            ax.transData, arcsec_bar / arcsec_per_pix, r"${:g}''$".format(arcsec_bar),
            loc="lower right", pad=0.5, sep=arcsec_label_sep, color="red", frameon=False,
            size_vertical=0.3, prop=fontprops))
