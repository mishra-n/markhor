"""The combined summary figure.

Six panels, each drawn by its standalone function in markhor.plots:

    row 1              one postage stamp per band            (cutouts; two rows above
                       MAX_STAMPS_ONE_ROW stamps, the page growing by the second row)
    row 2, left        filter transmission over the SED      (sed)
    row 2, right       environment map + colorbar            (environment)
    row 3, left        emission-line windows                 (lines_panel)
    row 3, right       star-forming main sequence            (sfms)

Port of the pre-markhor figures/make_paper_figure.py, keeping its layout budget and
per-panel font ratios. Authored at SCALE x ApJ full width and meant to be included at
\\textwidth; every size is in *final printed* points, wrapped in pt() to reach the canvas
(see markhor.plots.style).
"""

import math

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from markhor.plots.cutouts import draw_multiband_cutouts
from markhor import optional
# The environment panel belongs to the environment stage, which is not in every distribution.
_environment = optional.maybe("markhor.plots.environment")
draw_environment_panel = getattr(_environment, "draw_environment_panel", None)
draw_environment_size_key = getattr(_environment, "draw_environment_size_key", None)
from markhor.plots.lines_panel import draw_emission_line_panels
from markhor.plots.sed import auto_xlim, band_colors, draw_filter_panel, draw_sed_panel
from markhor.plots.sfms import auto_logm_range, draw_ism_annotation, draw_sfms_panel
from markhor.plots.style import FIG_W, FINAL_H, FINAL_W, SCALE, apj_style, area, pt

# --- layout ----------------------------------------------------------------
# Panel proportions come from the reference mockup; the absolute placement is an inch
# budget down the page, because the mockup is cropped flush to its own axes and leaves
# no room for tick labels or axis titles. Each block gets its own GridSpec at explicit
# fractions: one nested gridspec solved against an hspace loses ~1.2 in of the 6.0 to
# row gaps and makes the stamps non-square.
#
#   0.22 in  cutout band titles
#   1.17 in  stamp row            (the stamps across the full width)
#   0.10 in  gap
#   0.57 in  filter transmission  | environment panel, 2.11 in square,
#   0.04 in  gap (shared x)       | spanning transmission through SED
#   1.50 in  SED                  |
#   0.36 in  SED tick labels + axis label
#   1.75 in  emission-line row    | SFMS
#   0.29 in  tick labels + axis label

L_MARGIN = 0.48      # inches reserved for the left-hand y-axis labels
R_MARGIN = 0.08
COL_GAP = 0.54       # between the left block and the right-hand column
CBAR_ROOM = 0.52     # colorbar + its tick labels + its rotated axis label
# Bottom row, in inches. The emission block starts left of L_MARGIN: its y-tick labels
# are two digits where the SED's are four characters, so it needs less room.
LINE_LEFT = 0.38
LINE_RIGHT = 4.25
LINE_WSPACE = 0.20   # tight enough to widen the cells, loose enough for 4-digit ticks
SFMS_LEFT = 4.75     # leaves ~0.50 in for the SFMS y label + ticks

STAMP_TOP, STAMP_H, STAMP_GAP = 0.22, 1.17, 0.10
STAMP_LEFT, STAMP_WSPACE = 0.10, 0.06
# More stamps than this wrap to a second row (ceil(n / 2) per row, the second centred), with
# its own STAMP_TOP of title room; everything below moves down and the page grows by that much,
# so up to seven bands keep the 7.1 x 6.0 in page.
MAX_STAMPS_ONE_ROW = 7
NO_STAMP_TOP = 0.10     # inches above the filter panel on a page without stamps
TRANS_H, TRANS_GAP, SED_H, SED_BELOW = 0.57, 0.04, 1.50, 0.36
LINE_H = 1.75

# --- per-panel font scale ---------------------------------------------------
# The reference figure is six standalone figures scaled into place, so each panel
# inherits its *own* standalone's font-to-panel ratio (they differ by more than 2x):
# ratio = (panel width here) / (the same axes' width in its standalone). Sizes are then
# standalone_size * ratio, in final printed points.
R_SED = 3.40 / 11.62   # 0.292  transmission + SED (standalone figsize 15x10, fs 30)
R_ENV = 2.11 / 3.28    # 0.644  environment map    (5.2x5.2, labels 15 / ticks 12)
R_LINE = 0.55 / 1.22   # 0.450  emission cell      (8x4, x 16 / y 20 / ticks 14)
R_SFMS = 2.20 / 3.50   # 0.628  SFMS               (4.41x3.06, labels 13 / ticks 10)
R_CUT = 1.06 / 2.98    # 0.356  cutout stamp       (24x4.5, titles 27)
# Exception: the bottom row's *text* follows R_SED, not its own ratio, so the emission
# block is in step with the SED block above it. Marker and line scales keep their own.

LINE_ANNOT_FS = 7.5    # in-panel line labels, sized to fit a ~0.70 in cell
NOTE_H = 0.22          # inches the line row gives up for SummaryData.line_note (two lines of text)
NOTE_FS = 5.6          # its font size (final printed points)
ISM_ANNOT_FS = 6.5     # the ism text box on the SFMS panel (final printed points; legend 7.6)


def _fr_x(inches):
    """Final printed inches -> figure fraction (scale-invariant, so SCALE drops out)."""
    return inches / FINAL_W


def _fr_y_from_top(inches, page_h=FINAL_H):
    return 1.0 - inches / page_h


def stamp_rows(n_stamps):
    """(rows, stamps per row) of the stamp block; (0, 0) without stamps (photometry from a table)."""
    if int(n_stamps) <= 0:
        return 0, 0
    n = max(1, int(n_stamps))
    if n <= MAX_STAMPS_ONE_ROW:
        return 1, n
    return 2, int(math.ceil(n / 2.0))


def stamp_extra(n_stamps):
    """Inches the stamp block adds to the 6.0 in page (0 for one row). Without stamps the block and
    its gap go, and NO_STAMP_TOP inches stay above the filter panel."""
    rows = stamp_rows(n_stamps)[0]
    if rows == 0:
        return NO_STAMP_TOP - (STAMP_TOP + STAMP_H + STAMP_GAP)
    return (rows - 1) * (STAMP_TOP + STAMP_H)


def page_height(n_stamps=6):
    """Final printed page height [in] for ``n_stamps`` stamps."""
    return FINAL_H + stamp_extra(n_stamps)


def stamp_cell(n_stamps):
    """(width, height) [in] of one stamp's cell; the stamp is the square min of the two."""
    rows, ncol = stamp_rows(n_stamps)
    usable = FINAL_W - STAMP_LEFT - R_MARGIN
    return usable / (ncol + STAMP_WSPACE * (ncol - 1)), STAMP_H


def stamp_scale(n_stamps):
    """Font scale of the stamp titles and scale bars: the stamp's side over the six-stamp row's
    (where the sizes were set), at most 1."""
    w, h = stamp_cell(n_stamps)
    w6, h6 = stamp_cell(6)
    return min(1.0, min(w, h) / min(w6, h6))


def line_row_top(n_stamps=6):
    """Top of the emission-line row, inches from the top of the figure."""
    return STAMP_TOP + STAMP_H + STAMP_GAP + TRANS_H + TRANS_GAP + SED_H + SED_BELOW + stamp_extra(n_stamps)


def _stamp_cells(fig, n_stamps, page_h):
    """The stamps' SubplotSpecs: one GridSpec row (<= MAX_STAMPS_ONE_ROW), else two rows of
    ceil(n / 2) cells of the same width, the second row's cells centred under the first's."""
    rows, ncol = stamp_rows(n_stamps)
    if rows == 0:
        return []
    right = 1.0 - _fr_x(R_MARGIN)
    if rows == 1:
        return fig.add_gridspec(
            1, ncol, left=_fr_x(STAMP_LEFT), right=right,
            top=_fr_y_from_top(STAMP_TOP, page_h), bottom=_fr_y_from_top(STAMP_TOP + STAMP_H, page_h),
            wspace=STAMP_WSPACE)
    w, _ = stamp_cell(n_stamps)
    cells = []
    left_count = [ncol, int(n_stamps) - ncol]
    for r, n in enumerate(left_count):
        top = STAMP_TOP + r * (STAMP_TOP + STAMP_H)
        shift = 0.5 * (ncol - n) * w * (1.0 + STAMP_WSPACE)
        gs = fig.add_gridspec(
            1, ncol, left=_fr_x(STAMP_LEFT + shift), right=right + _fr_x(shift),
            top=_fr_y_from_top(top, page_h), bottom=_fr_y_from_top(top + STAMP_H, page_h),
            wspace=STAMP_WSPACE)
        cells += [gs[0, i] for i in range(n)]
    return cells


def build_layout(fig, n_stamps=6, n_lines=5, note_h=0.0, with_env=True):
    """GridSpecs for (stamps, filter+SED, environment, colorbar, lines, SFMS); ``note_h`` inches
    at the top of the line row are left for a note (SummaryData.line_note). The stamps are a
    GridSpec (one row) or a list of SubplotSpecs (two rows); ``fig`` must be
    ``page_height(n_stamps)`` tall. Without the environment panel (``with_env`` false) the
    filter+SED block takes the full width and the environment and colorbar entries are None."""
    left = _fr_x(L_MARGIN)
    page_h = page_height(n_stamps)

    def _fr_y(inches):
        return _fr_y_from_top(inches, page_h)

    # Vertical stops, in inches from the top of the figure.
    extra = stamp_extra(n_stamps)
    y_stamp_bot = STAMP_TOP + STAMP_H + extra
    y_trans_top = y_stamp_bot + STAMP_GAP
    y_sed_bot = y_trans_top + TRANS_H + TRANS_GAP + SED_H
    y_line_top = y_sed_bot + SED_BELOW
    y_line_bot = y_line_top + LINE_H

    # The environment panel is equal-aspect, so give it a square cell -- otherwise
    # apply_aspect() shrinks the axes and strands white space beside the colorbar.
    env_h_in = y_sed_bot - y_trans_top
    env_right_in = FINAL_W - R_MARGIN - CBAR_ROOM
    env_left_in = env_right_in - env_h_in
    col_left = _fr_x(env_left_in)
    left_block_right = _fr_x(env_left_in - COL_GAP) if with_env else 1.0 - _fr_x(R_MARGIN)

    gs_cut = _stamp_cells(fig, n_stamps, page_h)
    gs_sed = fig.add_gridspec(
        2, 1, left=left, right=left_block_right,
        top=_fr_y(y_trans_top), bottom=_fr_y(y_sed_bot),
        height_ratios=[TRANS_H, SED_H], hspace=TRANS_GAP)
    # The bottom row has no colorbar, so it runs the full usable width rather than
    # stopping under the environment panel.
    gs_line = fig.add_gridspec(
        1, max(1, n_lines), left=_fr_x(LINE_LEFT), right=_fr_x(LINE_RIGHT),
        top=_fr_y(y_line_top + note_h), bottom=_fr_y(y_line_bot), wspace=LINE_WSPACE)
    gs_sfms = fig.add_gridspec(
        1, 1, left=_fr_x(SFMS_LEFT), right=1.0 - _fr_x(R_MARGIN),
        top=_fr_y(y_line_top), bottom=_fr_y(y_line_bot))
    if not with_env:
        return gs_cut, gs_sed, None, None, gs_line, gs_sfms
    gs_env = fig.add_gridspec(
        1, 1, left=col_left, right=_fr_x(env_right_in),
        top=_fr_y(y_trans_top), bottom=_fr_y(y_sed_bot))
    gs_cb = fig.add_gridspec(
        1, 1, left=_fr_x(env_right_in + 0.06), right=_fr_x(env_right_in + 0.15),
        top=_fr_y(y_trans_top), bottom=_fr_y(y_sed_bot))
    return gs_cut, gs_sed, gs_env, gs_cb, gs_line, gs_sfms


class SummaryData(object):
    """Everything the summary draws, already loaded from the stage products.

    stamps          [markhor.plots.cutouts.Stamp] in stamp order
    ref_wcs         celestial WCS of the stamp grid
    center          SkyCoord of the target
    z, cosmo        target redshift and cosmology
    sed_panel       sed_products/sed_panel.npz as a dict
    filter_curves   markhor.plots.sed.filter_curves(...) in the fit's filter order
    line_panels     markhor.plots.lines_panel.compute_emission_line_panel_data(...)
    environment     environment/environment.npz as a dict, or None (no environment panel)
    sfr             sfr/sfr.json as a dict
    options         figure_options(cfg)
    ism             ism/ism.json as a dict, or None (no ISM annotation)
    line_note       TeX text on the lines (which a slit spectrum gives, or why there are none),
                    drawn above the line panels or in their place; None: no note (MUSE targets)
    """

    def __init__(self, stamps, ref_wcs, center, z, cosmo, sed_panel, filter_curves,
                 line_panels, environment, sfr, options, ism=None, line_note=None):
        self.stamps = stamps
        self.ref_wcs = ref_wcs
        self.center = center
        self.z = float(z)
        self.cosmo = cosmo
        self.sed_panel = sed_panel
        self.filter_curves = filter_curves
        self.line_note = line_note
        self.line_panels = line_panels
        self.environment = environment
        self.sfr = sfr
        self.options = options
        self.ism = ism


def figure_options(cfg):
    """The config values the summary reads (figure.* and the environment panel's)."""
    f = cfg.figure
    return {
        "stamp_size_kpc": float(f.stamp_size_kpc),
        "circle_radius_kpc": float(f.circle_radius_kpc or 0.0),
        "arcsec_bar": float(f.arcsec_bar or 0.0),
        "scalebar_kpc": float(f.scalebar_kpc or 0.0),
        "env_ticks_kpc": list(f.env_ticks_kpc) if f.env_ticks_kpc else None,
        "sed_xlim": tuple(float(x) for x in f.sed_xlim) if f.get("sed_xlim") else None,
        "sfms_logm_range": tuple(float(x) for x in f.sfms_logm_range),
        "ism_annotation": bool(f.get("ism_annotation", True)),
        "env_half_width_kpc": float(cfg.environment.panel_half_width_kpc),
        "env_dv_kms": float(cfg.environment.colorbar_dv_kms),
    }


def sfms_range(data):
    """The SFMS mass range: figure.sfms_logm_range widened to cover the target."""
    return auto_logm_range(data.options["sfms_logm_range"], (data.sfr or {}).get("logmstar"))


# --- panels ----------------------------------------------------------------

def add_cutouts(fig, gs_cut, data):
    o = data.options
    # titles and scale-bar labels follow the stamp's size (smaller stamps at 7 bands)
    k = stamp_scale(len(data.stamps))
    return draw_multiband_cutouts(
        fig, gs_cut, data.stamps, data.center, data.z, data.cosmo, data.ref_wcs,
        size_kpc=o["stamp_size_kpc"], circle_radius_kpc=o["circle_radius_kpc"],
        arcsec_bar=o["arcsec_bar"], scalebar_kpc=o["scalebar_kpc"],
        title_fs=pt(27 * R_CUT * k), scalebar_fs=pt(27 * R_CUT * k),
        circle_lw=pt(3.0 * R_CUT), title_pad=pt(10 * R_CUT * k))


def sed_xlim(data):
    """figure.sed_xlim when set, else the legacy window widened to every filter curve
    (markhor.plots.sed.auto_xlim)."""
    return data.options.get("sed_xlim") or auto_xlim(data.filter_curves)


def add_sed_and_filters(fig, gs_sed, data):
    ax_filt = fig.add_subplot(gs_sed[0])
    ax_sed = fig.add_subplot(gs_sed[1], sharex=ax_filt)
    # one colour per band (by pivot), shared by the curves and the photometry
    colors = band_colors([c["pivot"] for c in data.filter_curves])
    draw_sed_panel(ax_sed, data.sed_panel, label_fs=pt(30 * R_SED), tick_fs=pt(30 * R_SED),
                   legend_fs=pt(30 * R_SED), ms_scale=pt(R_SED), lw_scale=pt(R_SED),
                   xlim=sed_xlim(data), colors=colors)
    draw_filter_panel(ax_filt, data.filter_curves, label_fs=pt(30 * R_SED),
                      tick_fs=pt(30 * R_SED), letter_fs=pt(30 * R_SED), lw_scale=pt(R_SED),
                      colors=colors)
    plt.setp(ax_filt.get_xticklabels(), visible=False)
    ax_filt.set_xlabel("")
    return ax_filt, ax_sed


def add_environment(fig, gs_env, gs_cb, data):
    o = data.options
    ax = fig.add_subplot(gs_env[0, 0])
    cax = fig.add_subplot(gs_cb[0, 0])
    # The ticks are pinned (figure.env_ticks_kpc): the auto-locator drops to 250 kpc
    # steps at this size and stops short of the panel edge.
    draw_environment_panel(ax, data.environment, cax=cax,
                           half_width_kpc=o["env_half_width_kpc"], dv_kms=o["env_dv_kms"],
                           ticks=o["env_ticks_kpc"], label_fs=pt(15 * R_ENV),
                           tick_fs=pt(12 * R_ENV), annot_fs=pt(12 * R_ENV),
                           ms_scale=area(R_ENV ** 2), lw_scale=pt(R_ENV))
    return ax, cax


def add_emission_lines(fig, gs_line, data):
    panels = data.line_panels
    if not panels:
        return []
    axes = [fig.add_subplot(gs_line[0, 0])]
    axes += [fig.add_subplot(gs_line[0, i], sharey=axes[0]) for i in range(1, len(panels))]
    draw_emission_line_panels(axes, panels, xlabel_fs=pt(30 * R_SED),
                              ylabel_fs=pt(30 * R_SED), tick_fs=pt(30 * R_SED),
                              annot_fs=pt(LINE_ANNOT_FS), lw_scale=pt(R_LINE))
    for ax in axes[1:]:
        plt.setp(ax.get_yticklabels(), visible=False)
    for ax in axes:
        # These cells are only ~0.55 in wide and every label is four digits.
        ax.xaxis.set_major_locator(MaxNLocator(nbins=2, integer=True, steps=[1, 2, 5, 10]))
    return axes


def add_line_note(fig, data, note):
    """The line note: above the line panels, or centred in the empty line row without them."""
    n = len(data.stamps)
    top, page_h = line_row_top(n), page_height(n)
    if data.line_panels:
        fig.text(_fr_x(LINE_LEFT), _fr_y_from_top(top + 0.02, page_h), note, ha="left", va="top",
                 fontsize=pt(NOTE_FS), linespacing=1.15)
    else:
        fig.text(_fr_x(0.5 * (LINE_LEFT + LINE_RIGHT)), _fr_y_from_top(top + 0.5 * LINE_H, page_h), note,
                 ha="center", va="center", fontsize=pt(NOTE_FS + 1.5), linespacing=1.3)


def add_sfms(fig, gs_sfms, data):
    ax = fig.add_subplot(gs_sfms[0, 0])
    draw_sfms_panel(ax, data.sfr, data.z, logm_range=sfms_range(data),
                    label_fs=pt(30 * R_SED), tick_fs=pt(30 * R_SED),
                    legend_fs=pt(26 * R_SED), ms=pt(5 * R_SFMS), lw_scale=pt(R_SFMS),
                    auto_range=False)
    red = data.sfr.get("reddening") if isinstance(data.sfr, dict) else None
    if data.options.get("ism_annotation", True) and (data.ism or red):
        draw_ism_annotation(ax, data.ism, fontsize=pt(ISM_ANNOT_FS), reddening=red)
    return ax


def render_summary(data, out_path, usetex=True, dpi=300):
    """Draw the summary figure from ``data`` (SummaryData) and save it to ``out_path``."""
    with apj_style(usetex=usetex):
        fig = plt.figure(figsize=(FIG_W, page_height(len(data.stamps)) * SCALE))
        try:
            note = getattr(data, "line_note", None)
            with_env = data.environment is not None
            gs_cut, gs_sed, gs_env, gs_cb, gs_line, gs_sfms = build_layout(
                fig, n_stamps=len(data.stamps), n_lines=len(data.line_panels),
                note_h=NOTE_H if (note and data.line_panels) else 0.0, with_env=with_env)
            if data.stamps:
                add_cutouts(fig, gs_cut, data)
            add_sed_and_filters(fig, gs_sed, data)
            if with_env:
                ax_env, _ = add_environment(fig, gs_env, gs_cb, data)
            add_emission_lines(fig, gs_line, data)
            if note:
                add_line_note(fig, data, note)
            add_sfms(fig, gs_sfms, data)
            # The size key is laid out in data coordinates against the panel's final
            # geometry, so it has to come after every axes is positioned.
            if with_env:
                draw_environment_size_key(ax_env, half_width_kpc=data.options["env_half_width_kpc"],
                                          key_fs=pt(11 * R_ENV), ms_scale=area(R_ENV ** 2),
                                          lw_scale=pt(R_ENV))
            fig.savefig(str(out_path), dpi=dpi)
        finally:
            plt.close(fig)
    return out_path
