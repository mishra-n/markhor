"""SED panel and filter-transmission panel.

Port of the drawing half of the pre-markhor bagpipes_plot_helpers.py (draw_sed_panel,
draw_filter_panel). The SED panel draws sed_products/sed_panel.npz, which holds the same
arrays as the pre-markhor derived/sed_panel_data.npz; nothing here needs bagpipes.

The filter panel reads the target's band filter curves (markhor.filters); it never
regenerates them. Curve ``j`` and photometric point ``phot_idx == j`` take colour ``j`` of
``band_colors`` (one explicit colour per band, blue to red by pivot wavelength, never grey:
grey is the model), so the curves must be passed in the order of the bagpipes filter list
that ``phot_idx`` indexes (``sed_band_order``).

Photometry below S/N 2 (a non-detection fitted as flux +- error, bagpipes.photometry: flux)
is drawn as a 2 sigma upper limit, a downward arrow from max(f, 0) + 2 sigma
(``photometry_limits``). The S/N is sed_panel.npz's optional ``phot_snr``, else
phot_y / phot_err. A band switched off for the target (error > SWITCHED_OFF_RATIO x |flux|,
an error inflated by x1e6) is not drawn and does not set the y range (``switched_off``).
"""

import math
import re

import numpy as np
import matplotlib as mpl
from matplotlib.colors import to_hex, to_rgb
from matplotlib.ticker import NullFormatter, ScalarFormatter

from markhor.filters import load_filter
from markhor.plots.style import filter_letter, interior_ticks, tex_escape

FLUX_UNIT = 1e-18
# candidate x ticks, thinned to the window by ``sed_ticks`` (the first nine are the legacy set)
SED_XTICKS = [4000, 5000, 6000, 7000, 8000, 10000, 12000, 15000, 20000, 3000, 2500, 30000, 40000]
TICK_PRIORITY = [10000, 5000, 20000, 3000, 4000, 6000, 8000, 15000, 7000, 12000, 30000, 2500, 40000]
TICK_MIN_DEX = 0.055 / math.log10(20000.0 / 3800.0)   # closest ticks, as a fraction of the window
SED_XLIM_BASE = (3800.0, 20000.0)    # the auto window covers at least this (the legacy window) ...
SED_XLIM_CLAMP = (2000.0, 50000.0)   # ... and at most this
CURVE_EDGE = 0.05                    # a curve's extent: where it exceeds this fraction of its peak
XLIM_PAD_DEX = 0.02                  # padding beyond the outermost curve edges
NIR_EDGE = 10000.0                   # the SED legend stays blueward of this ...
LEGEND_SCALE = 0.85                  # ... at this fraction of legend_fs
SWITCHED_OFF_RATIO = 100.0           # error > this x |flux|: a band switched off for the target
# one colour per band, blue to red; ``band_colors`` takes evenly spaced entries (interpolates
# beyond ten bands). Saturated hues only: grey is the model's colour.
BAND_RAMP = ["#5e3c99", "#2a50d0", "#1a8fd0", "#0f9f96", "#2a9d2a", "#86a01a", "#d49a00",
             "#f07a12", "#d62728", "#8b1a2b"]
UPPER_LIMIT_SNR = 2.0      # photometry below this S/N is drawn as an upper limit ...
UPPER_LIMIT_NSIGMA = 2.0   # ... at max(f, 0) + this many sigma
UPPER_LIMIT_ARROW = 0.08   # arrow length, as a fraction of the panel's y range
FLAMBDA_LABEL = r"$f_\lambda / 10^{-18}\ \mathrm{erg\ s^{-1}\ cm^{-2}\ \AA^{-1}}$"
LAMBDA_LABEL = r"$\lambda_{\rm obs} / \mathrm{\AA}$"


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------

def load_sed_panel(path):
    """sed_panel.npz as a plain dict (0-d arrays become Python scalars / str)."""
    with np.load(str(path), allow_pickle=False) as npz:
        out = {}
        for k in npz.files:
            v = npz[k]
            out[k] = v.item() if v.ndim == 0 else np.array(v)
    return out


BAND_ORDER_TOLERANCE = 0.02   # |phot_x / pivot - 1| for a photometric point to match a curve


def _fill(order, keys):
    """``order`` with its empty slots given the unused ``keys``, in config order."""
    rest = iter(k for k in keys if k not in order)
    return [k for k in (k if k is not None else next(rest, None) for k in order)
            if k is not None]


def sed_band_order(d, cfg, tolerance=BAND_ORDER_TOLERANCE):
    """Band keys in the order ``phot_idx`` indexes (the fit's filter list).

    From the npz when it says: ``phot_bands`` (the band of each photometric point, as
    sed_products writes it) or a full ``bands`` list. Otherwise the target's SED bands
    in config order (the order sed_fit hands bagpipes) -- unless the photometry's
    wavelengths contradict that but pick out one band each by nearest pivot, in which
    case that order. Bands without a photometric point fill the free slots.
    """
    keys = list(cfg.sed_band_keys)
    if "bands" in d:
        return [str(b) for b in np.atleast_1d(d["bands"])]
    if "phot_x" not in d or not np.size(d["phot_idx"]):
        return keys
    pairs = [(float(x), int(i)) for x, i in zip(np.atleast_1d(d["phot_x"]),
                                                  np.atleast_1d(d["phot_idx"]))]
    order = [None] * max(len(keys), 1 + max(i for _, i in pairs))
    if "phot_bands" in d:
        for (_, i), b in zip(pairs, np.atleast_1d(d["phot_bands"])):
            order[i] = str(b)
        return _fill(order, keys)

    pivots = {k: load_filter(cfg.band(k).filter_curve, name=k).pivot for k in keys}

    def rel(x, k):
        return abs(x / pivots[k] - 1.0)

    if all(i < len(keys) and rel(x, keys[i]) <= tolerance for x, i in pairs):
        return keys
    for x, i in pairs:
        order[i] = min(keys, key=lambda k: rel(x, k))
    matched = [k for k in order if k is not None]
    if (len(set(matched)) != len(matched)
            or any(rel(x, order[i]) > tolerance for x, i in pairs)):
        return keys
    return _fill(order, keys)


def short_band_label(label, key):
    """The band's letter for the filter panel: the last $...$ group of its stamp label
    ('LDSS3 $g$' -> '$g$', 'HST ACS $F814W$' -> '$F814W$'), which reproduces the
    pre-markhor FILTER_LABELS map; labels without math fall back to roman text."""
    groups = re.findall(r"\$[^$]+\$", str(label or ""))
    if groups:
        return groups[-1]
    return r"$\mathrm{{{}}}$".format(tex_escape(label or key))


def filter_curves(cfg, keys):
    """[{key, wave, trans, label, space, pivot}] for ``keys``, from the band filter curves.

    ``label`` is the band's ``figure_label`` when set, else its filter letter, with the
    instrument as a subscript when two bands share the letter ('$g_{\\rm HSC}$',
    '$g_{\\rm DECam}$'; markhor.plots.style.filter_letter)."""
    bands = [cfg.band(k) for k in keys]
    letters = [filter_letter(b.label, k) for b, k in zip(bands, keys)]
    out = []
    for key, band, letter in zip(keys, bands, letters):
        f = load_filter(band.filter_curve, name=key)
        out.append({"key": key, "wave": f.wave, "trans": f.trans,
                    "label": filter_letter(band.label, key, tagged=letters.count(letter) > 1,
                                           figure_label=band.get("figure_label")),
                    "space": bool(band.space), "pivot": f.pivot})
    return out


def band_colors(pivots):
    """One colour per band (hex, in the order of ``pivots``): BAND_RAMP spread blue to red
    over the bands sorted by pivot wavelength; distinct, never grey, no wrap."""
    pivots = [float(p) for p in pivots]
    n = len(pivots)
    if not n:
        return []
    ramp = np.array([to_rgb(c) for c in BAND_RAMP])
    pos = np.linspace(0.0, len(BAND_RAMP) - 1.0, n) if n > 1 else np.array([0.0])
    if n <= len(BAND_RAMP):
        pos = np.round(pos)
    cols = []
    for p in pos:
        i = int(min(math.floor(p), len(BAND_RAMP) - 2))
        t = p - i
        cols.append(to_hex((1.0 - t) * ramp[i] + t * ramp[i + 1]))
    rank = np.argsort(np.argsort(pivots, kind="stable"), kind="stable")
    return [cols[r] for r in rank]


def curve_extent(wave, trans, edge=CURVE_EDGE):
    """(lo, hi) wavelengths where a filter curve exceeds ``edge`` of its peak."""
    wave, trans = np.asarray(wave, dtype=float), np.asarray(trans, dtype=float)
    ok = np.isfinite(trans) & (trans >= edge * np.nanmax(trans))
    return float(np.min(wave[ok])), float(np.max(wave[ok]))


def auto_xlim(curves, base=SED_XLIM_BASE, clamp=SED_XLIM_CLAMP, pad_dex=XLIM_PAD_DEX):
    """The SED window: ``base`` widened to every curve's CURVE_EDGE extent (padded by
    ``pad_dex``), within ``clamp``."""
    lo, hi = base
    for c in curves or []:
        a, b = curve_extent(c["wave"], c["trans"])
        lo, hi = min(lo, a * 10 ** -pad_dex), max(hi, b * 10 ** pad_dex)
    return max(lo, clamp[0]), min(hi, clamp[1])


def sed_ticks(xlim, candidates=SED_XTICKS, priority=TICK_PRIORITY, min_frac=TICK_MIN_DEX):
    """The x ticks inside ``xlim``, thinned so no two are closer than ``min_frac`` of the
    (log) window, keeping the rounder ones first (TICK_PRIORITY); the legacy window keeps
    the legacy ticks."""
    lo, hi = float(xlim[0]), float(xlim[1])
    span = math.log10(hi / lo)
    inside = [t for t in priority if lo <= t <= hi]
    inside += [t for t in candidates if lo <= t <= hi and t not in inside]
    kept = []
    for t in inside:
        if all(abs(math.log10(t / k)) >= min_frac * span - 1e-9 for k in kept):
            kept.append(t)
    return sorted(kept)


def switched_off(d, ratio=SWITCHED_OFF_RATIO):
    """True for the photometric points of a sed_panel dict whose error exceeds ``ratio`` x
    |flux|: bands switched off for the target (error x 1e6), not drawn."""
    y = np.atleast_1d(np.asarray(d["phot_y"], dtype=float))
    err = np.atleast_1d(np.asarray(d["phot_err"], dtype=float))
    with np.errstate(invalid="ignore"):
        return np.isfinite(err) & (err > ratio * np.abs(y))


def _point_colors(d, colors=None):
    """{phot_idx: colour}: ``colors[phot_idx]`` when given (``band_colors`` of the filter
    curves), else ``band_colors`` of the points' own wavelengths."""
    idxs = [int(i) for i in np.atleast_1d(d["phot_idx"])]
    if colors is not None:
        return {i: colors[i] for i in set(idxs) if i < len(colors)}
    uniq = sorted(set(idxs))
    xs = [float(np.median([x for x, j in zip(np.atleast_1d(d["phot_x"]), idxs) if j == i])) for i in uniq]
    return dict(zip(uniq, band_colors(xs)))


def band_order_mismatch(d, curves):
    """Largest |phot_x / pivot - 1| between each photometric point and the curve its
    ``phot_idx`` selects (bagpipes' effective wavelengths sit within ~1% of the pivots);
    a large value means the curve order does not match the fit's filter order."""
    if "phot_x" not in d or not curves:
        return 0.0
    worst = 0.0
    for x, i in zip(np.atleast_1d(d["phot_x"]), np.atleast_1d(d["phot_idx"])):
        i = int(i)
        if i >= len(curves):
            return np.inf
        worst = max(worst, abs(float(x) / curves[i]["pivot"] - 1.0))
    return worst


# ---------------------------------------------------------------------------
# drawing
# ---------------------------------------------------------------------------

def _clip_errs(lo, hi):
    """Error-bar half-lengths for a MAP point against its 16-84 posterior interval.

    The MAP sample is not the posterior median, so at a few wavelengths it sits just
    outside the interval and one offset comes out negative. Clipping at zero makes the
    bar end at the MAP point on that side, so it still spans the whole of [p16, p84] and
    never runs backwards.
    """
    return np.array([np.clip(np.asarray(lo, dtype=float), 0.0, None),
                     np.clip(np.asarray(hi, dtype=float), 0.0, None)])


def _renderer(ax):
    """The figure's renderer (text extents), or None for a canvas without one."""
    try:
        return ax.figure.canvas.get_renderer()
    except AttributeError:
        return None


def _overlap(a, b):
    """Overlap area of two display-space Bboxes (0 when apart)."""
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    return w * h if w > 0 and h > 0 else 0.0


def _binned_model(wave, flux, xlim, scale, n=60):
    """(x, y) of the model's median flux in ``n`` log-spaced bins over ``xlim``."""
    wave, flux = np.asarray(wave, dtype=float), np.asarray(flux, dtype=float) / scale
    edges = np.geomspace(xlim[0], xlim[1], n + 1)
    idx = np.digitize(wave, edges)
    out = [(math.sqrt(edges[k - 1] * edges[k]), np.nanmedian(flux[idx == k])) for k in range(1, n + 1)
           if np.any(idx == k)]
    return np.array(out, dtype=float).reshape(-1, 2)


def place_legend(ax, points, avoid_from=NIR_EDGE, grow=True, max_grow=6, **kw):
    """A legend in a corner of the axes' optical part (its right edge blueward of
    ``avoid_from``, where the WFC3 / H photometry sits), at the candidate holding the fewest of
    ``points`` ((x, y) data coordinates; ties: the earlier, upper left first). With ``grow``,
    while every candidate holds a point the y range grows upward (10% at a time, at most
    ``max_grow`` times) to make room above the data."""
    renderer = _renderer(ax)
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    pts = pts[np.all(np.isfinite(pts), axis=1)]

    def candidates():
        x0, x1 = ax.get_xlim()
        if ax.get_xscale() == "log":
            f = math.log10(avoid_from / x0) / math.log10(x1 / x0)
        else:
            f = (avoid_from - x0) / (x1 - x0)
        f = min(max(f, 0.3), 1.0)
        return [("upper left", (0.0, 1.0)), ("upper center", (0.5 * f, 1.0)), ("upper right", (f, 1.0)),
                ("lower left", (0.0, 0.0)), ("lower center", (0.5 * f, 0.0)), ("lower right", (f, 0.0))]

    def held(leg):
        # the legend's box grown by 2% of the axes (the markers' size)
        bb = leg.get_window_extent(renderer)
        a = ax.get_window_extent(renderer)
        px, py = 0.02 * a.width, 0.02 * a.height
        disp = ax.transData.transform(pts) if len(pts) else np.zeros((0, 2))
        return int(np.sum((disp[:, 0] >= bb.x0 - px) & (disp[:, 0] <= bb.x1 + px) &
                          (disp[:, 1] >= bb.y0 - py) & (disp[:, 1] <= bb.y1 + py)))

    for _ in range(max_grow + 1):
        best, best_n = None, None
        for loc, anchor in candidates():
            leg = ax.legend(loc=loc, bbox_to_anchor=anchor, **kw)
            if renderer is None:
                return leg
            n = held(leg)
            if best_n is None or n < best_n:
                best, best_n = (loc, anchor), n
        if best_n == 0 or not grow:
            break
        y0, y1 = ax.get_ylim()
        ax.set_ylim(y0, y1 + 0.1 * (y1 - y0))
    return ax.legend(loc=best[0], bbox_to_anchor=best[1], **kw)


def photometry_limits(d, snr_min=UPPER_LIMIT_SNR, nsigma=UPPER_LIMIT_NSIGMA):
    """(is_limit, y) for the photometric points of a sed_panel dict.

    The S/N is the optional ``phot_snr`` key, else phot_y / phot_err. A point with a
    positive error and S/N < ``snr_min`` is an upper limit at max(phot_y, 0) + ``nsigma``
    phot_err; every other point keeps phot_y.
    """
    y = np.atleast_1d(np.asarray(d["phot_y"], dtype=float))
    err = np.atleast_1d(np.asarray(d["phot_err"], dtype=float))
    with np.errstate(divide="ignore", invalid="ignore"):
        if "phot_snr" in d:
            snr = np.atleast_1d(np.asarray(d["phot_snr"], dtype=float))
        else:
            snr = y / err
        is_limit = np.isfinite(y) & (err > 0) & (snr < snr_min)
    return is_limit, np.where(is_limit, np.maximum(y, 0.0) + nsigma * err, y)


def draw_sed_panel(ax, d, *, label_fs=30, tick_fs=30, legend_fs=30, ms_scale=1.0,
                   lw_scale=1.0, xlim=SED_XLIM_BASE, ylim=None, colors=None):
    """Draw the SED panel on ``ax`` from a sed_panel.npz dict.

    Everything is in 10^-18 erg/s/cm^2/A and in *calibrated* space, with the photometry
    as the anchor. The ``*_fs`` and ``*_scale`` defaults reproduce the standalone figure.
    Photometry below S/N 2 is drawn as upper-limit arrows (``photometry_limits``); switched-off
    bands (``switched_off``) are not drawn. ``colors``: one per filter curve, indexed by
    ``phot_idx`` (``band_colors`` of the curves; default: of the points' wavelengths).
    """
    scale = FLUX_UNIT
    is_limit, phot_plot_y = None, None
    off = switched_off(d) if "phot_x" in d else None
    # what the legend must not cover: the model (median in 60 log bins: not its absorption
    # lines), the binned spectrum and the photometry, error-bar ends included
    legend_pts = [_binned_model(d["model_wave"], d["model_flux"], xlim, scale)]

    # A. MAP model with its 68% band.
    if "band_p16" in d:
        ax.fill_between(d["band_wave"], d["band_p16"] / scale, d["band_p84"] / scale,
                        color="grey", alpha=0.1, zorder=4)
    ax.plot(d["model_wave"], d["model_flux"] / scale, color="grey", lw=1.5 * lw_scale,
            label="Best-fit Model (MAP)", zorder=5, alpha=0.5)

    # B. Binned spectrum, and the model sampled at the same wavelengths.
    if "bw" in d:
        bw, bf, be = d["bw"], d["bf"], d["be"]
        valid_bw = np.isfinite(bf)
        if np.any(valid_bw):
            if "model_bw_err_lo" in d:
                yerr = _clip_errs(d["model_bw_err_lo"], d["model_bw_err_hi"])[:, valid_bw]
                ax.errorbar(bw[valid_bw], d["model_at_bw"][valid_bw] / scale,
                            yerr=yerr / scale, fmt="s", color="grey",
                            markeredgecolor="grey", markerfacecolor="white",
                            ms=4 * ms_scale, capsize=2 * ms_scale, alpha=1.0, zorder=6)
            else:
                ax.scatter(bw[valid_bw], d["model_at_bw"][valid_bw] / scale, marker="s",
                           color="grey", s=20 * ms_scale ** 2, alpha=0.35, zorder=6)
        # a slit spectrum (spectrum_source slit) is labelled as such; MUSE's keeps "Spectrum"
        what = "Slit spectrum" if str(d.get("spec_label", "")).startswith("slit") else "Spectrum"
        label_bin = r"{} ({}$\mathrm{{\AA}}$ binned)".format(what, int(d["bin_width"]))
        ax.errorbar(bw, bf / scale, yerr=be / scale, fmt="s", color="black",
                    ms=5 * ms_scale, capsize=3 * ms_scale, zorder=10, label=label_bin)
        for k in (-1, 0, 1):
            legend_pts.append(np.column_stack([bw, (bf + k * be) / scale]))

    # C. Photometry, one colour per band, with the filter-convolved model behind it.
    if "phot_x" in d:
        band_color = _point_colors(d, colors)
        idxs = np.atleast_1d(d["phot_idx"])
        model_at_phot = np.atleast_1d(d["model_at_phot"])
        valid_phot = np.isfinite(model_at_phot) & ~off
        has_err = "model_phot_err_lo" in d
        for j, i_ind in enumerate(idxs):
            if not valid_phot[j]:
                continue
            c = band_color[int(i_ind)]
            if has_err:
                lo, hi = _clip_errs(d["model_phot_err_lo"], d["model_phot_err_hi"])
                yerr = np.array([[lo[j]], [hi[j]]])
                ax.errorbar(d["phot_x"][j], model_at_phot[j] / scale, yerr=yerr / scale,
                            fmt="o", color=c, ecolor=c, ms=6 * ms_scale,
                            capsize=2 * ms_scale, alpha=1, zorder=7,
                            markeredgecolor=c, markerfacecolor="grey")
            else:
                ax.scatter(d["phot_x"][j], model_at_phot[j] / scale, marker="o",
                           facecolor="grey", edgecolor=c, s=60 * ms_scale ** 2,
                           alpha=1.0, zorder=7)

        is_limit, phot_plot_y = photometry_limits(d)
        is_limit = is_limit & ~off
        phot_plot_y = np.where(off, np.nan, phot_plot_y)
        for j, i_ind in enumerate(idxs):
            if is_limit[j] or off[j]:
                continue            # limits: drawn as an arrow once the y range is known
            ax.errorbar(d["phot_x"][j], d["phot_y"][j] / scale, yerr=d["phot_err"][j] / scale,
                        fmt="o", color=band_color[int(i_ind)], ms=12 * ms_scale,
                        label=None, zorder=15, markeredgecolor="none",
                        markeredgewidth=1.5 * lw_scale, capsize=5 * ms_scale)
        for k in (-1, 0, 1):
            ey = np.where(is_limit, 0.0, np.atleast_1d(d["phot_err"]))
            legend_pts.append(np.column_stack([np.atleast_1d(d["phot_x"]), (phot_plot_y + k * ey) / scale]))
        # One black series that draws nothing (its points are NaN), purely to give the legend a
        # neutral "Photometry" swatch; the real points are per-band coloured. (It used to be drawn
        # 100 units below the data, which is on-screen for a bright galaxy.)
        # (the switched-off bands left out: their x1e6 error bars would reach into view)
        on = ~off
        ax.errorbar(np.atleast_1d(d["phot_x"])[on], np.full(int(on.sum()), np.nan),
                    yerr=np.atleast_1d(d["phot_err"])[on] / scale,
                    fmt="o", color="black", ms=12 * ms_scale, label="Photometry", zorder=15,
                    markeredgecolor="none", markeredgewidth=1.5 * lw_scale,
                    capsize=5 * ms_scale)

    ax.set_xlabel(LAMBDA_LABEL, fontsize=label_fs)
    ax.set_ylabel(FLAMBDA_LABEL, fontsize=label_fs)
    ax.set_xscale("log")
    ax.minorticks_on()
    interior_ticks(ax, labelsize=tick_fs)

    ax.set_xlim(*xlim)
    # Only the candidate ticks inside the window, thinned: set_xticks would otherwise widen the view.
    ax.set_xticks(sed_ticks(xlim))
    sf = ScalarFormatter()
    sf.set_scientific(False)
    ax.get_xaxis().set_major_formatter(sf)
    ax.get_xaxis().set_minor_formatter(NullFormatter())

    if ylim is not None:
        ax.set_ylim(*ylim)
    else:
        # Scale off the binned data and photometry, so noisy raw edges don't set it.
        # Upper limits count at the limit, so a negative flux does not stretch the axis.
        valid_y = d["bf"][np.isfinite(d["bf"])] if "bf" in d else np.array([])
        phot_y = phot_plot_y if phot_plot_y is not None else d.get("phot_y")
        if phot_y is not None and np.any(np.isfinite(phot_y)):
            py = phot_y[np.isfinite(phot_y)]
            valid_y = np.concatenate([valid_y, py]) if len(valid_y) else py
        if len(valid_y) > 0:
            ymin = np.percentile(valid_y, 1) / scale
            ymax = np.percentile(valid_y, 99) / scale
            yrange = ymax - ymin
            ax.set_ylim(ymin - 0.2 * yrange, ymax + 0.5 * yrange)
            if ymin > 0 and (ymin / yrange) < 0.5:
                ax.set_ylim(bottom=0)

    # D. Upper limits: a bar at the limit and an arrow pointing down, in the band's colour.
    #    The arrow is UPPER_LIMIT_ARROW of the panel height, shortened (to no less than half
    #    of that) to keep its head inside the panel; failing that, an automatic y range is
    #    extended down to it.
    if is_limit is not None and is_limit.any():
        y0, y1 = ax.get_ylim()
        span = abs(y1 - y0)
        full, pad = UPPER_LIMIT_ARROW * span, 0.02 * span
        for j in np.nonzero(is_limit)[0]:
            top = phot_plot_y[j] / scale
            length = min(full, max(top - y0 - pad, 0.5 * full))
            if ylim is None and top - length - pad < ax.get_ylim()[0]:
                ax.set_ylim(bottom=top - length - pad)
            c = band_color[int(np.atleast_1d(d["phot_idx"])[j])]
            ax.errorbar(d["phot_x"][j], top, yerr=length, uplims=True,
                        fmt="_", color=c, ms=12 * ms_scale, markeredgewidth=2.5 * lw_scale,
                        elinewidth=1.5 * lw_scale, capsize=5 * ms_scale, label=None, zorder=15)

    # E. The legend, once the ranges are final: framed (unframed, its black handles read as
    #    spectrum points), in the corner of the optical part holding the fewest points; an
    #    automatic y range grows upward to make room for it.
    #    Compact (LEGEND_SCALE of legend_fs, tighter spacing): it has the optical part only.
    place_legend(ax, np.vstack(legend_pts), grow=ylim is None, frameon=True, framealpha=0.9,
                 facecolor="white", edgecolor="0.8", fontsize=LEGEND_SCALE * legend_fs,
                 labelspacing=0.3, handlelength=1.5, handletextpad=0.5, borderpad=0.4,
                 borderaxespad=0.4)


LETTER_STEP = 0.27            # filter panel: letter heights tried, in transmission units ...
LETTER_RANGE = (0.14, 0.86)   # ... within this band of the panel


def draw_filter_panel(ax, curves, *, label_fs=30, tick_fs=30, letter_fs=30, lw_scale=1.0,
                      colors=None):
    """Draw the filter transmission curves on ``ax`` (one ``filter_curves`` entry each), in
    ``colors`` (default ``band_colors`` of the curves' pivots).

    Each band's letter sits at its transmission-weighted mean wavelength, at half its peak;
    a letter that would overlap one already placed (bluest first) moves down or up by
    LETTER_STEP until it is clear (F140W and F160W are 0.045 dex apart), whatever the band.
    """
    ax.set_ylabel("Transmission", fontsize=label_fs)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1.0])
    interior_ticks(ax, labelsize=tick_fs)
    if colors is None:
        colors = band_colors([c["pivot"] for c in curves])

    texts = []
    for c, color in zip(curves, colors):
        wave = np.asarray(c["wave"], dtype=float)
        trans = np.asarray(c["trans"], dtype=float)
        ax.plot(wave, trans, label=c.get("key"), alpha=0.4, zorder=3, color=color,
                lw=mpl.rcParams["lines.linewidth"] * lw_scale)
        ax.fill_between(wave, 0.0, trans, facecolor=color, alpha=0.1, zorder=2)

        # Label position: transmission-weighted mean in x, half peak in y, so the letter
        # sits inside its own curve.
        if np.nansum(trans) > 0:
            mid_x = np.sum(wave * trans) / np.sum(trans)
        else:
            mid_x = 0.5 * (np.nanmin(wave) + np.nanmax(wave))
        y_pos = 0.5 * np.nanmax(trans)
        texts.append(ax.text(mid_x, y_pos, c["label"], color=color, ha="center", va="center",
                             fontsize=letter_fs, alpha=0.99))
    stagger_letters(ax, texts)
    return texts


def stagger_letters(ax, texts, step=LETTER_STEP, yrange=LETTER_RANGE):
    """Move each letter (bluest first) to the first height, from its own (half peak) down and
    up by ``step``, at which its box overlaps no letter already placed; the least overlapping
    height when none is clear."""
    renderer = _renderer(ax)
    if renderer is None or len(texts) < 2:
        return
    ax.get_xlim()                                          # settle a pending autoscale
    placed = []
    for t in sorted(texts, key=lambda t: t.get_position()[0]):
        x, y0 = t.get_position()
        tries = [y0]
        for k in range(1, 4):
            tries += [y0 - k * step, y0 + k * step]
        tries = [y for y in tries if yrange[0] <= y <= yrange[1]] or [y0]
        best, best_area = y0, None
        for y in tries:
            t.set_position((x, y))
            bb = t.get_window_extent(renderer)
            area = sum(_overlap(bb, p) for p in placed)
            if best_area is None or area < best_area:
                best, best_area = y, area
            if area == 0:
                break
        t.set_position((x, best))
        placed.append(t.get_window_extent(renderer))
