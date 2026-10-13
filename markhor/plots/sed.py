"""SED panel and filter-transmission panel.

Port of the drawing half of the pre-markhor bagpipes_plot_helpers.py (draw_sed_panel,
draw_filter_panel). The SED panel draws sed_products/sed_panel.npz, which holds the same
arrays as the pre-markhor derived/sed_panel_data.npz; nothing here needs bagpipes.

The filter panel reads the target's band filter curves (markhor.filters); it never
regenerates them. Curve ``j`` takes colour ``Cj`` of the prop cycle, and photometric point
``phot_idx == j`` in the SED panel takes the same colour, so the curves must be passed in
the order of the bagpipes filter list that ``phot_idx`` indexes (``sed_band_order``).

Photometry below S/N 2 (a non-detection fitted as flux +- error, bagpipes.photometry: flux)
is drawn as a 2 sigma upper limit, a downward arrow from max(f, 0) + 2 sigma
(``photometry_limits``). The S/N is sed_panel.npz's optional ``phot_snr``, else
phot_y / phot_err.
"""

import re

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, ScalarFormatter

from markhor.filters import load_filter
from markhor.plots.style import interior_ticks, tex_escape

FLUX_UNIT = 1e-18
SED_XTICKS = [4000, 5000, 6000, 7000, 8000, 10000, 12000, 15000, 20000]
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
    """[{key, wave, trans, label, space, pivot}] for ``keys``, from the band filter curves."""
    out = []
    for key in keys:
        band = cfg.band(key)
        f = load_filter(band.filter_curve, name=key)
        out.append({"key": key, "wave": f.wave, "trans": f.trans,
                    "label": short_band_label(band.label, key), "space": bool(band.space),
                    "pivot": f.pivot})
    return out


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


def _cycle_colors():
    try:
        return list(mpl.rcParams["axes.prop_cycle"].by_key()["color"])
    except Exception:
        return list(plt.get_cmap("tab10").colors)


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
                   lw_scale=1.0, xlim=(3800.0, 20000.0), ylim=None):
    """Draw the SED panel on ``ax`` from a sed_panel.npz dict.

    Everything is in 10^-18 erg/s/cm^2/A and in *calibrated* space, with the photometry
    as the anchor. The ``*_fs`` and ``*_scale`` defaults reproduce the standalone figure.
    Photometry below S/N 2 is drawn as upper-limit arrows (``photometry_limits``).
    """
    scale = FLUX_UNIT
    is_limit, phot_plot_y = None, None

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

    # C. Photometry, one colour per band, with the filter-convolved model behind it.
    if "phot_x" in d:
        tableau = _cycle_colors()
        idxs = np.atleast_1d(d["phot_idx"])
        model_at_phot = np.atleast_1d(d["model_at_phot"])
        valid_phot = np.isfinite(model_at_phot)
        has_err = "model_phot_err_lo" in d
        for j, i_ind in enumerate(idxs):
            if not valid_phot[j]:
                continue
            c = tableau[int(i_ind) % len(tableau)]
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
        for j, i_ind in enumerate(idxs):
            if is_limit[j]:
                continue            # drawn as an arrow once the y range is known
            ax.errorbar(d["phot_x"][j], d["phot_y"][j] / scale, yerr=d["phot_err"][j] / scale,
                        fmt="o", color=tableau[int(i_ind) % len(tableau)], ms=12 * ms_scale,
                        label=None, zorder=15, markeredgecolor="none",
                        markeredgewidth=1.5 * lw_scale, capsize=5 * ms_scale)
        # One off-screen black series purely to give the legend a neutral "Photometry"
        # swatch; the real points are per-band coloured.
        ax.errorbar(d["phot_x"], d["phot_y"] / scale - 100, yerr=d["phot_err"] / scale,
                    fmt="o", color="black", ms=12 * ms_scale, label="Photometry", zorder=15,
                    markeredgecolor="none", markeredgewidth=1.5 * lw_scale,
                    capsize=5 * ms_scale)

    ax.set_xlabel(LAMBDA_LABEL, fontsize=label_fs)
    ax.set_ylabel(FLAMBDA_LABEL, fontsize=label_fs)
    ax.set_xscale("log")
    # A framed legend: unframed, its black handles at ~9600 A read as spectrum points.
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, facecolor="white", edgecolor="0.8",
              fontsize=legend_fs)
    ax.minorticks_on()
    interior_ticks(ax, labelsize=tick_fs)

    ax.set_xlim(*xlim)
    # Only the fixed ticks inside the window: set_xticks would otherwise widen the view.
    ax.set_xticks([t for t in SED_XTICKS if xlim[0] <= t <= xlim[1]])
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
        tableau = _cycle_colors()
        y0, y1 = ax.get_ylim()
        span = abs(y1 - y0)
        full, pad = UPPER_LIMIT_ARROW * span, 0.02 * span
        for j in np.nonzero(is_limit)[0]:
            top = phot_plot_y[j] / scale
            length = min(full, max(top - y0 - pad, 0.5 * full))
            if ylim is None and top - length - pad < ax.get_ylim()[0]:
                ax.set_ylim(bottom=top - length - pad)
            c = tableau[int(np.atleast_1d(d["phot_idx"])[j]) % len(tableau)]
            ax.errorbar(d["phot_x"][j], top, yerr=length, uplims=True,
                        fmt="_", color=c, ms=12 * ms_scale, markeredgewidth=2.5 * lw_scale,
                        elinewidth=1.5 * lw_scale, capsize=5 * ms_scale, label=None, zorder=15)


def draw_filter_panel(ax, curves, *, label_fs=30, tick_fs=30, letter_fs=30, lw_scale=1.0,
                      space_label_frac=0.4):
    """Draw the filter transmission curves on ``ax`` (one ``filter_curves`` entry each).

    Each band's letter sits at its transmission-weighted mean wavelength, at half its
    peak; space bands drop theirs to ``space_label_frac`` of the peak, clear of the
    ground bands they overlap (the pre-markhor code did this for F814W only).
    """
    ax.set_ylabel("Transmission", fontsize=label_fs)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1.0])
    interior_ticks(ax, labelsize=tick_fs)

    for c in curves:
        wave = np.asarray(c["wave"], dtype=float)
        trans = np.asarray(c["trans"], dtype=float)
        line = ax.plot(wave, trans, label=c.get("key"), alpha=0.4, zorder=3,
                       lw=mpl.rcParams["lines.linewidth"] * lw_scale)
        color = line[0].get_color()
        ax.fill_between(wave, 0.0, trans, facecolor=color, alpha=0.1, zorder=2)

        # Label position: transmission-weighted mean in x, half peak in y, so the letter
        # sits inside its own curve.
        if np.nansum(trans) > 0:
            mid_x = np.sum(wave * trans) / np.sum(trans)
        else:
            mid_x = 0.5 * (np.nanmin(wave) + np.nanmax(wave))
        peak = np.nanmax(trans)
        y_pos = (space_label_frac if c.get("space") else 0.5) * peak
        ax.text(mid_x, y_pos, c["label"], color=color, ha="center", va="center",
                fontsize=letter_fs, alpha=0.99)
