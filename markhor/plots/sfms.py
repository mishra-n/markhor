"""The target against the star-forming main sequence, from sfr/sfr.json.

Port of the pre-markhor SFR_relation.py: draw_sfms_panel. The galaxy's stellar mass and
its SED and line SFRs are the sfr.json percentiles instead of literals, and the main
sequence is the relation sfr.json records. The mass axis widens to the target's
p16 - 0.3 ... p84 + 0.3 when that is outside the configured range (auto_logm_range).

draw_ism_annotation adds the ism stage's metallicity and classes (ism/ism.json) as a
text box in the upper-left corner, raising the top of the y axis so that the box stays
clear of the data.
"""

import numpy as np

from markhor.plots.style import interior_ticks, tex_escape

TEAL = "#1D9E75"
PURPLE = "#7F77DD"
CORAL = "#D85A30"

RELATION_LABELS = {"boogaard2018": "Boogaard (2018) SFMS",
                   "boogaard2018_lowmass": "Boogaard (2018) SFMS"}
LINE_SFR_LABELS = {"Hbeta": r"H$\beta$ SFR", "Halpha": r"H$\alpha$ SFR"}

def _coef(coefs, name, default=None):
    value = coefs.get(name, default)
    if value is None:
        raise KeyError("main_sequence.coefficients has no '{}' (have {})".format(
            name, sorted(coefs)))
    return float(value)


def main_sequence_curve(logm, z, ms):
    """(log SFR, sigma) of the main sequence described by sfr.json ``main_sequence``.

    Uses markhor.sfr.main_sequence(logm, z, relation). Without that module, or for a
    relation it does not know, the recorded coefficients are evaluated in its form,
        log SFR = a (log M - logm0) + b + c log10[(1 + z) / (1 + z0)].
    """
    logm = np.asarray(logm, dtype=float)
    try:
        from markhor.sfr import main_sequence
        logsfr, sigma = main_sequence(logm, z, ms.get("relation"))
        return np.asarray(logsfr, dtype=float), float(sigma)
    except (ImportError, KeyError):
        pass
    c = ms.get("coefficients") or {}
    logsfr = (_coef(c, "a") * (logm - _coef(c, "logm0", 0.0)) + _coef(c, "b")
              + _coef(c, "c") * np.log10((1.0 + z) / (1.0 + _coef(c, "z0", 0.0))))
    sigma = ms.get("sigma") if ms.get("sigma") is not None else c.get("sigma")
    return logsfr, float(sigma)


def _point(pct):
    """(p50, [[p50 - p16], [p84 - p50]]) of a percentile dict; None if it has no median."""
    if not pct or pct.get("p50") is None:
        return None
    mid = float(pct["p50"])
    lo = mid - float(pct["p16"]) if pct.get("p16") is not None else 0.0
    hi = float(pct["p84"]) - mid if pct.get("p84") is not None else 0.0
    return mid, np.array([[max(lo, 0.0)], [max(hi, 0.0)]])


LOGM_PAD = 0.3     # dex kept around the target's mass p16..p84 when the range is widened


def auto_logm_range(logm_range, logmstar, pad=LOGM_PAD):
    """``logm_range`` widened to (p16 - pad, p84 + pad) of the target's log M* percentiles
    where those fall outside it (p50 stands in for a missing p16/p84)."""
    lo, hi = float(logm_range[0]), float(logm_range[1])
    p = logmstar or {}
    low = p.get("p16") if p.get("p16") is not None else p.get("p50")
    high = p.get("p84") if p.get("p84") is not None else p.get("p50")
    if low is not None and np.isfinite(low):
        lo = min(lo, float(low) - pad)
    if high is not None and np.isfinite(high):
        hi = max(hi, float(high) + pad)
    return lo, hi


def draw_sfms_panel(ax, sfr, z, *, logm_range=(7.0, 9.5), label_fs=13, tick_fs=None,
                    legend_fs=9, ms=5, lw_scale=1.0, n_grid=500, auto_range=True):
    """Draw the galaxy's SED and line SFRs against the main sequence on ``ax``.

    ``sfr`` is the sfr.json dict and ``z`` the target redshift. The defaults reproduce
    the standalone figure; the combined figure passes its own, smaller sizes. With
    ``auto_range`` the mass axis covers the target (auto_logm_range).
    """
    if auto_range:
        logm_range = auto_logm_range(logm_range, sfr.get("logmstar"))
    logm_grid = np.linspace(float(logm_range[0]), float(logm_range[1]), int(n_grid))
    msd = sfr["main_sequence"]
    sfr_ms, sigma = main_sequence_curve(logm_grid, z, msd)

    # Intrinsic-scatter band, with dashed edges.
    ax.fill_between(logm_grid, sfr_ms - sigma, sfr_ms + sigma, color=TEAL, alpha=0.13, zorder=1)
    ax.plot(logm_grid, sfr_ms + sigma, color=TEAL, lw=0.8 * lw_scale, ls="--", alpha=0.55, zorder=2)
    ax.plot(logm_grid, sfr_ms - sigma, color=TEAL, lw=0.8 * lw_scale, ls="--", alpha=0.55, zorder=2)

    # Main-sequence ridge.
    name = RELATION_LABELS.get(msd.get("relation"), "{} SFMS".format(msd.get("relation")))
    ax.plot(logm_grid, sfr_ms, color=TEAL, lw=2.0 * lw_scale, zorder=3,
            label=r"{}, $z = {:.2f}$".format(name, z))

    mass = _point(sfr.get("logmstar"))
    if mass is not None:
        x, xerr = mass
        sed = _point(sfr.get("logsfr_sed"))
        if sed is not None:
            ax.errorbar(x, sed[0], yerr=sed[1], xerr=xerr, fmt="o", markerfacecolor="white",
                        ms=ms, markeredgecolor=PURPLE, ecolor=PURPLE,
                        elinewidth=1.05 * lw_scale, capsize=0.6 * ms, capthick=1 * lw_scale,
                        zorder=5, label="Photometric SFR (SED)")
        line = _point(sfr.get("logsfr_line"))
        lim = sfr.get("logsfr_line_limit")
        kind = sfr.get("logsfr_line_kind")
        if kind == "unconstrained":
            lim = None                  # an uncorrected limit of an undetected line bounds nothing
        if line is not None and kind == "lower_limit":
            line_name = str(sfr.get("line") or "")
            label = LINE_SFR_LABELS.get(line_name,
                                        r"{} SFR".format(tex_escape(line_name) or "Line"))
            ax.errorbar(x, line[0], yerr=0.3, lolims=True, xerr=xerr, fmt="^",
                        markerfacecolor="white", ms=ms, markeredgecolor=CORAL, ecolor=CORAL,
                        elinewidth=1 * lw_scale, capsize=0.6 * ms, capthick=1 * lw_scale, zorder=5,
                        label=label + " (no dust corr., lower limit)")
            line = None
        if line is None and lim:
            line_name = str(sfr.get("line") or "")
            label = LINE_SFR_LABELS.get(line_name,
                                        r"{} SFR".format(tex_escape(line_name) or "Line"))
            ax.errorbar(x, lim["logsfr"], yerr=0.3, uplims=True, xerr=xerr, fmt="v",
                        markerfacecolor="white", ms=ms, markeredgecolor=CORAL, ecolor=CORAL,
                        elinewidth=1 * lw_scale, capsize=0.6 * ms, capthick=1 * lw_scale, zorder=5,
                        label=label + r" ($<{:.0f}\sigma$)".format(lim["nsigma"]))
        if line is not None:
            line_name = str(sfr.get("line") or "")
            label = LINE_SFR_LABELS.get(line_name,
                                        r"{} SFR".format(tex_escape(line_name) or "Line"))
            ax.errorbar(x, line[0], yerr=line[1], xerr=xerr, fmt="o", markerfacecolor="white",
                        ms=ms, markeredgecolor=CORAL, ecolor=CORAL, elinewidth=1 * lw_scale,
                        capsize=0.6 * ms, capthick=1 * lw_scale, zorder=5, label=label)

    ax.set_xlim(float(logm_range[0]), float(logm_range[1]))
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, fontsize=legend_fs, framealpha=0.85,
              loc=_legend_corner(ax, mass, sfr), edgecolor="0.8")

    ax.set_xlabel(r"$\log\,(M_\star\,/\,M_\odot)$", fontsize=label_fs)
    ax.set_ylabel(r"$\log\,(\mathrm{SFR}\,/\,M_\odot\,\mathrm{yr}^{-1})$", fontsize=label_fs)
    ax.minorticks_on()
    interior_ticks(ax, labelsize=tick_fs)


def _legend_corner(ax, mass, sfr):
    """"lower right" (the legacy placement) unless the target's points fall in the
    lower-left of the panel, where that wide legend would cover them (low-mass targets)."""
    if mass is None:
        return "lower right"
    ys = [p[0] for p in (_point(sfr.get("logsfr_sed")), _point(sfr.get("logsfr_line"))) if p]
    if sfr.get("logsfr_line_limit"):
        ys.append(sfr["logsfr_line_limit"]["logsfr"] - 0.3)
    if not ys:
        return "lower right"
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    fx = (mass[0] - x0) / (x1 - x0)
    fy = (min(ys) - y0) / (y1 - y0)
    # Centre right clears both the points (lower left) and the ISM text box (upper left);
    # matplotlib's "best" ignores that text box.
    return "center right" if (fx < 0.6 and fy < 0.45) else "lower right"


# ---------------------------------------------------------------------------
# ISM annotation (ism/ism.json)
# ---------------------------------------------------------------------------

DIAGRAM_LABELS = {"nii_bpt": "[NII]-BPT", "sii_bpt": "[SII]-BPT", "oi_bpt": "[OI]-BPT",
                  "mex": "MEx", "blue": "Blue"}
OH_LABEL = r"$12+\log(\mathrm{O/H})$"


def reddening_line(red):
    """The gas reddening of sfr.json's ``reddening`` block (Halpha/Hbeta), or None:

        E(B-V)_gas = 0.12 +0.05/-0.04 (Halpha/Hbeta)

    marked "(low S/N)" or "(< Case B)" by its flag, and "(Halpha calib. extrap.)" when a line's
    calibration is extrapolated past the fitted spectrum.
    """
    p = (red or {}).get("ebv")
    if not p:
        return None
    text = r"$E(B-V)_{{\rm gas}} = {:.2f}^{{+{:.2f}}}_{{-{:.2f}}}$ (H$\alpha$/H$\beta$)".format(
        p["p50"], p["p84"] - p["p50"], p["p50"] - p["p16"])
    flag = str(red.get("flag") or "")
    notes = []
    if flag.startswith("low_snr"):
        notes.append("low S/N")
    elif flag.startswith("unphysical"):
        notes.append(r"$<$ Case B")
    if flag.endswith("+extrapolated"):
        notes.append(r"H$\alpha$ calib.\ extrap." if "Halpha" in (red.get("calib_extrapolated") or [])
                     else r"calib.\ extrap.")
    if notes:
        text += " ({})".format("; ".join(notes))
    return text


def ism_annotation_lines(ism, per_line=2, reddening=None):
    """Text lines for the ism.json summary: the metallicity, the gas reddening of sfr.json
    (``reddening``, when given), then the available classes (``per_line`` per line), e.g.

        12+log(O/H) = 8.12 +0.10/-0.12 (R3, N2, S2)
        E(B-V)_gas = 0.12 +0.05/-0.04 (Halpha/Hbeta)
        [NII]-BPT: SF 0.98 . MEx: SF 0.91

    A bimodal metallicity lists its two heaviest branches with their weights. Indices that
    entered as limits and classes decided through a limit are marked "lim.".
    """
    ism = ism or {}
    out = []
    met = ism.get("metallicity") or {}
    p = met.get("oh12")
    if met.get("available") and p:
        limits = set(met.get("limits_used") or [])
        used = ", ".join(tex_escape(x) + (" lim." if x in limits else "")
                         for x in met.get("indices_used") or [])
        branches = sorted(met.get("branches") or [], key=lambda b: -b["weight"])
        if met.get("bimodal") and len(branches) > 1:
            out.append("{} ({}, bimodal):".format(OH_LABEL, used))
            out.append(" or ".join("${:.2f}$ (w $= {:.2f}$)".format(b["oh12"], b["weight"])
                                   for b in sorted(branches[:2], key=lambda b: b["oh12"])))
        else:
            out.append(r"$12+\log(\mathrm{{O/H}}) = {:.2f}^{{+{:.2f}}}_{{-{:.2f}}}$ ({})".format(
                p["p50"], p["p84"] - p["p50"], p["p50"] - p["p16"], used))
    red = reddening_line(reddening)
    if red:
        out.append(red)
    classes = []
    for name, rec in (ism.get("classification") or {}).items():
        if not rec.get("available") or rec.get("class") is None:
            continue
        text = "{}: {} ${:.2f}$".format(tex_escape(DIAGRAM_LABELS.get(name, name)),
                                        tex_escape(rec["class"]), float(rec["fraction"]))
        if "limit" in (rec.get("flags") or []):
            text += " (lim.)"
        classes.append(text)
    for i in range(0, len(classes), per_line):
        out.append(r" $\cdot$ ".join(classes[i:i + per_line]))
    return out


def draw_ism_annotation(ax, ism, *, fontsize=None, make_room=True, pad_frac=0.02, reddening=None):
    """Write ism_annotation_lines(ism, reddening=reddening) in the upper-left corner of ``ax``.

    With ``make_room`` the top of the y axis is raised so that the data (as autoscaled so
    far) end below the box. Call it after everything else is drawn. Returns the Text, or
    None when there is nothing to show.
    """
    import matplotlib as mpl

    lines = ism_annotation_lines(ism, reddening=reddening)
    if not lines:
        return None
    fs = float(fontsize if fontsize is not None else mpl.rcParams["font.size"])
    if make_room:
        fig = ax.figure
        height_pt = ax.get_position().height * fig.get_figheight() * 72.0
        box = (1.25 * len(lines) + 0.7) * fs / height_pt + pad_frac
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, lo + (hi - lo) / max(1.0 - box, 0.5))
    return ax.text(0.03, 0.97, "\n".join(lines), transform=ax.transAxes, ha="left", va="top",
                   fontsize=fs, zorder=6, linespacing=1.3,
                   bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.8", alpha=0.85))
