"""The target against the star-forming main sequence, from sfr/sfr.json.

Port of the pre-markhor SFR_relation.py: draw_sfms_panel. The galaxy's stellar mass and
its SED and line SFRs are the sfr.json percentiles instead of literals, and the main
sequence is the relation sfr.json records.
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


def draw_sfms_panel(ax, sfr, z, *, logm_range=(7.0, 9.5), label_fs=13, tick_fs=None,
                    legend_fs=9, ms=5, lw_scale=1.0, n_grid=500):
    """Draw the galaxy's SED and line SFRs against the main sequence on ``ax``.

    ``sfr`` is the sfr.json dict and ``z`` the target redshift. The defaults reproduce
    the standalone figure; the combined figure passes its own, smaller sizes.
    """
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
        if line is not None:
            line_name = str(sfr.get("line") or "")
            label = LINE_SFR_LABELS.get(line_name,
                                        r"{} SFR".format(tex_escape(line_name) or "Line"))
            ax.errorbar(x, line[0], yerr=line[1], xerr=xerr, fmt="o", markerfacecolor="white",
                        ms=ms, markeredgecolor=CORAL, ecolor=CORAL, elinewidth=1 * lw_scale,
                        capsize=0.6 * ms, capthick=1 * lw_scale, zorder=5, label=label)

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, fontsize=legend_fs, framealpha=0.85, loc="lower right",
              edgecolor="0.8")

    ax.set_xlim(float(logm_range[0]), float(logm_range[1]))
    ax.set_xlabel(r"$\log\,(M_\star\,/\,M_\odot)$", fontsize=label_fs)
    ax.set_ylabel(r"$\log\,(\mathrm{SFR}\,/\,M_\odot\,\mathrm{yr}^{-1})$", fontsize=label_fs)
    ax.minorticks_on()
    interior_ticks(ax, labelsize=tick_fs)
