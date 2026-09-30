"""Emission-line windows: data, posterior-median model and 69% band around each line.

Port of the pre-markhor spectrometry/plot_emission_line_panels.py
(compute_emission_line_panel_data, draw_emission_line_panels). The model is no longer
rebuilt from the fitter: every evaluation goes through
``markhor.linefit.model.evaluate(chain, wave, theta)``, so the figure never re-derives
the fit's parameterisation.
"""

import numpy as np

from markhor.lines import (FIXED_DOUBLETS, FREE_DOUBLETS, LINES, kind_of, observed_wavelength,
                           rest_wavelength)
from markhor.plots.style import interior_ticks, tex_escape
from markhor.plots.sed import FLAMBDA_LABEL, LAMBDA_LABEL

# Pre-markhor LINE_LABELS (plot_emission_line_panels.py:37-43), extended to the rest of
# the markhor line catalogue in the same style.
LINE_LABELS = {
    "NeIII_3869": r"$[ \rm{Ne III} ] \, \lambda3869$",
    "OIII_4960": r"$[ \rm{O III} ] \,  \lambda4960$",
    "OIII_5008": r"$[ \rm{O III} ]\, \lambda5008$",
    "Hbeta": r"$ \rm{H}\beta$",
    "Hdelta": r"$ \rm{H}\delta$",
    "Halpha": r"$ \rm{H}\alpha$",
    "Hgamma": r"$ \rm{H}\gamma$",
    "Hepsilon": r"$ \rm{H}\epsilon$",
    "Hzeta": r"$ \rm{H}\zeta$",
    "Heta": r"$ \rm{H}\eta$",
    "OII_3727": r"$[ \rm{O II} ] \, \lambda3727$",
    "OII_3729": r"$[ \rm{O II} ] \, \lambda3729$",
    "NeIII_3968": r"$[ \rm{Ne III} ] \, \lambda3968$",
    "HeI_5877": r"$ \rm{He I} \, \lambda5877$",
    "OI_6302": r"$[ \rm{O I} ] \, \lambda6302$",
    "NII_6549": r"$[ \rm{N II} ] \, \lambda6549$",
    "NII_6585": r"$[ \rm{N II} ] \, \lambda6585$",
    "SII_6718": r"$[ \rm{S II} ] \, \lambda6718$",
    "SII_6732": r"$[ \rm{S II} ] \, \lambda6732$",
}

# Doublets close enough to share one panel window: only the first member gets a panel,
# centred between the members and labelled as the doublet when both are fitted.
SHARED_PANELS = [("OII_3727", "OII_3729")]
DOUBLET_LABELS = {("OII_3727", "OII_3729"): r"$[ \rm{O II} ] \, \lambda\lambda3727,3729$"}

# Doublet partners (fixed or free ratio): the priority pass takes one line per doublet.
DOUBLET_PARTNER = {}
for _a, _b, _ in list(FIXED_DOUBLETS) + list(FREE_DOUBLETS):
    DOUBLET_PARTNER[_a] = _b
    DOUBLET_PARTNER[_b] = _a

N_BAND_SAMPLES = 200     # posterior draws behind the 69% band (plot_emission_line_panels.py:84)
BAND_SEED = 0            # fixes that subsample, so reruns and figures agree (ibid. :85)
BAND_PERCENTILES = (15.5, 84.5)
N_GRID = 200             # model grid points across each window


def line_label(name):
    """TeX label of a line: the legacy map, else '[Ion] lambdaNNNN' built from the name."""
    if name in LINE_LABELS:
        return LINE_LABELS[name]
    ion, _, wl = str(name).partition("_")
    if not wl:
        return r"$\rm{{{}}}$".format(tex_escape(name))
    body = r"\rm{{{}}} \, \lambda{}".format(tex_escape(ion), tex_escape(wl))
    if name in LINES and kind_of(name) == "forbidden":
        body = r"[ \rm{{{}}} ] \, \lambda{}".format(tex_escape(ion), tex_escape(wl))
    return "$" + body + "$"


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------

def load_spectrum(path):
    """(wave, flux, err) from the SPECTRUM table of spectrum_1d.fits."""
    from astropy.io import fits

    with fits.open(str(path)) as hdul:
        tbl = hdul["SPECTRUM"].data if "SPECTRUM" in hdul else hdul[1].data
        return (np.asarray(tbl["WAVE"], dtype=float), np.asarray(tbl["FLUX"], dtype=float),
                np.asarray(tbl["ERR"], dtype=float))


def load_chain(path):
    """linefit/chain.npz as the plain dict of arrays that ``evaluate`` takes."""
    with np.load(str(path), allow_pickle=False) as npz:
        return {k: npz[k] for k in npz.files}


def chain_lines(chain):
    return [str(x) for x in np.atleast_1d(chain["lines"])]


def _shared_group(name):
    for group in SHARED_PANELS:
        if name in group:
            return group
    return None


def panel_lines(chain, requested=None, max_panels=5, priority=None):
    """Lines to draw, in wavelength order.

    ``requested`` (figure.line_panels) is used as given. Otherwise up to ``max_panels`` of
    the chain's lines:
      1. ``priority`` (figure.line_priority) in its order, one line per doublet: a line
         whose doublet partner is already picked is passed over;
      2. the remaining slots filled bluest-first from the other fitted lines.
    A doublet that shares one panel window (SHARED_PANELS, [OII] 3727/3729) gets a single
    panel, under its first fitted member. Without ``priority`` the lines are simply the
    bluest ``max_panels`` (the pre-markhor choice).
    """
    if requested:
        return [str(x) for x in requested]
    fitted = chain_lines(chain)
    candidates = []
    for name in fitted:
        group = _shared_group(name)
        if group is not None:
            name = next(x for x in group if x in fitted)       # the group's representative
        if name not in candidates:
            candidates.append(name)
    picked = []
    for name in (priority or []):
        if len(picked) >= max_panels:
            break
        group = _shared_group(name)
        if group is not None and name not in candidates:
            name = next((x for x in group if x in candidates), name)
        if name in candidates and name not in picked and DOUBLET_PARTNER.get(name) not in picked:
            picked.append(name)
    for name in sorted(candidates, key=rest_wavelength):
        if len(picked) >= max_panels:
            break
        if name not in picked:
            picked.append(name)
    return sorted(picked, key=rest_wavelength)


def panel_members(name, fitted):
    """The fitted lines a panel for ``name`` shows (its shared-window doublet, if any)."""
    group = _shared_group(name)
    if group is None:
        return [name]
    members = [x for x in group if x in fitted]
    return members if name in members else [name]


def panel_label(name, fitted):
    """TeX label of the panel for ``name``: the doublet label when the panel shows both
    members of a shared-window doublet (so [OII] reads lambda-lambda 3727,3729)."""
    members = panel_members(name, fitted)
    if len(members) > 1:
        return DOUBLET_LABELS.get(tuple(members), line_label(name))
    return line_label(name)


def _default_evaluate():
    from markhor.linefit.model import evaluate
    return evaluate


# ---------------------------------------------------------------------------
# computation
# ---------------------------------------------------------------------------

def compute_emission_line_panel_data(wave, flux, err, chain, lines, *, half_width=10.0,
                                     n_samples=N_BAND_SAMPLES, seed=BAND_SEED,
                                     medium=None, evaluate=None, n_grid=N_GRID):
    """Evaluate the data, the median-theta model and the 69% band for each line.

    Returns one dict of plain arrays per line, in ``lines`` order. Windows are centred
    on the line at the posterior-median redshift z + dz, placed in the chain's medium
    (``medium`` overrides); a shared-window doublet with both members fitted ([OII]) is
    centred between them and labelled as the doublet. The band is the 15.5-84.5
    percentile range of the model over ``n_samples`` posterior draws picked with ``seed``.
    """
    evaluate = evaluate or _default_evaluate()
    samples = np.asarray(chain["samples"], dtype=float)
    theta_median = np.median(samples, axis=0)
    z = float(chain["z"])
    dz = float(np.median(np.asarray(chain["dz"], dtype=float))) if "dz" in chain else 0.0
    if medium is None:
        medium = str(chain["medium"]) if "medium" in chain else "air"
    z_eff = z + dz

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(samples), size=min(n_samples, len(samples)), replace=False)
    subset = samples[idx]

    fitted = chain_lines(chain)
    panels = []
    for name in lines:
        members = panel_members(name, fitted)
        center = float(np.mean([observed_wavelength(m, z_eff, medium) for m in members]))
        win = (wave >= center - half_width) & (wave <= center + half_width)
        wave_smooth = np.linspace(center - half_width, center + half_width, n_grid)

        model_arr = np.array([np.asarray(evaluate(chain, wave_smooth, theta)[0], dtype=float)
                              for theta in subset])
        best_fit = np.asarray(evaluate(chain, wave_smooth, theta_median)[0], dtype=float)
        panels.append({
            "name": name,
            "label": panel_label(name, fitted),
            "center": center,
            "half_width": float(half_width),
            "wave_win": wave[win],
            "flux_win": flux[win],
            "err_win": err[win],
            "wave_smooth": wave_smooth,
            "p155": np.percentile(model_arr, BAND_PERCENTILES[0], axis=0),
            "p845": np.percentile(model_arr, BAND_PERCENTILES[1], axis=0),
            "best_fit": best_fit,
        })
    return panels


NICE_STEPS = (1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)


def _nice_ceil(x):
    """Smallest m x 10^k >= x with m in NICE_STEPS (x > 0)."""
    if not np.isfinite(x) or x <= 0:
        return 1.0
    k = np.floor(np.log10(x))
    for m in NICE_STEPS:
        if m * 10 ** k >= x * (1 - 1e-9):
            return float(m * 10 ** k)
    return float(10 ** (k + 1))


def auto_ylim(panels, scale=1e18):
    """Shared y range for the line panels (in units of 1/scale).

    Top: 10% headroom over the highest data+error or band edge, rounded up to a nice
    value. Bottom: -1/15 of the top, lowered only if the *model* (not single noisy
    pixels) goes below it. The pre-markhor panels hard-coded (-2, 30) for their one
    galaxy, which this rule reproduces.
    """
    def finite(arrays):
        x = np.concatenate([np.ravel(np.asarray(a, dtype=float)) for a in arrays] or [[]])
        x = x[np.isfinite(x)] * scale
        return x

    # The model is NaN outside the fit's continuum windows, so skip non-finite values.
    hi = finite([d["flux_win"] + d["err_win"] for d in panels] + [d["p845"] for d in panels])
    lo = finite([np.minimum(d["p155"], d["best_fit"]) for d in panels])
    top = _nice_ceil(1.1 * hi.max()) if hi.size else 1.0
    bottom = -top / 15.0
    if lo.size and lo.min() - 0.05 * top < bottom:
        bottom = float(lo.min() - 0.05 * top)
    return bottom, top


# ---------------------------------------------------------------------------
# drawing
# ---------------------------------------------------------------------------

def draw_emission_line_panels(axes, panels, *, xlabel_fs=16, ylabel_fs=20, tick_fs=14,
                              annot_fs=14, lw_scale=1.0, ylim=None):
    """Draw the precomputed panels onto ``axes`` (one axes per panel).

    Fluxes are scaled to 1e-18, matching the y-axis label. ``ylim=None`` picks a shared
    range with ``auto_ylim``. The ``*_fs`` defaults reproduce the standalone figure.
    """
    if len(axes) != len(panels):
        raise ValueError("Got {} axes for {} panels.".format(len(axes), len(panels)))
    if ylim is None:
        ylim = auto_ylim(panels)

    for ax, d in zip(axes, panels):
        ax.step(d["wave_win"], d["flux_win"] * 1e18, where="mid", color="black",
                lw=1.0 * lw_scale, label="Data", zorder=5)
        ax.fill_between(d["wave_win"], (d["flux_win"] - d["err_win"]) * 1e18,
                        (d["flux_win"] + d["err_win"]) * 1e18,
                        step="mid", color="gray", alpha=0.3, zorder=4)

        ax.fill_between(d["wave_smooth"], d["p155"] * 1e18, d["p845"] * 1e18,
                        color="tab:red", alpha=0.35, zorder=2)
        ax.plot(d["wave_smooth"], d["best_fit"] * 1e18, color="tab:red",
                lw=1.5 * lw_scale, label="Best fit", zorder=6)

        ax.text(0.50, 0.98, d["label"], transform=ax.transAxes, fontsize=annot_fs,
                va="top", ha="center", color="black")

        ax.set_xlabel(LAMBDA_LABEL, fontsize=xlabel_fs)
        ax.set_xlim(d["center"] - d["half_width"], d["center"] + d["half_width"])
        ax.set_ylim(*ylim)
        interior_ticks(ax, labelsize=tick_fs)

    axes[0].set_ylabel(FLAMBDA_LABEL, fontsize=ylabel_fs)
