"""ism: gas-phase metallicity and ionization class from the calibrated emission lines.

Reads
    calib_lines/line_posteriors.npz   calibrated line-flux draws (``flux``, ``calib``,
                                      ``chain_index``, ``calib_index``, ``tied_to``)
    sfr/sfr_draws.npz                 per-draw A_V,gas (ism.dust: sfr) and log M*; its
                                      calib/chain indices must match line_posteriors.npz
    sed_products/sed_posteriors.npz   log M* when sfr_draws.npz has none, paired by
    sed_products/sed_summary.json     calib_index (else drawn from the summary, seeded)
    linefit/chain.npz                 only when ism.balmer_absorption_ew != 0
Writes
    ism.json, ism_draws.npz, ism_diagnostics.pdf

Dust (ism.dust): ``sfr`` corrects every draw with the sfr stage's A_V,gas of the same draw
(Balmer decrement or SED A_V, whichever sfr used) on the Calzetti curve
(markhor.sfr.line_attenuation); ``none`` leaves the lines uncorrected.

Stellar Balmer absorption: calib_lines adds it per galaxy from the bagpipes stellar model
(calib_lines.balmer_absorption: sed, the default), and the line fluxes read here carry it. The
fixed-EW correction below is the alternative for calib_lines.balmer_absorption: none (the two
are refused together). ism.balmer_absorption_ew (rest-frame A, default 0): linefit does
not model it, so a non-zero value adds EW_abs (1 + z) x the line-fit continuum back to every
Balmer line. The continuum is evaluated per draw from linefit/chain.npz: at the line centre
of the chain sample the draw used (line_posteriors.npz chain_index), through the linear
continuum of that line's window (markhor.linefit.model), and calibrated with the draw's
own calib factor. This was preferred over flux/ew_obs from ews.csv, a ratio of medians
that loses the pairing with the flux draws. The sfr stage does not apply this correction.

The analysis itself is markhor.ism (see its docstring for the conventions). A line or a
diagram that is missing gives ``available: false``; it never fails the stage.
"""

from collections import OrderedDict

import numpy as np

from markhor import ism as I
from markhor.lines import LINES, kind_of
from markhor.sfr import pct

DUST_SOURCES = ("sfr", "none")


def _load_npz(path):
    with np.load(str(path), allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def sfr_draws(ctx, post):
    """sfr/sfr_draws.npz, checked against line_posteriors.npz row by row (or None)."""
    p = ctx.optional("sfr", "draws")
    if p is None:
        return None
    d = _load_npz(p)
    n = post["flux"].shape[0]
    for key in ("calib_index", "chain_index"):
        if key in d and key in post and not np.array_equal(d[key], post[key]):
            raise RuntimeError("sfr/sfr_draws.npz {} does not match calib_lines/"
                               "line_posteriors.npz; rerun the sfr stage".format(key))
    if np.asarray(d.get("av_gas", np.zeros(n))).shape[0] != n:
        raise RuntimeError("sfr/sfr_draws.npz has {} draws, line_posteriors.npz {}; rerun the "
                           "sfr stage".format(np.asarray(d["av_gas"]).shape[0], n))
    return d


def dust(ctx, post, draws, method):
    """(A_V,gas per draw, ism.json dust record)."""
    n = post["flux"].shape[0]
    if method not in DUST_SOURCES:
        raise ValueError("ism.dust must be one of {} (got {!r})".format(DUST_SOURCES, method))
    if method == "none":
        return np.zeros(n), OrderedDict([("source", "none"), ("method", "none"),
                                         ("av_gas", None), ("law", None)])
    if draws is None:
        ctx.require("sfr", "draws")          # raises MissingInput with the rerun hint
    av = np.asarray(draws["av_gas"], dtype=float)
    rec = OrderedDict([
        ("source", "sfr"),
        ("method", str(draws["method"]) if "method" in draws else None),
        ("av_gas", pct(av)),
        ("law", "calzetti"),
        ("r_v", 4.05),
        ("frac_invalid", float(np.mean(~np.isfinite(av)))),
    ])
    return av, rec


def stellar_mass(ctx, post, draws, seed):
    """(log M* per draw or None, source)."""
    if draws is not None and "logmstar" in draws:
        m = np.asarray(draws["logmstar"], dtype=float)
        if np.any(np.isfinite(m)):
            return m, "sfr_draws"
    from markhor.stages.sfr import LOGM_KEYS, SedDraws
    summary = ctx.read_json("sed_products", "summary")
    posteriors = None
    p = ctx.optional("sed_products", "posteriors")
    if p is not None:
        posteriors = _load_npz(p)
    n = post["flux"].shape[0]
    sed = SedDraws(summary, posteriors, post.get("calib_index"),
                   int(post["n_calib"]) if "n_calib" in post else None, n,
                   np.random.default_rng([int(seed), 1]), ctx.log)
    m = sed.get("logmstar", LOGM_KEYS)
    return (None, None) if m is None else (np.asarray(m, dtype=float),
                                           "sed_products ({})".format(sed.pairing.get("logmstar")))


def balmer_absorption(ctx, lines, post, ew_rest, z):
    """({Balmer line: (n,) flux to add}, record) for ism.balmer_absorption_ew."""
    rec = OrderedDict([("ew_rest", float(ew_rest)), ("lines", []),
                       ("continuum", "linefit chain.npz continuum at the line centre, per "
                                     "draw (chain_index), x the draw's calib factor")])
    balmer = [x for x in lines if x in LINES and kind_of(x) == "balmer"]
    if not ew_rest or not balmer:
        return {}, rec
    from markhor.linefit.model import model_from_chain
    chain = _load_npz(ctx.require("linefit", "chain"))
    lm = model_from_chain(chain)
    theta = np.asarray(chain["samples"], dtype=float)[np.asarray(post["chain_index"])]
    cont = lm.continuum_at(theta, lm.line_centres(theta))
    out = {}
    for name in balmer:
        if name not in lm.lines:
            ctx.log.warning("%s is not in linefit/chain.npz; no stellar absorption added", name)
            continue
        c = cont[:, lm.lines.index(name)] * np.asarray(post["calib"])[:, lines.index(name)]
        out[name] = float(ew_rest) * (1.0 + float(z)) * c
        rec["lines"].append(name)
        rec.setdefault("flux_added", OrderedDict())[name] = pct(out[name])
    return out, rec


def run(ctx):
    cfg = ctx.cfg
    icfg = cfg.ism
    mcfg = icfg.metallicity
    seed = int(icfg.seed)
    post = _load_npz(ctx.require("calib_lines", "posteriors"))
    lines = [str(x) for x in post["lines"]]
    flux = np.asarray(post["flux"], dtype=float)
    n = flux.shape[0]

    corrected = str(post["balmer_absorption"]) if "balmer_absorption" in post else "none"
    if corrected != "none" and float(icfg.balmer_absorption_ew or 0.0) != 0.0:
        raise ValueError("calib_lines already added the stellar Balmer absorption (calib_lines."
                         "balmer_absorption: {}); set ism.balmer_absorption_ew to 0 or calib_lines."
                         "balmer_absorption to none".format(corrected))
    draws = sfr_draws(ctx, post)
    av, dust_rec = dust(ctx, post, draws, icfg.dust)
    logm, logm_source = stellar_mass(ctx, post, draws, seed)
    absorption, abs_rec = balmer_absorption(ctx, lines, post,
                                            float(icfg.balmer_absorption_ew or 0.0), cfg.z)
    abs_rec["calib_lines"] = corrected
    if corrected != "none" and "flux_uncorrected" in post:
        # Detections and limits are decided on the measured fluxes; calib_lines' stellar
        # absorption enters as markhor.ism's `absorption` term (added before the dust
        # correction), exactly like the fixed-EW correction would.
        flux = np.asarray(post["flux_uncorrected"], dtype=float)
        added = np.asarray(post["flux_absorption"], dtype=float)
        absorption = OrderedDict((name, added[:, j]) for j, name in enumerate(lines)
                                 if np.any(added[:, j] != 0))
        abs_rec["lines"] = list(absorption)
        abs_rec["flux_added"] = OrderedDict((k, pct(v)) for k, v in absorption.items())
        abs_rec["continuum"] = "calib_lines (sed_products/stellar_absorption.npz, per draw)"

    res = I.analyse(
        lines, flux, av=av, logmstar=logm, absorption=absorption,
        min_snr=float(icfg.min_snr), limit_nsigma=float(icfg.limit_nsigma),
        indices=mcfg.indices, grid=list(mcfg.grid), prior=mcfg.prior,
        bimodal_min_weight=float(mcfg.bimodal_min_weight), calibration=mcfg.calibration,
        diagrams=list(icfg.diagrams), use_pp04=bool(icfg.pp04),
        rng=np.random.default_rng([seed, 0]), dust_known=dust_rec["method"] in ("balmer", "sed"))
    dust_rec["dust_known"] = dust_rec["method"] in ("balmer", "sed")
    if not dust_rec["dust_known"]:
        ctx.log.info("no dust correction: dust-sensitive indices (R2, O32, R23, ...) enter one-sided")

    out = OrderedDict([
        ("dust", dust_rec),
        ("balmer_absorption", abs_rec),
        ("min_snr", float(icfg.min_snr)),
        ("limit_nsigma", float(icfg.limit_nsigma)),
        ("logmstar", OrderedDict([("source", logm_source),
                                  ("pct", pct(logm) if logm is not None else None)])),
        ("lines", res["lines"]),
        ("indices", res["indices"]),
        ("metallicity", res["metallicity"]),
        ("classification", res["classification"]),
        ("n_draws", int(n)),
        ("seed", seed),
        ("references", list(I.REFERENCES)),
    ])
    ctx.write_json("summary", out)

    arrays = dict(res["arrays"])
    arrays.update(
        av_gas=np.asarray(av, dtype=float),
        logmstar=np.full(n, np.nan) if logm is None else np.asarray(logm, dtype=float),
        calib_index=np.asarray(post.get("calib_index", np.full(n, -1))),
        chain_index=np.asarray(post.get("chain_index", np.full(n, -1))),
        seed=np.int64(seed), n_draws=np.int64(n))
    np.savez(str(ctx.product("draws")), **arrays)

    try:
        plot_diagnostics(ctx.product("plot"), res, logm, usetex=True, seed=seed)
    except Exception as exc:              # LaTeX problems must not lose the products
        ctx.log.warning("usetex rendering failed (%s); plotting without LaTeX", exc)
        plot_diagnostics(ctx.product("plot"), res, logm, usetex=False, seed=seed)

    _log(ctx.log, out)
    met = out["metallicity"]
    return OrderedDict([
        ("dust", dust_rec["method"]),
        ("indices_used", met.get("indices_used")),
        ("limits_used", met.get("limits_used")),
        ("oh12", met.get("oh12")),
        ("bimodal", met.get("bimodal")),
        ("branches", [(b["oh12"], b["weight"]) for b in met.get("branches") or []]),
        ("classes", OrderedDict((k, (v.get("class"), v.get("fraction")))
                                for k, v in out["classification"].items() if v["available"])),
    ])


def _fmt(p, spec="{:.3f}"):
    if not p:
        return "n/a"
    f = "{} (+{}/-{})".format(spec, spec, spec)
    return f.format(p["p50"], p["p84"] - p["p50"], p["p50"] - p["p16"])


def _log(log, out):
    log.info("dust: %s (%s), A_V,gas %s", out["dust"]["source"], out["dust"]["method"],
             _fmt(out["dust"]["av_gas"]))
    for name, rec in out["lines"].items():
        lim = "" if rec["detected"] else "  F_lim(obs) {:.3e}".format(rec["limit"]["flux_obs"])
        log.info("%-15s S/N %6.1f %s  F_corr %s%s", name,
                 rec["snr"] if rec["snr"] is not None else float("nan"),
                 "detected" if rec["detected"] else "LIMIT   ",
                 _fmt(rec["flux_corr"], "{:.3e}"), lim)
    for name, rec in out["indices"].items():
        if rec["pct"] is not None:
            log.info("%-6s %-9s %s", name, rec["kind"], _fmt(rec["pct"]))
    met = out["metallicity"]
    if met.get("available"):
        log.info("12+log(O/H) %s from %s (limits: %s); bimodal %s; branches %s",
                 _fmt(met["oh12"]), met["indices_used"], met["limits_used"] or "none",
                 met["bimodal"], ", ".join("{:.2f} ({:.2f})".format(b["oh12"], b["weight"])
                                           for b in met["branches"]))
        for f in met.get("flags", []):
            log.warning("metallicity: %s", f)
    else:
        log.info("metallicity not available: %s", met.get("reason"))
    for k in ("pp04_n2", "pp04_o3n2"):
        rec = met.get(k)
        if rec and rec.get("available"):
            log.info("%s: %s (%s)", k, _fmt(rec["oh12"]), rec["kind"])
    for name, rec in out["classification"].items():
        if rec["available"]:
            log.info("%-8s %s %.2f  %s %s", name, rec["class"], rec["fraction"],
                     dict(rec["fractions"]), rec["flags"] or "")
        else:
            log.info("%-8s not available: %s", name, rec.get("reason"))


# ---------------------------------------------------------------------------
# diagnostics plot
# ---------------------------------------------------------------------------

AXIS_LABELS = {
    "N2": r"$\log\,([\mathrm{NII}]\,6585/\mathrm{H}\alpha)$",
    "S2": r"$\log\,([\mathrm{SII}]\,6718{+}6732/\mathrm{H}\alpha)$",
    "O1": r"$\log\,([\mathrm{OI}]\,6302/\mathrm{H}\alpha)$",
    "R2": r"$\log\,([\mathrm{OII}]\,3727{+}3729/\mathrm{H}\beta)$",
    "R3": r"$\log\,([\mathrm{OIII}]\,5008/\mathrm{H}\beta)$",
    "logmstar": r"$\log\,(M_\star/M_\odot)$",
}
XLIM = {"nii_bpt": (-2.2, 0.7), "sii_bpt": (-1.5, 0.8), "oi_bpt": (-2.6, 0.2),
        "mex": (6.5, 12.0), "blue": (-1.0, 1.6)}
YLIM = (-1.2, 1.5)
CLOUD = 1500


def _boundaries(ax, name, xlim, lw=1.0):
    x = np.linspace(xlim[0], xlim[1], 800)
    with np.errstate(divide="ignore", invalid="ignore"):
        if name == "nii_bpt":
            m = x < 0.05
            ax.plot(x[m], I.kauffmann03(x[m]), "k--", lw=lw)
            m = x < 0.47
            ke = I.kewley01_nii(x)
            ax.plot(x[m], ke[m], "k-", lw=lw)
            s = I.schawinski07(x)
            m = (x >= 0.47) | (s >= ke)
            m &= x > -0.2
            ax.plot(x[m], s[m], "k:", lw=lw)
        elif name in ("sii_bpt", "oi_bpt"):
            ke = I.kewley01_sii if name == "sii_bpt" else I.kewley01_oi
            k6 = I.kewley06_sii if name == "sii_bpt" else I.kewley06_oi
            asym = 0.32 if name == "sii_bpt" else -0.59
            m = x < asym
            ax.plot(x[m], ke(x)[m], "k-", lw=lw)
            s = k6(x)
            m = (x >= asym) | (s >= ke(x))
            ax.plot(x[m], s[m], "k:", lw=lw)
        elif name == "mex":
            ax.plot(x, I.mex_upper(x), "k-", lw=lw)
            ax.plot(x, I.mex_lower(x), "k--", lw=lw)
        elif name == "blue":
            m = x < 0.92
            ax.plot(x[m], I.blue_sf_agn(x[m]), "k-", lw=lw)
            s = I.blue_sy2_liner(x)
            m = (x >= 0.92) | (s >= I.blue_sf_agn(x))
            ax.plot(x[m], s[m], "k:", lw=lw)


def _reason(ax, text, esc):
    ax.text(0.5, 0.06, esc(text or ""), transform=ax.transAxes, ha="center", va="bottom",
            fontsize=7, color="0.25", wrap=True,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.9))


def _diagram_panel(ax, name, rec, res, logm, esc, rng):
    d = I.DIAGRAMS[name]
    xlim = list(XLIM[name])
    if name == "mex" and logm is not None and np.any(np.isfinite(logm)):
        xlim[0] = min(xlim[0], float(np.nanpercentile(logm, 1)) - 0.3)
    ax.set_xlim(*xlim)
    ax.set_ylim(*YLIM)
    ax.set_xlabel(AXIS_LABELS[d["x"]])
    ax.set_ylabel(AXIS_LABELS[d["y"]])
    _boundaries(ax, name, xlim)
    if not rec["available"]:
        ax.set_title(esc(d["label"]) + ": not available", fontsize=10)
        _reason(ax, rec.get("reason"), esc)
        return
    ixs = res["index_draws"]
    x = np.asarray(logm, dtype=float) if d["x"] == "logmstar" else ixs[d["x"]]["values"]
    y = ixs[d["y"]]["values"]
    ok = np.isfinite(x) & np.isfinite(y)
    idx = np.flatnonzero(ok)
    if idx.size > CLOUD:
        idx = rng.choice(idx, CLOUD, replace=False)
    ax.scatter(x[idx], y[idx], s=2, color="tab:blue", alpha=0.15, lw=0, rasterized=True)
    xm, ym = np.median(x[ok]), np.median(y[ok])
    ax.plot(xm, ym, "o", color="tab:red", ms=5, mec="k", zorder=5)
    arrow = dict(arrowstyle="->", color="tab:red", lw=1.2)
    for lim in rec.get("limits", []):
        sgn = -1.0 if lim["kind"] == "upper" else 1.0
        if lim["axis"] == "x":
            ax.annotate("", xy=(xm + 0.4 * sgn, ym), xytext=(xm, ym), arrowprops=arrow)
        else:
            ax.annotate("", xy=(xm, ym + 0.4 * sgn), xytext=(xm, ym), arrowprops=arrow)
    frac = ", ".join("{} {:.2f}".format(esc(k), v) for k, v in rec["fractions"].items())
    ax.set_title("{}: {}".format(esc(d["label"]), frac), fontsize=9)


def _posterior_panel(ax, met, arrays, esc):
    grid = arrays["oh12_grid"]
    lo, hi = I.CURTI2020_RANGE
    ax.axvspan(grid[0], lo, color="0.9", lw=0)
    ax.axvspan(hi, grid[-1], color="0.9", lw=0)
    ax.set_xlim(grid[0], grid[-1])
    ax.set_xlabel(r"$12+\log(\mathrm{O/H})$")
    ax.set_ylabel("posterior density")
    if not met.get("available"):
        ax.set_title("metallicity: not available", fontsize=10)
        _reason(ax, met.get("reason"), esc)
        return
    step = grid[1] - grid[0]
    s = arrays["oh12"][np.isfinite(arrays["oh12"])]
    ax.hist(s, bins=np.arange(grid[0], grid[-1] + step, 0.02), density=True, color="tab:blue",
            alpha=0.35, lw=0)
    ax.plot(grid, arrays["oh12_posterior"] / step, color="tab:blue", lw=1.2)
    for b in met["branches"]:
        ax.axvline(b["oh12"], color="tab:red", lw=1.0, ls="--")
        ax.text(b["oh12"], 0.97, " {:.2f} ({:.2f})".format(b["oh12"], b["weight"]),
                transform=ax.get_xaxis_transform(), rotation=90, va="top", ha="right",
                fontsize=8, color="tab:red")
    for key, color in (("pp04_n2", "tab:green"), ("pp04_o3n2", "tab:purple")):
        rec = met.get(key)
        if rec and rec.get("available") and rec.get("oh12"):
            ax.axvline(rec["oh12"]["p50"], color=color, lw=1.0, ls=":")
    p = met["oh12"]
    ax.set_title(r"$12+\log(\mathrm{{O/H}}) = {:.2f}^{{+{:.2f}}}_{{-{:.2f}}}$ ({})".format(
        p["p50"], p["p84"] - p["p50"], p["p50"] - p["p16"], esc(", ".join(met["indices_used"]))),
        fontsize=9)


def _calibration_panel(ax, name, ix, met):
    grid = np.linspace(7.0, 9.3, 400)
    model = I.curti_log_ratio(name, grid)
    rms = I.CURTI2020[name]["rms"]
    ax.plot(grid, model, color="k", lw=1.0)
    ax.fill_between(grid, model - rms, model + rms, color="0.8", lw=0)
    lo, hi = I.CURTI2020_RANGE
    ax.axvline(lo, color="0.6", lw=0.6)
    ax.axvline(hi, color="0.6", lw=0.6)
    p = pct(ix["values"])
    if p is not None:
        ax.axhspan(p["p16"], p["p84"], color="tab:blue", alpha=0.3, lw=0)
        ax.axhline(p["p50"], color="tab:blue", lw=1.0)
        if ix["kind"] in ("upper", "lower"):
            ax.annotate("", xy=(0.92, 0.5 + (-0.3 if ix["kind"] == "upper" else 0.3)),
                        xytext=(0.92, 0.5), xycoords="axes fraction",
                        arrowprops=dict(arrowstyle="->", color="tab:blue", lw=1.2))
    for b in met.get("branches") or []:          # one shaded 16-84 range per branch
        q = b.get("pct")
        if q:
            ax.axvspan(q["p16"], q["p84"], color="tab:red", alpha=0.08 + 0.2 * b["weight"], lw=0)
    ax.set_xlim(grid[0], grid[-1])
    near = (grid >= lo - 0.3) & (grid <= hi + 0.2)          # y range: the curve near the
    ys = list(model[near])                                   # calibrated range + the data
    if p is not None:
        ys += [p["p16"], p["p84"]]
    ax.set_ylim(min(ys) - 0.3, max(ys) + 0.3)
    ax.set_xlabel(r"$12+\log(\mathrm{O/H})$")
    ax.set_ylabel(r"$\log\,\mathrm{{{}}}$".format(name))
    ax.set_title("{} ({}; RMS {:.2f})".format(name, ix["kind"], rms), fontsize=9)


def plot_diagnostics(path, res, logm, usetex=True, seed=0):
    """BPT/MEx/blue panels with the draw clouds, the metallicity posterior and one Curti
    calibration curve per index used. ``seed`` (ism.seed) picks the plotted draws."""
    import matplotlib.pyplot as plt
    from markhor.plots.style import interior_ticks, tex_escape

    if usetex:
        def esc(s):
            return tex_escape(s).replace(">", "$>$").replace("<", "$<$")
    else:
        def esc(s):
            return str(s)
    diagrams = list(res["classification"])
    met = res["metallicity"]
    used = list(met.get("indices_used") or [])
    ncol = max(len(diagrams), 1 + len(used), 2)
    rng = np.random.default_rng([int(seed), 2])
    rc = {"text.usetex": usetex, "font.family": "serif", "font.size": 10}
    with plt.rc_context(rc):
        fig, axes = plt.subplots(2, ncol, figsize=(3.4 * ncol, 6.8), squeeze=False)
        try:
            for k, name in enumerate(diagrams):
                _diagram_panel(axes[0, k], name, res["classification"][name], res, logm, esc, rng)
            _posterior_panel(axes[1, 0], met, res["arrays"], esc)
            for k, name in enumerate(used):
                _calibration_panel(axes[1, 1 + k], name, res["index_draws"][name], met)
            for ax in axes.ravel():
                if not ax.has_data() and not ax.texts and not ax.lines:
                    ax.set_visible(False)
                else:
                    interior_ticks(ax)
            flags = met.get("flags") or []
            title = "ism diagnostics (Curti et al. 2020{})".format(
                "; bimodal" if met.get("bimodal") else "")
            if flags:
                title += "\n" + esc("; ".join(flags))
            fig.suptitle(title, fontsize=10)
            fig.tight_layout()
            fig.savefig(str(path))
        finally:
            plt.close(fig)
    return path
