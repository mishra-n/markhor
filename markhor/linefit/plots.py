"""linefit diagnostics: data, model and residuals per window; corner plot."""

import numpy as np


def _unit(flux_scale):
    """Power of ten used for the plotted flux axis."""
    return 10.0 ** np.floor(np.log10(flux_scale)) if flux_scale > 0 else 1.0


def plot_fit(path, res, n_draw=200, seed=0):
    """One column per continuum window: data with the posterior-median model and its 68%
    band on a 10x finer grid, the continuum, masked pixels, and (data - model)/err."""
    import matplotlib.pyplot as plt

    lm, s = res["model"], res["samples"]
    wave, flux, err, fit = res["wave"], res["flux"], res["err"], res["fit_mask"]
    theta = res["theta_median"]
    draws = s[np.random.RandomState(seed).choice(len(s), size=min(n_draw, len(s)), replace=False)]
    unit = _unit(res["flux_scale"] / 10.0)
    windows = res["spec"]["windows"]
    centres = dict(zip(lm.lines, lm.line_centres(theta)))

    fig, axes = plt.subplots(2, len(windows), figsize=(4.2 * len(windows) + 1, 6.5), squeeze=False,
                             gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05})
    for k, w in enumerate(windows):
        ax, rax = axes[0, k], axes[1, k]
        sel = (wave >= w["lo"]) & (wave <= w["hi"])
        wv, fl, er, ft = wave[sel], flux[sel], err[sel], fit[sel]
        fine = np.linspace(w["lo"], w["hi"], 10 * max(sel.sum(), 2))
        model, cont = lm(theta, fine)
        band = np.array([lm(t, fine)[0] for t in draws])
        lo, hi = np.percentile(band, [16, 84], axis=0)

        ax.fill_between(wv, (fl - er) / unit, (fl + er) / unit, step="mid", color="0.8", lw=0)
        ax.step(wv, fl / unit, where="mid", color="k", lw=0.8)
        bad = ~ft
        if bad.any():
            ax.plot(wv[bad], np.where(np.isfinite(fl[bad]), fl[bad], 0.0) / unit, "x",
                    color="tab:orange", ms=4, label="masked")
        ax.fill_between(fine, lo / unit, hi / unit, color="tab:red", alpha=0.3, lw=0)
        ax.plot(fine, model / unit, color="tab:red", lw=1.2, label="median model")
        ax.plot(fine, cont / unit, color="tab:blue", lw=1.0, label="continuum")
        for n in w["lines"]:
            ax.axvline(centres[n], color="0.5", ls="--", lw=0.7)
            ax.text(centres[n] + 1.5, 0.97, n.replace("_", " "), rotation=90, va="top",
                    ha="left", fontsize=8, transform=ax.get_xaxis_transform())
        ax.set_title(w["name"])
        ax.set_xlim(w["lo"], w["hi"])
        ax.tick_params(labelbottom=False)

        mod_pix = lm(theta, wv)[0]
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (fl - mod_pix) / er
        rax.axhline(0, color="0.5", lw=0.7)
        rax.step(wv, np.where(ft, r, np.nan), where="mid", color="k", lw=0.8)
        rax.set_xlim(w["lo"], w["hi"])
        rax.set_ylim(-4.5, 4.5)
        rax.set_xlabel(r"$\lambda_{\rm obs}$ [Å, " + lm.medium + "]")
    axes[0, 0].set_ylabel(r"$f_\lambda$ [$10^{%d}$ erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$]"
                          % int(np.log10(unit)))
    axes[1, 0].set_ylabel("(data - model) / err")
    axes[0, 0].legend(loc="upper left", fontsize=8)
    fig.suptitle("emission-line fit: posterior median and 68% band (z = {:.5f} + dz)".format(lm.z))
    fig.savefig(str(path), bbox_inches="tight")
    plt.close(fig)


def plot_corner(path, res, max_samples=5000):
    """corner.corner of the samples (thinned by stride to at most ``max_samples``), with
    flux-like parameters rescaled for readable titles."""
    import matplotlib.pyplot as plt

    lm = res["model"]
    step = int(np.ceil(len(res["samples"]) / float(max_samples)))
    s = res["samples"][::step].copy()
    unit = _unit(res["flux_scale"])
    labels = []
    for i, lab in enumerate(lm.labels):
        if lab.startswith(("flux_", "cont_")):
            u = unit if not lab.endswith("_slope") else unit / 100.0
            s[:, i] /= u
            labels.append("{} [1e{:d}]".format(lab, int(round(np.log10(u)))))
        elif lab == "dz":
            s[:, i] *= 1e4
            labels.append("dz [1e-4]")
        else:
            labels.append(lab)
    try:
        import corner
    except ImportError:  # pragma: no cover - corner is in the fitting env
        corner = None
    if corner is not None:
        # no scatter points: corner rasterizes them, which costs GBs when saved to PDF
        fig = corner.corner(s, labels=labels, quantiles=[0.16, 0.5, 0.84], show_titles=True,
                            title_fmt=".3g", title_kwargs={"fontsize": 9},
                            label_kwargs={"fontsize": 9}, plot_datapoints=False)
    else:
        n = s.shape[1]
        fig, axes = plt.subplots(n, n, figsize=(1.6 * n, 1.6 * n))
        for i in range(n):
            for j in range(n):
                ax = axes[i, j]
                if j > i:
                    ax.axis("off")
                elif i == j:
                    ax.hist(s[:, i], bins=40, histtype="step", color="k")
                else:
                    ax.plot(s[:, j], s[:, i], ",", color="k", alpha=0.2)
                if i == n - 1:
                    ax.set_xlabel(labels[j], fontsize=7)
                if j == 0 and i > 0:
                    ax.set_ylabel(labels[i], fontsize=7)
    fig.savefig(str(path))
    plt.close(fig)
