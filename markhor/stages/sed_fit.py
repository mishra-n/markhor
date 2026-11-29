"""sed_fit: bagpipes (MultiNest) fit of the corrected photometry and the MUSE spectrum.

Writes pipes/posterior/<name>.h5 (galaxy ID = target name, run "."), fit_settings.json
and sed_fit.pdf. The data preparation is markhor.sed.fit, which sed_products reuses to
rebuild exactly the same galaxy.

A rerun starts from an empty pipes/ tree: bagpipes would otherwise reload an existing .h5
instead of fitting, and MultiNest would resume from leftover chain files.
"""

import shutil
import time

import numpy as np

from markhor.sed import fit as sedfit
from markhor.sed.calib import calib_factor
from markhor.sed.products import bin_spectrum


def run(ctx):
    cfg = ctx.cfg
    bp = cfg.bagpipes
    log = ctx.log

    phot_csv = ctx.require("phot_correct", "table")
    spec_fits = ctx.require("spectrum", "spectrum") if bp.use_spectrum else None
    linefit_summary = ctx.require("linefit", "summary") if sedfit.lines_in_sed(cfg) else None
    settings = sedfit.settings_from_config(cfg, phot_csv, spec_fits, linefit_summary)
    if spec_fits is not None:
        medium, from_header = sedfit.spectrum_medium(spec_fits, cfg.muse.wave_medium)
        if not from_header:
            log.warning("%s has no AIRORVAC; taking muse.wave_medium = %s", spec_fits, medium)
        elif medium != cfg.muse.wave_medium:
            log.warning("spectrum is in %s but muse.wave_medium is %s", medium, cfg.muse.wave_medium)
    for key in ("redshift", "calib"):
        if key in bp.fit_instructions:
            log.warning("bagpipes.fit_instructions.%s is replaced by markhor's", key)
    if spec_fits is None and "noise" in bp.fit_instructions:
        log.info("no spectrum is fitted: the `noise` component is left out of the fit")
    if settings["seed"] < 0:
        log.warning("bagpipes.seed < 0: MultiNest seeds from the clock, the fit is not reproducible")

    spectrum, photometry, counts = sedfit.load_fit_data(settings)
    settings["fit_instructions"] = sedfit.fit_instructions_from_config(cfg, settings=settings)
    if settings.get("lines_in_sed"):
        block = settings["lines_in_sed"]
        log.info("lines in the SED model: spectrum %s; photometry only (linefit prior) %s",
                 ", ".join(block["spec_lines"]) or "none", ", ".join(block["phot_lines"]) or "none")
    settings = sedfit.describe_data(settings, spectrum, photometry)
    log.info("bands %s", ", ".join(settings["bands"]))
    if spectrum is not None:
        lo, hi = sedfit.from_model(settings["spec_domain"], settings)
        log.info("spectrum: %d pixels fitted, %.2f-%.2f A vacuum (handed to bagpipes in its %s frame); "
                 "dropped %s", counts["kept"], lo, hi, settings.get("model_frame") or "vacuum",
                 ", ".join("{} {}".format(k, v) for k, v in counts.items() if k != "kept"))

    pipes = ctx.product("pipes")
    if pipes.exists():
        shutil.rmtree(str(ctx.layout.check_writable(pipes)))
    ctx.write_json("settings", settings)

    import bagpipes
    t0 = time.time()
    with sedfit.bagpipes_workdir(ctx.stage_dir), sedfit.line_patch(settings):
        galaxy = sedfit.make_galaxy(settings, spectrum, photometry)
        np.random.seed(settings["seed"])
        fit = bagpipes.fit(galaxy, settings["fit_instructions"])
        sampler = sedfit.fit_sampler()
        if sampler != "multinest":
            ctx.log.warning("MultiNest is not available: bagpipes samples with %s", sampler)
        with sedfit.seeded_multinest(settings["seed"]):
            fit.fit(verbose=False, n_live=settings["n_live"], sampler="multinest")
        seconds = time.time() - t0
        if not ctx.product("posterior").exists():
            raise RuntimeError("bagpipes wrote no posterior at {}".format(ctx.product("posterior")))

        samples = np.asarray(fit.results["samples2d"])
        params = list(fit.fitted_model.params)
        plot_fit(fit, settings, ctx.product("plot_fit"))
    return {
        "n_live": settings["n_live"],
        "seed": settings["seed"],
        "sampler": sampler,
        "n_samples": int(samples.shape[0]),
        "lnz": float(fit.results["lnz"]),
        "lnz_err": float(fit.results["lnz_err"]),
        "n_spec_pixels": settings["n_spec_pixels"],
        "spec_domain": settings["spec_domain"],
        "fit_seconds": round(seconds, 1),
        "median": {p: float(v) for p, v in zip(params, np.median(samples, axis=0))},
    }


def spectres_stellar(mg, wave):
    """The stellar model on ``wave`` (bagpipes' frame), resampled as bagpipes does."""
    import spectres
    zp1 = 1.0 + float(mg.model_comp["redshift"])
    return spectres.spectres(wave, mg.wavelengths * zp1, mg.spectrum_full, fill=0)


SWITCHED_OFF_RATIO = 100.0   # error > this x |flux|: a band switched off for the target (as plots.sed)
LABEL_DEX = 0.06             # photometry labels closer than this (log10 wavelength) are staggered
LABEL_LEVELS = (6, 15, 24)   # their heights above the point [pt]


def fit_labels(settings):
    """Short band names for the photometry ('$g$ HSC', 'F814W'; markhor.plots.style.short_title)."""
    from markhor.plots.style import short_title
    labels = settings.get("band_labels") or [None] * len(settings["bands"])
    return [short_title(lab, b) if lab else b for lab, b in zip(labels, settings["bands"])]


def label_offsets(waves, dex=LABEL_DEX, levels=LABEL_LEVELS):
    """A height (points) per label: the lowest level not taken by a label within ``dex``
    of it, bluest first."""
    lw = np.log10(np.asarray(waves, dtype=float))
    out = [levels[0]] * len(lw)
    placed = []
    for i in np.argsort(lw, kind="stable"):
        taken = set(lev for x, lev in placed if abs(lw[i] - x) < dex)
        lev = next((v for v in levels if v not in taken), levels[len(placed) % len(levels)])
        out[i] = lev
        placed.append((lw[i], lev))
    return out


def plot_fit(fit, settings, path):
    """Diagnostics: data vs the max-likelihood model, the calibration, 1-D marginals."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    samples = np.asarray(fit.results["samples2d"])
    params = list(fit.fitted_model.params)
    best = samples[int(np.argmax(fit.results["lnlike"]))]
    fm = fit.fitted_model
    fm.lnlike(best)
    mg = fm.model_galaxy
    z = float(settings["z"])
    galaxy = fit.galaxy
    has_spec = galaxy.spectrum_exists

    with plt.rc_context({"font.size": 9, "text.usetex": False}), PdfPages(str(path)) as pdf:
        n_rows = 3 if has_spec else 1
        fig, axes = plt.subplots(n_rows, 1, figsize=(8.5, 3.2 * n_rows), squeeze=False)
        axes = axes[:, 0]
        ax = axes[0]
        obs = sedfit.from_model(mg.wavelengths * (1.0 + z), settings)
        phot = galaxy.photometry
        sel = (obs > 0.8 * phot[:, 0].min()) & (obs < 1.2 * phot[:, 0].max())
        ax.plot(obs[sel], mg.spectrum_full[sel], color="0.6", lw=0.8, label="max-likelihood model")
        # bands switched off for this target (error x 1e6) are drawn hollow and do not set the y range
        on = ~(phot[:, 2] > SWITCHED_OFF_RATIO * np.abs(phot[:, 1]))
        ax.errorbar(phot[on, 0], phot[on, 1], yerr=phot[on, 2], fmt="o", color="k", ms=4,
                    label="photometry")
        if (~on).any():
            ax.plot(phot[~on, 0], phot[~on, 1], "o", mfc="none", mec="0.5", ms=4, label="switched off")
        ax.plot(phot[:, 0], mg.photometry, "s", mfc="none", mec="C3", ms=7, label="model photometry")
        for x, y, b, dy in zip(phot[:, 0], phot[:, 1], fit_labels(settings), label_offsets(phot[:, 0])):
            ax.annotate(b, (x, y), textcoords="offset points", xytext=(3, dy), fontsize=7)
        ax.set_xscale("log")
        ax.set_ylim(0, 1.5 * np.max(phot[on, 1] + phot[on, 2] if on.any() else phot[:, 1]))
        ax.set_xlabel("observed wavelength [A]")
        ax.set_ylabel("f_lambda [erg/s/cm2/A]")
        ax.set_title("{}: bagpipes fit, n_live={}, {} samples".format(
            settings["name"], settings["n_live"], samples.shape[0]))
        ax.legend(fontsize=7, frameon=False)

        if has_spec:
            wave_fit = galaxy.spectrum[:, 0]                      # bagpipes' frame
            wave = sedfit.from_model(wave_fit, settings)           # vacuum, for the axes
            flux, err = galaxy.spectrum[:, 1], galaxy.spectrum[:, 2]
            model = mg.spectrum[:, 1] / fm.calib.model
            stellar = None
            if "lines" in fm.model_components:
                # the stellar part alone: the model without the lines' profile
                stellar = spectres_stellar(mg, galaxy.spectrum[:, 0]) / fm.calib.model
            ax = axes[1]
            # break the lines across masked stretches
            gaps = np.nonzero(np.diff(wave) > 3 * np.median(np.diff(wave)))[0] + 1
            ax.plot(np.insert(wave, gaps, np.nan), np.insert(flux, gaps, np.nan), color="0.7",
                    lw=0.4, label="fitted MUSE pixels")
            bw, bf, _ = bin_spectrum(wave, flux, err, 50.0)
            ax.plot(bw, bf, "o", color="k", ms=2.5, label="50 A inverse-variance bins")
            ax.plot(np.insert(wave, gaps, np.nan), np.insert(model, gaps, np.nan), color="C3",
                    lw=0.8, label="model / calib")
            if stellar is not None:
                ax.plot(np.insert(wave, gaps, np.nan), np.insert(stellar, gaps, np.nan), color="C0",
                        lw=0.6, label="stellar part")
            good = np.isfinite(bf)
            lo, hi = np.min(bf[good]), np.max(bf[good])
            ax.set_ylim(lo - 0.5 * (hi - lo), hi + 0.5 * (hi - lo))
            ax.set_xlabel("vacuum wavelength [A]")
            ax.set_ylabel("f_lambda (uncalibrated)")
            ax.legend(fontsize=7, frameon=False)
            ax = axes[2]
            cols = [params.index("calib:{}".format(k)) for k in range(settings["calib_order"] + 1)]
            cal = calib_factor(samples[:, cols], settings["spec_domain"], wave_fit)
            p16, p50, p84 = np.percentile(cal, [16, 50, 84], axis=0)
            ax.fill_between(wave, p16, p84, color="C1", alpha=0.3, lw=0)
            ax.plot(wave, p50, color="C1", label="calib (posterior median, 16-84%)")
            ax.plot(wave, fm.calib.model, color="C3", lw=0.8, ls="--", label="max likelihood")
            ax.set_xlabel("vacuum wavelength [A]")
            ax.set_ylabel("data x calib = model")
            ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        n = len(params)
        ncol = 4
        nrow = int(np.ceil(n / float(ncol)))
        fig, axes = plt.subplots(nrow, ncol, figsize=(8.5, 2.0 * nrow), squeeze=False)
        for i, ax in enumerate(axes.ravel()):
            if i >= n:
                ax.axis("off")
                continue
            ax.hist(samples[:, i], bins=40, color="0.4", histtype="stepfilled")
            ax.axvline(best[i], color="C3", lw=0.8)
            ax.set_xlabel(params[i], fontsize=8)
            ax.set_yticks([])
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
