"""sed_products: posterior summaries, per-sample arrays, calibration samples, SED-panel arrays.

Reattaches the sed_fit posterior to the galaxy rebuilt from fit_settings.json (the same
code path as the fit, checked bit for bit through ``data_sha1``) and reduces it with
markhor.sed.products. Nothing is refitted and nothing is written under sed_fit/.

A slit target (spectrum_source slit) has a photometry-only fit: its calibration samples come from
the slit spectrum fitted against every posterior sample's model spectrum (markhor.sed.slitcal),
and its stellar absorption from those model spectra on the slit's grid.

L_bol and M* are on bagpipes' internal cosmology, FlatLambdaCDM(H0=70, Om0=0.3); a
different target cosmology is only reported.
"""

import math

import numpy as np

from markhor.cosmo import luminosity_distance_cm
from markhor.sed import fit as sedfit
from markhor.sed import products as prod

CALIB_TOLERANCE = 1e-9


def run(ctx):
    settings = sedfit.read_settings(ctx.require("sed_fit", "settings"))
    # a fit with a ``lines`` component is evaluated with the same runtime patch it was fitted with
    with sedfit.line_patch(settings):
        return _run(ctx, settings)


def _run(ctx, settings):
    cfg = ctx.cfg
    bp = cfg.bagpipes
    log = ctx.log

    posterior = ctx.require("sed_fit", "posterior")
    if settings["name"] != cfg.name:
        raise RuntimeError("fit_settings.json is for '{}', not '{}'".format(settings["name"], cfg.name))
    changed = sedfit.changed_inputs(settings)
    if changed:
        log.warning("inputs changed since the fit (the rebuilt data are checked next): %s", changed)

    fit = prod.reattach(settings, ctx.layout.stage_dir("sed_fit", create=False), bp.n_posterior)
    arrays, meta = prod.posterior_arrays(fit, bp.sfr_timescale_myr)
    summary = prod.summary(arrays, meta)
    best = summary["best_index"]
    n = summary["n_samples"]
    log.info("%d of %d chain samples; best (min chisq_phot) = sample %d", n, meta["chain_length"], best)
    if n < meta["chain_length"]:
        log.warning("bagpipes.n_posterior = %d keeps a random subset of the chain", bp.n_posterior)

    order = prod.sample_order(fit)
    coefs = prod.calib_coefficients(fit)
    from markhor.registry import spectrum_source
    slit = None
    if coefs is None and spectrum_source(cfg) == "slit":
        slit = slit_calibration(ctx, fit, order, meta["z"])
        coefs, domain, calib_best, calib_err = slit["coefs"], slit["domain"], None, None
    elif coefs is None:
        # No spectrum, no calibration: the identity polynomial.
        coefs, domain, calib_best, calib_err = np.ones((n, 1)), [0.0, 1.0], None, None
    else:
        domain = [float(w) for w in settings["spec_domain"]]
        if coefs.shape[1] != settings["calib_order"] + 1:
            raise RuntimeError("posterior has {} calib coefficients, fit_settings says order {}".format(
                coefs.shape[1], settings["calib_order"]))
        if list(fit.galaxy.spectrum[[0, -1], 0]) != domain:
            raise RuntimeError("fitted spectrum spans {}, fit_settings spec_domain is {}".format(
                fit.galaxy.spectrum[[0, -1], 0], domain))
        calib_err = prod.calib_check(fit, coefs, domain)
        log.info("calib_factor vs bagpipes' calib model: max |diff| = %.2e", calib_err)
        if not calib_err <= CALIB_TOLERANCE:
            raise RuntimeError("markhor.sed.calib does not reproduce bagpipes' calibration "
                               "(max |diff| {:.3g})".format(calib_err))
        calib_best = np.asarray(fit.posterior.samples["calib"], dtype=float)[order][best]
    frame = {}
    if slit is not None:
        # a vacuum domain (no frame), and the fitted (undrawn) coefficients beside the drawn ones
        frame = {"coefs_fit": slit["coefs_fit"], "source": np.asarray("slit"),
                 "scale_measured": np.asarray(bool(slit["scale_measured"])),
                 "k_median": np.float64(slit["scale"])}
    elif settings.get("model_frame") and coefs.shape[1] > 1:
        # the domain is in bagpipes' frame; calib_factor moves vacuum wavelengths there
        frame = {"frame": np.asarray(settings["model_frame"]), "z": np.float64(settings["z"])}
    np.savez(str(ctx.product("calib")), coefs=coefs, domain=np.asarray(domain, dtype=float),
             medium=np.asarray("vacuum"), chain_index=arrays["chain_index"], **frame)

    d_l2 = 4.0 * np.pi * luminosity_distance_cm(ctx.cosmo, meta["z"]) ** 2
    cosmo_ratio = d_l2 / meta["lum_flux"]
    if abs(cosmo_ratio - 1.0) > 1e-3:
        log.warning("cosmology '%s' differs from bagpipes' by %+.2f%% in d_L^2; L_bol and M* stay on "
                    "bagpipes' FlatLambdaCDM(H0=70, Om0=0.3)", cfg.cosmology, 100 * (cosmo_ratio - 1))

    spectrum_full = np.asarray(fit.posterior.samples["spectrum_full"], dtype=float)[order]
    if slit is not None:
        absorption = slit_absorption(ctx, slit, arrays["chain_index"], meta["z"])
    else:
        absorption = stellar_absorption(ctx, fit, spectrum_full, settings, arrays["chain_index"], meta["z"])
    panel = prod.sed_panel_data(fit, arrays["params"][best], calib_best, spectrum_full,
                                float(bp.bin_width), settings)
    if slit is not None and slit["scale_measured"]:
        panel.update(slit_panel(slit, best, panel, float(bp.bin_width)))
    if settings.get("wave_range"):
        panel["wave_range"] = np.asarray(settings["wave_range"], dtype=float)
    elif settings.get("spec_domain"):
        panel["wave_range"] = sedfit.from_model(settings["spec_domain"], settings)
    else:
        panel["wave_range"] = np.asarray([np.nan, np.nan])
    panel["run_dir"] = np.asarray(str(posterior))
    panel["best_index"] = np.asarray(best)
    np.savez(str(ctx.product("panel")), **panel)
    np.savez(str(ctx.product("posteriors")), **prod.npz_arrays(arrays, meta))
    extra = {}
    if "lines" in fit.fit_instructions:
        extra["lines"] = sed_lines(ctx, fit, order, arrays["chain_index"])
    ctx.write_json("summary", summary)

    for key in ("logmstar", "logsfr", "av", "l_bol"):
        p = summary[key]
        if p:
            log.info("%-9s %.4g (+%.3g / -%.3g)", key, p["p50"], p["p84"] - p["p50"], p["p50"] - p["p16"])
    return dict({
        "n_samples": n,
        "chain_length": meta["chain_length"],
        "best_index": best,
        "logmstar_p50": summary["logmstar"]["p50"],
        "logsfr_p50": summary["logsfr"]["p50"] if summary["logsfr"] else None,
        "l_bol_p50": summary["l_bol"]["p50"],
        "calib_max_abs_diff": calib_err,
        "slit_line_scale": None if slit is None else {
            "method": "EW x photometric model continuum (one scale per sample; the slit continuum is fitted nowhere)",
            "scale": slit["scale"], "scale_snr": slit["scale_snr"], "n_windows": slit["n_windows"],
            "scale_measured": bool(slit["scale_measured"]),
            "windows": [{"lines": r["lines"], "baseline_snr": r["baseline_snr"], "ratio": r["ratio"],
                         "used": r["used"]} for r in slit["windows"]]},
        "cosmology_dl2_ratio": float(cosmo_ratio),
        "stellar_absorption": absorption,
    }, **extra)


def slit_calibration(ctx, fit, order, z):
    """The slit lines' flux scale (markhor.sed.slitcal): every posterior sample's model spectrum on the
    slit's usable grid (bagpipes posterior.predict, smoothed to the slit's measured LSF), linefit's
    window model fitted to it (the model's continuum at each line, and the stellar absorption under
    the Balmer lines: markhor.sed.absorption), against linefit's own local baselines. The slit
    continuum enters only as those baselines under the lines; it is fitted nowhere else."""
    from astropy.io import fits
    from markhor import lines as L
    from markhor.linefit.model import model_from_chain
    from markhor.sed import absorption as ab
    from markhor.sed import slitcal
    log = ctx.log
    with fits.open(str(ctx.require("spectrum", "spectrum"))) as hdul:
        hdr = hdul["SPECTRUM"].header
        d = hdul["SPECTRUM"].data
        wave, flux, err = (np.array(d[c], dtype=float) for c in ("WAVE", "FLUX", "ERR"))
    if str(hdr.get("SPECSRC", "")).strip() != "slit":
        raise RuntimeError("spectrum_source is slit but spectrum_1d.fits has SPECSRC {!r}".format(hdr.get("SPECSRC")))
    lsf = str(hdr.get("LSFMEAS") or hdr["LSF"])
    good = np.flatnonzero(err > 0)
    lo, hi = int(good[0]), int(good[-1]) + 1                 # contiguous: spectres resamples onto it
    w, f, e = wave[lo:hi], flux[lo:hi], err[lo:hi]
    fit.posterior.predict(spec_wavs=L.vac_to_model(w, z))
    pred = np.asarray(fit.posterior.prediction["spectrum"], dtype=float)[order]
    pred = slitcal.convolve_to_lsf(w, pred, lsf)
    with np.load(str(ctx.require("linefit", "chain")), allow_pickle=False) as dch:
        chain = {k: dch[k] for k in dch.files}
    lm = model_from_chain(chain)
    absorption = ab.from_chain(chain, (w, f, e), w, pred, notch=None)      # model continuum + troughs
    samples = np.asarray(chain["samples"], dtype=float)
    cont_slit = lm.continuum_at(samples, lm.line_centres(samples))
    sc = ctx.cfg.slit_calib
    scfg = sc.to_dict() if hasattr(sc, "to_dict") else dict(sc)
    try:
        res = slitcal.ew_scale(absorption["continuum"], cont_slit, slitcal.window_lines(lm), seed=scfg.get("seed", 7))
    except ValueError as exc:
        # no window's baseline is detected: no EW anywhere, so no scale (the lines stay relative)
        log.warning("%s", exc)
        n_post = np.asarray(absorption["continuum"]).shape[0]
        res = {"k": np.ones(n_post), "windows": [], "scale": float("nan"), "scale_snr": 0.0, "n_windows": 0}
    for r in res["windows"]:
        log.info("line window %-26s baseline S/N %6.1f  model / slit continuum %.4g (+- %.0f%% model)%s",
                 "+".join(r["lines"]), r["baseline_snr"], r["ratio"], 100 * r["ratio_spread"],
                 "" if r["used"] else "  [not used]")
    log.info("slit line flux scale (EW x photometric model continuum, %d windows): %.4g (S/N %.1f)",
             res["n_windows"], res["scale"], res["scale_snr"])
    centres = np.median(lm.line_centres(samples), axis=0)
    res.update(wave=w, flux=f, err=e, pred=pred, lsf=lsf, absorption=absorption, lines=list(lm.lines),
               # order 0: the domain only marks where the scale applies (the whole usable spectrum)
               centres=centres, domain=[float(w[0]), float(w[-1])],
               coefs=res["k"][:, None], coefs_fit=res["k"][:, None])
    plot_slit_calibration(ctx.product("slit_calib_plot"), res, z, ctx.cfg.name, lm, chain)
    problems = slitcal.check(res, scfg.get("min_snr", 3.0))
    res["scale_measured"] = not problems
    if problems:
        # the slit continuum under the lines is too faint for EWs: the lines stay in the spectrum's
        # relative units (their ratios still hold); sfr reports no line SFR (kind no_flux_scale)
        log.warning("slit line flux scale not measured (%s): the lines stay in relative units, no line SFR",
                    "; ".join(problems))
        ones = np.ones_like(res["k"])[:, None]
        res.update(coefs=ones, coefs_fit=ones)
    return res


def slit_absorption(ctx, slit, chain_index, z):
    """stellar_absorption.npz from the model spectra on the slit's grid (computed with the scale):
    the flux linefit misses under each Balmer line, on the photometric scale."""
    out = slit["absorption"]
    np.savez(str(ctx.product("absorption")), lines=np.array(out["lines"]), balmer=out["balmer"],
             flux_missed=out["flux_missed"], ew_obs=out["ew_obs"], continuum=out["continuum"],
             chain_index=np.asarray(chain_index), n_pix=np.int64(out["n_pix"]), z=np.float64(z),
             method=np.array("linefit's window model fitted to each posterior sample's model spectrum on the "
                             "slit grid (bagpipes predict, smoothed to the slit LSF; markhor.sed.absorption)"))
    ew_rest = {}
    for j, name in enumerate(out["lines"]):
        if not out["balmer"][j]:
            continue
        p16, p50, p84 = np.nanpercentile(out["ew_obs"][:, j] / (1.0 + z), [16, 50, 84])
        ew_rest[name] = [float(p16), float(p50), float(p84)]
        ctx.log.info("stellar absorption under %-7s EW_rest %.2f (%.2f-%.2f) A", name, p50, p16, p84)
    return {"n_pix": out["n_pix"], "ew_rest_balmer": ew_rest}


def slit_panel(slit, best, panel, bin_width):
    """SED-panel arrays of the slit spectrum x its line flux scale (best sample), binned as the MUSE
    spectrum's are -- for display only: the slit continuum is not fitted."""
    w, f, e = slit["wave"], slit["flux"], slit["err"]
    k = float(slit["k"][best])
    fc = np.where(e > 0, f * k, np.nan)
    ec = np.where(e > 0, e * abs(k), np.nan)
    bw, bf, be = prod.bin_spectrum(w, fc, ec, bin_width)
    B = prod.bin_weights(w, fc, ec, bin_width)
    model_at_bw = B.dot(np.interp(w, panel["model_wave"], panel["model_flux"]))
    samp = slit["pred"].dot(B.T)
    return {"bw": bw, "bf": bf, "be": be, "model_at_bw": model_at_bw,
            "model_bw_err_lo": model_at_bw - np.percentile(samp, 16, axis=0),
            "model_bw_err_hi": np.percentile(samp, 84, axis=0) - model_at_bw,
            "spec_label": np.asarray("slit spectrum x line flux scale (display only)")}


def plot_slit_calibration(path, res, z, name, lm, chain):
    """The line flux scale's diagnostic: each line window's model / slit-baseline ratio (top), and
    the slit spectrum x k against the model in every line window (bottom)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from markhor.linefit.model import evaluate
    w, f, e, pred = res["wave"], res["flux"], res["err"], res["pred"]
    k = res["scale"]
    wins = [r for r in res["windows"]]
    n = len(lm.windows)
    fig = plt.figure(figsize=(14, 4.5 + 2.6 * int(math.ceil(n / 4.0))))
    gs = fig.add_gridspec(1 + int(math.ceil(n / 4.0)), 4, height_ratios=[1.3] + [1.0] * int(math.ceil(n / 4.0)),
                          hspace=0.45, wspace=0.25)
    ax = fig.add_subplot(gs[0, :])
    lam = [float(np.mean([lm.windows[r["window"]]["ref"]])) for r in wins]
    rat = [r["ratio"] for r in wins]
    err_r = [abs(r["ratio"]) / r["baseline_snr"] if r["baseline_snr"] > 0 else np.nan for r in wins]
    for x, y, ey, r in zip(lam, rat, err_r, wins):
        ax.errorbar([x], [y], yerr=[ey], fmt="o" if r["used"] else "x", color="k" if r["used"] else "0.6", ms=5)
        ax.annotate("+".join(r["lines"]), (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.axhline(k, color="tab:red", label="k = {:.3g} (S/N {:.1f}): the scale of every line".format(k, res["scale_snr"]))
    ax.fill_between([w[0], w[-1]], np.percentile(res["k"], 16), np.percentile(res["k"], 84), color="tab:red", alpha=0.15)
    ax.set_xlim(w[0], w[-1])
    ax.set_ylabel("model / slit local baseline")
    ax.set_xlabel("vacuum wavelength [A]")
    ax.legend(fontsize=8)
    ax.set_title("{}: slit line flux scale from the lines' EWs x the photometry-only model continuum (z = {:.4f}); the slit "
                 "continuum is fitted nowhere\nwhat to look for: the windows' ratios agreeing (a spread means the slit's "
                 "relative calibration departs from the model's shape)".format(name, z), fontsize=9)
    theta = np.median(np.asarray(chain["samples"], dtype=float), axis=0)
    med = np.median(pred, axis=0)
    for i, win in enumerate(lm.windows):
        a = fig.add_subplot(gs[1 + i // 4, i % 4])
        m = (w >= win["ref"] - 70) & (w <= win["ref"] + 70)
        a.plot(w[m], np.where(e[m] > 0, f[m] * k, np.nan), color="k", lw=0.6, drawstyle="steps-mid", label="slit x k")
        a.plot(w[m], med[m], color="tab:red", lw=1.0, label="model continuum")
        mod = evaluate(chain, w[m], theta)[0]
        a.plot(w[m], np.asarray(mod, dtype=float) * k, color="tab:blue", lw=0.8, label="line fit x k")
        a.set_title("+".join(n for n in lm.lines if lm.window_of.get(n) == i), fontsize=8)
        a.tick_params(labelsize=7)
        if i == 0:
            a.legend(fontsize=6)
    fig.savefig(str(path))
    plt.close(fig)


def sed_lines(ctx, fit, order, chain_index):
    """sed_lines.npz: per posterior sample (chain order, as calib_samples.npz), the fluxes
    of the lines fitted inside bagpipes (markhor.sed.elines). Returns the median fluxes."""
    from markhor.sed import elines
    out = elines.posterior_lines(fit, order)
    np.savez(str(ctx.product("lines")), chain_index=np.asarray(chain_index), **out)
    rec = {}
    for j, name in enumerate(out["lines"]):
        p16, p50, p84 = np.percentile(out["flux"][:, j], [16, 50, 84])
        rec[str(name)] = [float(p16), float(p50), float(p84)]
        ctx.log.info("%-11s F = %.4e (%.4e-%.4e)%s", name, p50, p16, p84,
                     "" if out["spec"][j] else "  [photometry only]")
    sv = np.percentile(out["sigma_v"], [16, 50, 84])
    ctx.log.info("lines: sigma_v %.1f (%.1f-%.1f) km/s", sv[1], sv[0], sv[2])
    return {"flux": rec, "sigma_v": [float(v) for v in sv],
            "phot_only": [str(n) for n, sp in zip(out["lines"], out["spec"]) if not sp]}


def stellar_absorption(ctx, fit, spectrum_full, settings, chain_index, z):
    """stellar_absorption.npz: per posterior sample (chain order, as calib_samples.npz), the
    emission-line flux linefit misses under the stellar continuum (markhor.sed.absorption).

    Not written without a fitted spectrum: the model is then not on the line fluxes' scale.
    Returns the median rest-frame EW per Balmer line for the stage summary.
    """
    from markhor.sed import absorption as ab
    log = ctx.log
    if not settings.get("spectrum_fits"):
        log.info("no spectrum was fitted: no stellar absorption under the lines")
        return None
    if "nebular" in fit.fit_instructions:
        raise RuntimeError("the bagpipes model has a nebular component, so spectrum_full is not a "
                           "stellar spectrum; markhor.sed.absorption needs it without one")
    with np.load(str(ctx.require("linefit", "chain")), allow_pickle=False) as d:
        chain = {k: d[k] for k in d.files}
    wave, flux, err = sedfit.read_spectrum(settings["spectrum_fits"])
    model_wave = sedfit.from_model(np.asarray(fit.posterior.model_galaxy.wavelengths, dtype=float)
                                   * (1.0 + z), settings)           # observed vacuum
    out = ab.from_chain(chain, (wave, flux, err), model_wave, spectrum_full, notch=ctx.cfg.muse.notch)
    np.savez(str(ctx.product("absorption")), lines=np.array(out["lines"]), balmer=out["balmer"],
             flux_missed=out["flux_missed"], ew_obs=out["ew_obs"], continuum=out["continuum"],
             chain_index=np.asarray(chain_index), n_pix=np.int64(out["n_pix"]), z=np.float64(z),
             method=np.array("linefit's window model fitted to each posterior sample's stellar "
                             "spectrum_full (markhor.sed.absorption)"))
    ew_rest = {}
    for j, name in enumerate(out["lines"]):
        if not out["balmer"][j]:
            continue
        p16, p50, p84 = np.nanpercentile(out["ew_obs"][:, j] / (1.0 + z), [16, 50, 84])
        ew_rest[name] = [float(p16), float(p50), float(p84)]
        log.info("stellar absorption under %-7s EW_rest %.2f (%.2f-%.2f) A, flux %.3e", name, p50, p16, p84,
                 float(np.median(out["flux_missed"][:, j])))
    return {"n_pix": out["n_pix"], "ew_rest_balmer": ew_rest}
