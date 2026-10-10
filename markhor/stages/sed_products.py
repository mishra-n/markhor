"""sed_products: posterior summaries, per-sample arrays, calibration samples, SED-panel arrays.

Reattaches the sed_fit posterior to the galaxy rebuilt from fit_settings.json (the same
code path as the fit, checked bit for bit through ``data_sha1``) and reduces it with
markhor.sed.products. Nothing is refitted and nothing is written under sed_fit/.

L_bol and M* are on bagpipes' internal cosmology, FlatLambdaCDM(H0=70, Om0=0.3); a
different target cosmology is only reported.
"""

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
    if coefs is None:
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
    if settings.get("model_frame") and coefs.shape[1] > 1:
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
    absorption = stellar_absorption(ctx, fit, spectrum_full, settings, arrays["chain_index"], meta["z"])
    panel = prod.sed_panel_data(fit, arrays["params"][best], calib_best, spectrum_full,
                                float(bp.bin_width), settings)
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
        "cosmology_dl2_ratio": float(cosmo_ratio),
        "stellar_absorption": absorption,
    }, **extra)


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
