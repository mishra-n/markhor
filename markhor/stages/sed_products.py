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
    cfg = ctx.cfg
    bp = cfg.bagpipes
    log = ctx.log

    settings = sedfit.read_settings(ctx.require("sed_fit", "settings"))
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
    np.savez(str(ctx.product("calib")), coefs=coefs, domain=np.asarray(domain, dtype=float),
             medium=np.asarray("vacuum"), chain_index=arrays["chain_index"])

    d_l2 = 4.0 * np.pi * luminosity_distance_cm(ctx.cosmo, meta["z"]) ** 2
    cosmo_ratio = d_l2 / meta["lum_flux"]
    if abs(cosmo_ratio - 1.0) > 1e-3:
        log.warning("cosmology '%s' differs from bagpipes' by %+.2f%% in d_L^2; L_bol and M* stay on "
                    "bagpipes' FlatLambdaCDM(H0=70, Om0=0.3)", cfg.cosmology, 100 * (cosmo_ratio - 1))

    spectrum_full = np.asarray(fit.posterior.samples["spectrum_full"], dtype=float)[order]
    panel = prod.sed_panel_data(fit, arrays["params"][best], calib_best, spectrum_full,
                                float(bp.bin_width), settings)
    panel["wave_range"] = np.asarray(settings.get("wave_range") or settings.get("spec_domain")
                                     or [np.nan, np.nan], dtype=float)
    panel["run_dir"] = np.asarray(str(posterior))
    panel["best_index"] = np.asarray(best)
    np.savez(str(ctx.product("panel")), **panel)
    np.savez(str(ctx.product("posteriors")), **prod.npz_arrays(arrays, meta))
    ctx.write_json("summary", summary)

    for key in ("logmstar", "logsfr", "av", "l_bol"):
        p = summary[key]
        if p:
            log.info("%-9s %.4g (+%.3g / -%.3g)", key, p["p50"], p["p84"] - p["p50"], p["p50"] - p["p16"])
    return {
        "n_samples": n,
        "chain_length": meta["chain_length"],
        "best_index": best,
        "logmstar_p50": summary["logmstar"]["p50"],
        "logsfr_p50": summary["logsfr"]["p50"] if summary["logsfr"] else None,
        "l_bol_p50": summary["l_bol"]["p50"],
        "calib_max_abs_diff": calib_err,
        "cosmology_dl2_ratio": float(cosmo_ratio),
    }
