"""linefit: emission-line MCMC fit of the uncalibrated MUSE spectrum, and equivalent widths.

Reads spectrum/spectrum_1d.fits (WAVE, FLUX, ERR) and writes chain.npz, ews.csv,
linefit_summary.json, linefit.pdf and corner.pdf (see markhor.linefit).
"""

import numpy as np
from astropy.io import fits

from markhor.lines import spectrum_props
from markhor.linefit import outputs, plots
from markhor.linefit.fitter import fit_spectrum


def read_spectrum(path):
    """(wave, flux, err, header) of the SPECTRUM extension."""
    with fits.open(str(path)) as hdul:
        d = hdul["SPECTRUM"].data
        hdr = hdul["SPECTRUM"].header.copy()
        return (np.array(d["WAVE"], dtype=float), np.array(d["FLUX"], dtype=float),
                np.array(d["ERR"], dtype=float), hdr)


def run(ctx):
    cfg = ctx.cfg
    wave, flux, err, hdr = read_spectrum(ctx.require("spectrum", "spectrum"))
    props = spectrum_props(cfg, hdr)
    if str(hdr.get("SPECSRC", "")).strip() != "slit":
        medium = cfg.muse.wave_medium
        spec_medium = {"air": "air", "vac": "vacuum"}.get(str(hdr.get("AIRORVAC", "")).strip())
        if spec_medium and spec_medium != medium:
            raise RuntimeError("spectrum_1d.fits is in {} wavelengths but muse.wave_medium is {}".format(
                spec_medium, medium))
    else:
        ctx.log.info("slit spectrum: %s wavelengths, LSF %s, no notch", props.medium, props.lsf)

    res = fit_spectrum(cfg, wave, flux, err, log=ctx.log, props=props)

    outputs.write_chain(ctx.product("chain"), res, cfg)
    ews = outputs.ew_table(res)
    outputs.write_ews(ctx.product("ews"), ews)
    summary = outputs.summary(res, cfg)
    ctx.write_json("summary", summary)
    plots.plot_fit(ctx.product("plot"), res, seed=int(cfg.lines.mcmc.seed))
    plots.plot_corner(ctx.product("corner"), res)

    for row in ews:
        ctx.log.info("%-11s flux %.3e (-%.1e +%.1e)  EW_obs %6.1f A  S/N %5.1f %s", row["line"],
                     row["flux"], row["flux_err_lo"], row["flux_err_hi"], row["ew_obs"], row["snr"],
                     "(tied to {})".format(row["tied_to"]) if row["tied_to"] else "")
    sv, dz = summary["sigma_v"], summary["dz"]
    ctx.log.info("sigma_v %.1f (%.1f, %.1f) km/s; dz %.2e (%.2e, %.2e)",
                 sv["p50"], sv["p16"], sv["p84"], dz["p50"], dz["p16"], dz["p84"])
    return {
        "lines": summary["lines"],
        "dropped": summary["dropped"],
        "line_flux_p50": {n: v["p50"] for n, v in summary["line_flux"].items()},
        "sigma_v": sv,
        "dz": dz,
        "chi2_dof_ml": summary["maximum_likelihood"]["chi2_dof"],
        "acceptance_fraction": summary["mcmc"]["acceptance_fraction"]["mean"],
        "kept_steps_over_max_tau": summary["mcmc"]["kept_steps_over_max_tau"],
        "n_samples": summary["mcmc"]["n_samples"],
        "seconds": summary["seconds"],
    }
