"""linefit products: chain.npz, ews.csv and linefit_summary.json (docs/products.md)."""

import csv
import json

import numpy as np

from markhor import lines as L

# (pandas is avoided on purpose: in the fitting env, importing it before matplotlib loads the
# system libstdc++ and breaks matplotlib's kiwisolver.)
EW_COLUMNS = ["line", "wave_rest_vac", "wave_obs", "flux", "flux_err_lo", "flux_err_hi",
              "ew_obs", "ew_obs_err_lo", "ew_obs_err_hi", "snr", "tied_to"]


def percentiles(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if not x.size:
        return {"p16": None, "p50": None, "p84": None}
    p16, p50, p84 = np.percentile(x, [16, 50, 84])
    return {"p16": float(p16), "p50": float(p50), "p84": float(p84)}


def sigma_v_samples(res):
    """The tied sigma_v, or (untied) the flux-weighted mean of the lines' sigma_v."""
    lm, s = res["model"], res["samples"]
    if "sigma_v" in lm.index:
        return s[:, lm.index["sigma_v"]]
    f = np.clip(lm.line_fluxes(s), 0.0, None)
    w = f / np.where(f.sum(axis=1) > 0, f.sum(axis=1), 1.0)[:, None]
    return np.sum(w * lm.line_sigmas(s), axis=1)


def chain_arrays(res, cfg):
    """Arrays of chain.npz. ``model_json`` lets markhor.linefit.model.evaluate rebuild the model."""
    lm, s, spec = res["model"], res["samples"], res["spec"]
    lines_cfg = cfg.lines.to_dict()
    return {
        "samples": s,
        "labels": np.array(lm.labels),
        "lines": np.array(lm.lines),
        "line_flux": lm.line_fluxes(s),
        "sigma_v": sigma_v_samples(res),
        "dz": s[:, lm.index["dz"]],
        "z": np.array(float(spec["z"])),
        "medium": np.array(spec["medium"]),
        "lsf": np.array(spec["lsf"]),
        "config_json": np.array(json.dumps(lines_cfg, sort_keys=True)),
        "tied_json": np.array(json.dumps(spec["tied"])),
        "model_json": np.array(json.dumps(spec)),
        "line_sigma_v": lm.line_sigmas(s),
        "log_prob": res["log_prob"],
        "theta_ml": res["theta_ml"],
    }


def write_chain(path, res, cfg):
    np.savez(str(path), **chain_arrays(res, cfg))


def ew_samples(res):
    """(flux, centre, continuum at the centre, EW) samples, each (n, n_line).

    EW = flux / continuum at the line centre (observed frame, A), NaN where the continuum
    is not positive (fit_emission_lines.py:155-176).
    """
    lm, s = res["model"], res["samples"]
    flux = lm.line_fluxes(s)
    centre = lm.line_centres(s)
    cont = lm.continuum_at(s, centre)
    with np.errstate(divide="ignore", invalid="ignore"):
        ew = np.where(cont > 0, flux / cont, np.nan)
    return flux, centre, cont, ew


def ew_table(res):
    """One dict per line with the ews.csv columns."""
    lm, spec = res["model"], res["spec"]
    flux, centre, _, ew = ew_samples(res)
    rows = []
    for j, name in enumerate(lm.lines):
        f, e = percentiles(flux[:, j]), percentiles(ew[:, j])
        half = 0.5 * (f["p84"] - f["p16"])
        has_ew = e["p50"] is not None
        rows.append({
            "line": name,
            "wave_rest_vac": L.rest_wavelength(name),
            "wave_obs": float(np.median(centre[:, j])),
            "flux": f["p50"],
            "flux_err_lo": f["p50"] - f["p16"],
            "flux_err_hi": f["p84"] - f["p50"],
            "ew_obs": e["p50"] if has_ew else float("nan"),
            "ew_obs_err_lo": e["p50"] - e["p16"] if has_ew else float("nan"),
            "ew_obs_err_hi": e["p84"] - e["p50"] if has_ew else float("nan"),
            "snr": f["p50"] / half if half > 0 else float("nan"),
            "tied_to": spec["tied"][name][0] if name in spec["tied"] else "",
        })
    return rows


def write_ews(path, rows):
    with open(str(path), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=EW_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(float(v)) if isinstance(v, float) else v) for k, v in r.items()})


def read_ews(path):
    """ews.csv as a list of dicts (numbers as float)."""
    with open(str(path)) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in EW_COLUMNS:
            if k not in ("line", "tied_to"):
                r[k] = float(r[k])
    return rows


def summary(res, cfg):
    lm, spec, s = res["model"], res["spec"], res["samples"]
    mc = cfg.lines.mcmc
    ndim, n_pix = lm.ndim, res["n_pix"]
    dof = n_pix - ndim
    masks = res["masks"]
    inwin = masks["window"]
    tau = res["tau"]
    n_kept_steps = (int(mc.nsteps) - int(mc.burnin))
    flux = lm.line_fluxes(s)
    dz = s[:, lm.index["dz"]]
    return {
        "lines": lm.lines,
        "dropped": res["dropped"],
        "notes": res["notes"],
        "tied": spec["tied"],
        "free_ratios": spec["ratios"],
        "windows": [{k: w[k] for k in ("name", "lines", "lo", "hi", "ref")} for w in spec["windows"]],
        "medium": spec["medium"],
        "z": spec["z"],
        "pixels": {
            "fitted": int(n_pix),
            "in_windows": int(inwin.sum()),
            "invalid_in_windows": int((inwin & ~masks["valid"]).sum()),
            "notch_in_windows": int((inwin & masks["notch"]).sum()),
            "sky_in_windows": int((inwin & masks["sky"] & masks["valid"]).sum()),
        },
        "labels": lm.labels,
        "bounds": spec["bounds"],
        "maximum_likelihood": {
            "theta": dict(zip(lm.labels, map(float, res["theta_ml"]))),
            "chi2": res["chi2_ml"], "dof": dof,
            "chi2_dof": res["chi2_ml"] / dof if dof > 0 else None,
            "success": res["ml_success"], "message": res["ml_message"],
        },
        "posterior_median": {
            "theta": dict(zip(lm.labels, map(float, res["theta_median"]))),
            "chi2": res["chi2_median"],
            "chi2_dof": res["chi2_median"] / dof if dof > 0 else None,
        },
        "mcmc": {
            "nwalkers": res["nwalkers"], "nsteps": int(mc.nsteps), "burnin": int(mc.burnin),
            "thin": int(mc.thin), "seed": int(mc.seed), "n_samples": int(len(s)),
            "acceptance_fraction": {"mean": float(np.mean(res["acceptance"])),
                                    "min": float(np.min(res["acceptance"])),
                                    "max": float(np.max(res["acceptance"]))},
            "autocorr_time": {k: (None if not np.isfinite(t) else float(t))
                              for k, t in zip(lm.labels, tau)},
            "kept_steps_over_max_tau": (n_kept_steps / float(np.nanmax(tau))
                                        if np.isfinite(tau).any() else None),
        },
        "line_flux": {n: percentiles(flux[:, j]) for j, n in enumerate(lm.lines)},
        "sigma_v": percentiles(sigma_v_samples(res)),
        "dz": percentiles(dz),
        "z_lines": percentiles(spec["z"] + dz),
        "seconds": round(res["seconds"], 1),
    }
