"""calib_lines: emission-line fluxes x the bagpipes spectrophotometric calibration.

bagpipes fits model / calib to the uncalibrated MUSE spectrum (markhor/sed/calib.py), so a
line flux measured on that spectrum is calibrated by multiplying it by calib(lambda) at the
line's observed vacuum wavelength, observed_wavelength(line, z, "vacuum").

The line chain and the calibration posterior come from independent fits. They are combined
by Monte Carlo exactly as the pre-markhor calibrate_emission_lines.py did (run_calibration,
l.117-123 and 170-176):
- cfg.calib_lines.n_draws draws from one numpy.random.default_rng(cfg.calib_lines.seed);
- each draw pairs a line-chain sample and a calibration sample, both drawn uniformly with
  replacement, the chain indices first.
The default seed, 42, is the one the legacy script hard-coded. The
calibration-sample index of every draw is stored, so the sfr stage can take other bagpipes
quantities (A_V, M*) from the same posterior sample. Unlike the legacy script, calib is
evaluated at the systemic z rather than at z + dz of each chain sample (a < 1e-4 change).

Stellar Balmer absorption (cfg.calib_lines.balmer_absorption): ``sed`` adds to every Balmer
line, per draw, the flux linefit misses under the stellar continuum of the bagpipes posterior
sample the draw's calibration came from (sed_products/stellar_absorption.npz, row
calib_index; markhor.sed.absorption). Both are on the calibrated flux scale. ``none`` leaves
the lines as fitted. Without a fitted spectrum there is no such product and nothing is added.

line_posteriors.npz holds the products.md keys ``lines``, ``flux`` (n, n_line) calibrated
erg/s/cm2 (absorption-corrected) and ``loglum`` (n, n_line) log10 erg/s (nan where the flux
is not positive), plus:
    flux_raw      (n, n_line) the paired chain samples before calibration
    calib         (n, n_line) the calibration factors applied
    flux_uncorrected (n, n_line) flux_raw x calib, before the absorption correction
    flux_absorption  (n, n_line) the stellar absorption added (0 for non-Balmer lines)
    balmer_absorption  str, the method used (sed | none)
    chain_index   (n,) row of linefit/chain.npz samples used by each draw
    calib_index   (n,) row of sed_products/calib_samples.npz coefs used by each draw
    n_chain, n_calib, seed
    tied_to       (n_line,) the line each line is tied to by a fixed ratio ('' if free)
    wave_obs_vac  (n_line,) where calib was evaluated (vacuum Angstrom)
    domain        (2,) calib domain (vacuum Angstrom)
    cosmology     str
"""

import json

import numpy as np

from markhor.cosmo import flux_to_luminosity
from markhor.lines import observed_wavelength
from markhor.sed.calib import calib_factor, domain_vac, load_calib
from markhor.sfr import pct, snr

N_DRAWS = 10000   # calibrate_emission_lines.py:371, the --n-draws default (cfg.calib_lines.n_draws)


def draw_pairs(n_chain, n_calib, n_draws, seed):
    """(chain indices, calib indices), drawn as run_calibration did (l.117-123)."""
    rng = np.random.default_rng(seed)
    idx_chain = rng.integers(0, n_chain, size=n_draws)
    idx_calib = rng.integers(0, n_calib, size=n_draws)
    return idx_chain, idx_calib


def calibrate(line_flux, coefs, domain, wave_vac, n_draws=N_DRAWS, seed=42, frame=None):
    """Calibrated line-flux draws (``frame``: load_calib's, for the domain's frame).

    Returns a dict with ``flux`` (n_draws, n_line) = raw x calib, ``flux_raw``, ``calib``,
    ``chain_index`` and ``calib_index``.
    """
    line_flux = np.atleast_2d(np.asarray(line_flux, dtype=float))
    coefs = np.atleast_2d(np.asarray(coefs, dtype=float))
    idx_chain, idx_calib = draw_pairs(line_flux.shape[0], coefs.shape[0], n_draws, seed)
    calib = calib_factor(coefs[idx_calib], domain, wave_vac, **(frame or {}))
    flux_raw = line_flux[idx_chain]
    return {"flux": flux_raw * calib, "flux_raw": flux_raw, "calib": calib,
            "chain_index": idx_chain, "calib_index": idx_calib}


def log_luminosity(lum):
    """log10 of a luminosity array, nan where it is not positive."""
    lum = np.asarray(lum, dtype=float)
    return np.where(lum > 0, np.log10(np.where(lum > 0, lum, 1.0)), np.nan)


def _pct(values):
    return pct(values) or {"p16": np.nan, "p50": np.nan, "p84": np.nan}


def _log_pct(values):
    """log10 of the percentiles (as calibrate_emission_lines.py summarise did), nan if <= 0."""
    return {k: (float(np.log10(v)) if v > 0 else np.nan) for k, v in _pct(values).items()}


def stellar_absorption(path, lines, calib_index, n_calib):
    """(n_draws, n_line) flux to add per draw: the Balmer lines' rows of
    stellar_absorption.npz at each draw's calibration sample, 0 for the other lines; and
    the per-line rest-frame EW percentiles {line: (p16, p50, p84)} for the record."""
    with np.load(str(path), allow_pickle=False) as d:
        ab = {k: d[k] for k in d.files}
    missed = np.asarray(ab["flux_missed"], dtype=float)
    if missed.shape[0] != n_calib:
        raise ValueError("stellar_absorption.npz has {} samples, calib_samples.npz {}: rerun "
                         "sed_products".format(missed.shape[0], n_calib))
    names = [str(x) for x in ab["lines"]]
    balmer = dict(zip(names, np.asarray(ab["balmer"], dtype=bool)))
    z = float(ab["z"])
    add = np.zeros((len(calib_index), len(lines)))
    ew = {}
    for j, name in enumerate(lines):
        if name in names and balmer[name]:
            k = names.index(name)
            add[:, j] = missed[np.asarray(calib_index), k]
            ew[name] = tuple(float(v) for v in np.nanpercentile(np.asarray(ab["ew_obs"])[:, k] / (1.0 + z),
                                                                 [16, 50, 84]))
    return add, ew


def summary_table(lines, draws, lum, wave_obs, wave_vac, tied_to, extrapolated=(), ew_abs=None):
    """Rows of line_fluxes.csv; ``lum`` is the (n, n_line) luminosity of ``draws["flux"]``."""
    import pandas as pd

    ew_abs = ew_abs or {}
    absorption = draws.get("flux_absorption")
    rows = []
    for j, name in enumerate(lines):
        f = draws["flux"][:, j]
        fp, rp, cp = _pct(f), _pct(draws["flux_raw"][:, j]), _pct(draws["calib"][:, j])
        lp = _log_pct(lum[:, j])
        ap = _pct(absorption[:, j]) if absorption is not None else {"p50": 0.0}
        rows.append({
            "line": name,
            "wave_obs": float(wave_obs[j]),
            "calib_p50": cp["p50"],
            "flux_p16": fp["p16"], "flux_p50": fp["p50"], "flux_p84": fp["p84"],
            "loglum_p16": lp["p16"], "loglum_p50": lp["p50"], "loglum_p84": lp["p84"],
            "snr": snr(f),
            "wave_obs_vac": float(wave_vac[j]),
            "calib_p16": cp["p16"], "calib_p84": cp["p84"],
            "flux_raw_p16": rp["p16"], "flux_raw_p50": rp["p50"], "flux_raw_p84": rp["p84"],
            "tied_to": tied_to[j],
            "calib_extrapolated": name in extrapolated,
            "absorption_p50": ap["p50"],
            "ew_abs_rest_p50": ew_abs[name][1] if name in ew_abs else 0.0,
        })
    return pd.DataFrame(rows)


def _tied_to(chain, lines):
    """The line each line is tied to, from chain.npz tied_json {weak: [strong, ratio]}."""
    raw = str(chain["tied_json"]) if "tied_json" in chain else ""
    tied = json.loads(raw) if raw.strip() else {}
    return [str(tied[name][0]) if name in tied else "" for name in lines]


def run(ctx):
    cfg = ctx.cfg
    z = cfg.z
    with np.load(str(ctx.require("linefit", "chain")), allow_pickle=False) as d:
        chain = {k: d[k] for k in d.files}
    lines = [str(x) for x in chain["lines"]]
    line_flux = np.asarray(chain["line_flux"], dtype=float)
    if line_flux.shape[1] != len(lines):
        raise ValueError("chain.npz line_flux has {} columns for {} lines".format(
            line_flux.shape[1], len(lines)))
    if "z" in chain and abs(float(chain["z"]) - z) > 1e-6:
        ctx.log.warning("chain.npz was fitted at z = %.6f; calibrating at target.z = %.6f",
                        float(chain["z"]), z)
    coefs, domain_fit, frame = load_calib(ctx.require("sed_products", "calib"))
    domain = domain_vac(domain_fit, frame)          # vacuum, for the coverage checks
    seed = int(cfg.calib_lines.seed)
    n_draws = int(cfg.calib_lines.n_draws)

    wave_vac = np.array([observed_wavelength(n, z, "vacuum") for n in lines])
    wave_obs = np.array([observed_wavelength(n, z, cfg.muse.wave_medium) for n in lines])
    # A constant calibration (order 0, e.g. a fit without one) has no meaningful domain.
    outside = [n for n, w in zip(lines, wave_vac)
               if coefs.shape[1] > 1 and not domain[0] <= w <= domain[1]]
    if outside:
        ctx.log.warning("calib is extrapolated outside its domain %.1f-%.1f A for %s",
                        domain[0], domain[1], ", ".join(outside))

    draws = calibrate(line_flux, coefs, domain_fit, wave_vac, n_draws=n_draws, seed=seed, frame=frame)
    draws["flux_uncorrected"] = draws["flux"]
    method = str(cfg.calib_lines.get("balmer_absorption") or "none")
    if method not in ("sed", "none"):
        raise ValueError("calib_lines.balmer_absorption must be sed or none (got {!r})".format(method))
    ew_abs = {}
    if method == "sed":
        path = ctx.optional("sed_products", "absorption")
        if path is None and coefs.shape[1] == 1:
            ctx.log.warning("no fitted spectrum (identity calibration), so no stellar absorption to add")
            method = "none"
        elif path is None:
            ctx.require("sed_products", "absorption")          # raises: rerun sed_products
        else:
            add, ew_abs = stellar_absorption(path, lines, draws["calib_index"], coefs.shape[0])
            draws["flux_absorption"] = add
            draws["flux"] = draws["flux_uncorrected"] + add
            for name, (p16, p50, p84) in ew_abs.items():
                ctx.log.info("%-7s + stellar absorption: EW_rest %.2f (%.2f-%.2f) A", name, p50, p16, p84)
    if "flux_absorption" not in draws:
        draws["flux_absorption"] = np.zeros_like(draws["flux"])
    lum = flux_to_luminosity(ctx.cosmo, z, draws["flux"])
    loglum = log_luminosity(lum)
    tied_to = _tied_to(chain, lines)
    table = summary_table(lines, draws, lum, wave_obs, wave_vac, tied_to, outside, ew_abs)
    table.to_csv(str(ctx.product("table")), index=False)

    np.savez(str(ctx.product("posteriors")),
             lines=np.array(lines), flux=draws["flux"], loglum=loglum,
             flux_raw=draws["flux_raw"], calib=draws["calib"],
             flux_uncorrected=draws["flux_uncorrected"], flux_absorption=draws["flux_absorption"],
             balmer_absorption=np.array(method),
             chain_index=draws["chain_index"], calib_index=draws["calib_index"],
             n_chain=line_flux.shape[0], n_calib=coefs.shape[0], seed=seed,
             tied_to=np.array(tied_to), wave_obs_vac=wave_vac, domain=np.asarray(domain),
             cosmology=np.array(str(cfg.cosmology)))

    for row in table.itertuples():
        ctx.log.info("%-11s calib %.4f  F = %.4e (%.4e-%.4e)  log L = %.3f (%.3f-%.3f)  S/N %.1f",
                     row.line, row.calib_p50, row.flux_p50, row.flux_p16, row.flux_p84,
                     row.loglum_p50, row.loglum_p16, row.loglum_p84, row.snr)
    return {
        "balmer_absorption": method,
        "ew_abs_rest": {k: list(v) for k, v in ew_abs.items()},
        "n_draws": n_draws, "seed": seed,
        "n_chain": int(line_flux.shape[0]), "n_calib": int(coefs.shape[0]),
        "calib_order": int(coefs.shape[1] - 1),
        "domain": [float(domain[0]), float(domain[1])],
        "cosmology": str(cfg.cosmology),
        "extrapolated": outside,
        "lines": {r.line: {"calib_p50": r.calib_p50, "flux_p50": r.flux_p50,
                           "loglum": [r.loglum_p16, r.loglum_p50, r.loglum_p84],
                           "snr": r.snr} for r in table.itertuples()},
    }
