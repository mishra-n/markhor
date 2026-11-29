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

calib_lines.source bagpipes takes the lines fitted inside bagpipes instead
(bagpipes.lines_in_sed, sed_products/sed_lines.npz; ``run_bagpipes``): each draw is one
posterior sample, whose fluxes are calibrated already and were fitted on top of its stellar
continuum, so chain_index == calib_index, flux_raw = flux / calib, and nothing is added
for stellar absorption (balmer_absorption 'joint').

muse_calib.mode fixed (user 2026-11-03; linefit source only) replaces the bagpipes calibration with one
constant factor, muse_calib.fixed, for every line and draw: the line ratios and S/N stay MUSE's own. It is
for a target whose continuum cannot be calibrated, e.g. a quasar subtraction that removed more than the
continuum, which gives bagpipes a negative calib. The factor's uncertainty belongs in sfr.extra_scatter_dex
(drawn per draw it would cap every line's S/N at about 1 / its spread). calib_index is still drawn from the
bagpipes posterior (the sfr stage's A_V and M* pairing, the stellar absorption rows).

line_posteriors.npz holds the products.md keys ``lines``, ``flux`` (n, n_line) calibrated
erg/s/cm2 (absorption-corrected) and ``loglum`` (n, n_line) log10 erg/s (nan where the flux
is not positive), plus:
    flux_raw      (n, n_line) the paired chain samples before calibration
    calib         (n, n_line) the calibration factors applied
    flux_uncorrected (n, n_line) flux_raw x calib, before the absorption correction
    flux_absorption  (n, n_line) the stellar absorption added (0 for non-Balmer lines)
    balmer_absorption  str, the method used (sed | none | joint)
    source        str, calib_lines.source (linefit | bagpipes)
    chain_index   (n,) row of linefit/chain.npz samples used by each draw
    calib_index   (n,) row of sed_products/calib_samples.npz coefs used by each draw
    n_chain, n_calib, seed
    tied_to       (n_line,) the line each line is tied to by a fixed ratio ('' if free)
    wave_obs_vac  (n_line,) where calib was evaluated (vacuum Angstrom)
    domain        (2,) calib domain (vacuum Angstrom)
    cosmology     str
    line_scale, line_scale_mode  (slit spectra only) slit_calib.line_scale as applied, and per line
                  "ew" (EW x the model continuum at the line) or "global" (markhor.sed.slitcal)
    calib_mode, fixed_calib  (muse_calib.mode fixed only) "fixed" and the factor
"""

import json
from collections import OrderedDict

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


def bagpipes_draws(sed_lines, coefs, domain, wave_vac, n_draws, seed, frame=None):
    """Draws from the lines fitted inside bagpipes (sed_lines.npz, calibrated already).

    Each draw takes one posterior sample (uniform, with replacement); its line fluxes and
    its calibration belong together, so chain_index == calib_index. ``flux_raw`` is the
    flux on the uncalibrated spectrum's scale (flux / calib).
    """
    flux = np.asarray(sed_lines["flux"], dtype=float)
    if flux.shape[0] != coefs.shape[0]:
        raise ValueError("sed_lines.npz has {} samples, calib_samples.npz {}: rerun "
                         "sed_products".format(flux.shape[0], coefs.shape[0]))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, flux.shape[0], size=n_draws)
    calib = calib_factor(coefs[idx], domain, wave_vac, **(frame or {}))
    f = flux[idx]
    return {"flux": f, "flux_raw": f / calib, "calib": calib, "chain_index": idx, "calib_index": idx}


def run(ctx):
    source = str(ctx.cfg.calib_lines.get("source") or "linefit")
    if source == "bagpipes":
        return run_bagpipes(ctx)
    if source != "linefit":
        raise ValueError("calib_lines.source must be linefit or bagpipes (got {!r})".format(source))
    return run_linefit(ctx)


def _write(ctx, lines, draws, wave_obs, wave_vac, tied_to, outside, ew_abs, method, n_chain,
           n_calib, seed, domain, extra=None):
    """line_fluxes.csv and line_posteriors.npz; returns the summary table."""
    cfg = ctx.cfg
    lum = flux_to_luminosity(ctx.cosmo, cfg.z, draws["flux"])
    loglum = log_luminosity(lum)
    table = summary_table(lines, draws, lum, wave_obs, wave_vac, tied_to, outside, ew_abs)
    table.to_csv(str(ctx.product("table")), index=False)
    np.savez(str(ctx.product("posteriors")),
             lines=np.array(lines), flux=draws["flux"], loglum=loglum,
             flux_raw=draws["flux_raw"], calib=draws["calib"],
             flux_uncorrected=draws["flux_uncorrected"], flux_absorption=draws["flux_absorption"],
             balmer_absorption=np.array(method),
             chain_index=draws["chain_index"], calib_index=draws["calib_index"],
             n_chain=n_chain, n_calib=n_calib, seed=seed,
             tied_to=np.array(tied_to), wave_obs_vac=wave_vac, domain=np.asarray(domain),
             cosmology=np.array(str(cfg.cosmology)), **dict(_source(cfg, np.array), **(extra or {})))
    for row in table.itertuples():
        ctx.log.info("%-11s calib %.4g  F = %.4e (%.4e-%.4e)  log L = %.3f (%.3f-%.3f)  S/N %.1f",
                     row.line, row.calib_p50, row.flux_p50, row.flux_p16, row.flux_p84,
                     row.loglum_p50, row.loglum_p16, row.loglum_p84, row.snr)
    return table


def _record(ctx, table, method, ew_abs, n_draws, seed, n_chain, coefs, domain, outside):
    cfg = ctx.cfg
    return dict(_source(cfg, str), **{
        "balmer_absorption": method,
        "ew_abs_rest": {k: list(v) for k, v in ew_abs.items()},
        "n_draws": n_draws, "seed": seed,
        "n_chain": int(n_chain), "n_calib": int(coefs.shape[0]),
        "calib_order": int(coefs.shape[1] - 1),
        "domain": [float(domain[0]), float(domain[1])],
        "cosmology": str(cfg.cosmology),
        "extrapolated": outside,
        "lines": {r.line: {"calib_p50": r.calib_p50, "flux_p50": r.flux_p50,
                           "loglum": [r.loglum_p16, r.loglum_p50, r.loglum_p84],
                           "snr": r.snr} for r in table.itertuples()},
    })


def _source(cfg, wrap):
    """{"source": ...} for calib_lines.source bagpipes; nothing for linefit (the products
    stay as they were before the option existed)."""
    source = str(cfg.calib_lines.get("source") or "linefit")
    return {"source": wrap(source)} if source != "linefit" else {}


def run_bagpipes(ctx):
    """calib_lines.source bagpipes: the lines fitted inside bagpipes (bagpipes.lines_in_sed).

    Only the lines on the fitted spectrum are kept (a photometry-only line is its linefit
    prior). They are calibrated and fitted on the stellar continuum already, so no stellar
    absorption is added (balmer_absorption 'joint').
    """
    cfg = ctx.cfg
    z = cfg.z
    path = ctx.optional("sed_products", "lines")
    if path is None:
        raise RuntimeError("calib_lines.source bagpipes needs sed_products/sed_lines.npz: enable "
                           "bagpipes.lines_in_sed and rerun sed_fit and sed_products")
    with np.load(str(path), allow_pickle=False) as d:
        sl = {k: d[k] for k in d.files}
    keep = np.asarray(sl["spec"], dtype=bool)
    lines = [str(x) for x in np.asarray(sl["lines"])[keep]]
    sl["flux"] = np.asarray(sl["flux"], dtype=float)[:, keep]
    dropped = [str(x) for x in np.asarray(sl["lines"])[~keep]]
    if dropped:
        ctx.log.info("photometry-only lines left out (no fitted pixel constrains them): %s",
                     ", ".join(dropped))
    coefs, domain_fit, frame = load_calib(ctx.require("sed_products", "calib"))
    domain = domain_vac(domain_fit, frame)
    seed = int(cfg.calib_lines.seed)
    n_draws = int(cfg.calib_lines.n_draws)
    wave_vac = np.array([observed_wavelength(n, z, "vacuum") for n in lines])
    wave_obs = np.array([observed_wavelength(n, z, cfg.muse.wave_medium) for n in lines])
    outside = [n for n, w in zip(lines, wave_vac)
               if coefs.shape[1] > 1 and not domain[0] <= w <= domain[1]]
    draws = bagpipes_draws(sl, coefs, domain_fit, wave_vac, n_draws, seed, frame=frame)
    draws["flux_uncorrected"] = draws["flux"]
    draws["flux_absorption"] = np.zeros_like(draws["flux"])
    tied_to = [str(x) for x in np.asarray(sl["tied_to"])[keep]]
    method = "joint"
    table = _write(ctx, lines, draws, wave_obs, wave_vac, tied_to, outside, {}, method,
                   sl["flux"].shape[0], coefs.shape[0], seed, domain)
    return _record(ctx, table, method, {}, n_draws, seed, sl["flux"].shape[0], coefs, domain, outside)


def run_linefit(ctx):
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
    # wave_obs in the fitted spectrum's medium: the chain's (a slit spectrum is vacuum), else the cube's
    medium = str(chain["medium"]) if "medium" in chain else cfg.muse.wave_medium
    wave_obs = np.array([observed_wavelength(n, z, medium) for n in lines])
    mc = cfg.get("muse_calib") or {}
    fixed = str(mc.get("mode") or "bagpipes") == "fixed"
    # A constant calibration (order 0, e.g. a fit without one) has no meaningful domain; nor has a fixed one.
    outside = [n for n, w in zip(lines, wave_vac)
               if coefs.shape[1] > 1 and not fixed and not domain[0] <= w <= domain[1]]
    if outside:
        ctx.log.warning("calib is extrapolated outside its domain %.1f-%.1f A for %s",
                        domain[0], domain[1], ", ".join(outside))

    draws = calibrate(line_flux, coefs, domain_fit, wave_vac, n_draws=n_draws, seed=seed, frame=frame)
    if fixed:                       # calib_index stays the bagpipes draw: only the factor is replaced
        factor = float(mc["fixed"])
        ctx.log.warning("muse_calib.mode fixed: bagpipes calib (median %s) replaced by %.3f for every line",
                        ", ".join("{} {:.3g}".format(n, c) for n, c in
                                  zip(lines, np.median(draws["calib"], axis=0))), factor)
        draws["calib"] = np.full_like(draws["calib"], factor)
        draws["flux"] = draws["flux_raw"] * draws["calib"]
    slit_scale = slit_line_scale(ctx, chain, lines, draws)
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
    tied_to = _tied_to(chain, lines)
    extra = {}
    if slit_scale is not None:
        extra = {"line_scale": np.array(slit_scale["line_scale"]),
                 "line_scale_mode": np.array([slit_scale["lines"][n]["scale"] for n in lines])}
    if fixed:
        extra.update(calib_mode=np.array("fixed"), fixed_calib=np.array(factor))
    table = _write(ctx, lines, draws, wave_obs, wave_vac, tied_to, outside, ew_abs, method,
                   line_flux.shape[0], coefs.shape[0], seed, domain, extra=extra)
    rec = _record(ctx, table, method, ew_abs, n_draws, seed, line_flux.shape[0], coefs, domain,
                  outside)
    if slit_scale is not None:
        rec["slit_line_scale"] = slit_scale
    if fixed:
        rec.update(calib_mode="fixed", fixed_calib=factor)
    return rec


def slit_line_scale(ctx, chain, lines, draws):
    """A slit spectrum's per-line flux scale (slit_calib.line_scale per_line; markhor.sed.slitcal):
    each line on a detected window baseline gets EW x the photometric model's continuum at the
    line, replacing the global scale in ``draws`` (calib and flux) in place. None for a MUSE
    spectrum; the mode alone where the global scale is kept (line_scale global, or no measured
    scale: the lines stay relative)."""
    path = ctx.require("sed_products", "calib")
    with np.load(str(path), allow_pickle=False) as d:
        source = str(d["source"]) if "source" in d.files else ""
        measured = bool(d["scale_measured"]) if "scale_measured" in d.files else False
    if source != "slit":
        return None
    sc = ctx.cfg.get("slit_calib") or {}
    mode = str(sc.get("line_scale") or "per_line")
    if mode not in ("per_line", "global"):
        raise ValueError("slit_calib.line_scale must be per_line or global (got {!r})".format(mode))
    if not measured or mode == "global":
        why = "global" if measured else "relative"
        return {"line_scale": why, "lines": {n: {"scale": why} for n in lines}}
    from markhor.linefit.model import model_from_chain
    from markhor.sed import slitcal
    lm = model_from_chain(chain)
    samples = np.asarray(chain["samples"], dtype=float)
    cont = lm.continuum_at(samples, lm.line_centres(samples))
    cont_slit = cont[:, [list(lm.lines).index(n) for n in lines]]
    with np.load(str(ctx.require("sed_products", "absorption")), allow_pickle=False) as d:
        names = [str(x) for x in d["lines"]]
        cont_model = np.asarray(d["continuum"], dtype=float)[:, [names.index(n) for n in lines]]
    min_snr = float(sc.get("min_baseline_snr", 5.0))
    # one factor per line window, at its strongest line (the window keeps the spectrum's ratios)
    raw = np.median(draws["flux_raw"], axis=0)
    by_window = OrderedDict()
    for j, n in enumerate(lines):
        by_window.setdefault(lm.window_of.get(n), []).append(j)
    groups = [(max(js, key=lambda j: raw[j]), js) for js in by_window.values()]
    calib, modes, snrs, fallback = slitcal.line_scale(draws["calib"], draws["chain_index"],
                                                      draws["calib_index"], cont_slit, cont_model, min_snr,
                                                      groups=groups)
    ref_of = {j: lines[r] for r, js in groups for j in js}
    glob = np.median(draws["calib"], axis=0)
    draws["calib"] = calib
    draws["flux"] = draws["flux_raw"] * calib
    out = {}
    for j, n in enumerate(lines):
        rel = float(np.median(calib[:, j]) / glob[j]) if glob[j] > 0 else float("nan")
        out[n] = {"scale": modes[j], "reference": ref_of[j], "baseline_snr": float(snrs[j]),
                  "global_frac": float(fallback[j]), "scale_over_global": rel}
        ctx.log.info("%-11s window reference %-11s baseline S/N %6.1f  %s scale%s", n, ref_of[j], snrs[j],
                     "EW x model continuum," if modes[j] == "ew" else "global",
                     " %.3f x the global" % rel if modes[j] == "ew" else "")
    return {"line_scale": "per_line", "min_baseline_snr": min_snr, "lines": out}
