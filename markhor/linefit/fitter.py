"""Emission-line fit: line selection, pixel mask, maximum likelihood, then emcee.

Port of the pre-markhor spectrometry/fitting.py EmissionLineFitter and
fit_emission_lines.py run_emission_line_fit, with the changes of the markhor plan:

* lines come from markhor.lines.selection_from_config and are placed with vacuum rest
  wavelengths converted to the spectrum's medium (markhor.linefit.model);
* the pixel mask is lines.valid_pixels, minus the AO notch and the sky lines;
* the likelihood uses only pixels inside the continuum windows (legacy summed chi^2 over
  the whole spectrum with the model set to 0 outside them);
* doublets are tied through lines.FIXED_DOUBLETS / FREE_DOUBLETS, widths through
  lines.tie_widths, and bounds come from the config;
* emcee (initial ball and sampler) is seeded from lines.mcmc.seed.

The maximum-likelihood step is kept, but made effective: legacy ran L-BFGS-B on raw cgs
parameters (~1e-17), where its finite-difference steps are useless and it returned its
starting guess. Here L-BFGS-B runs on parameters scaled to order unity, starting from a
dz grid scan in which the continuum and fluxes are solved linearly.
"""

import logging
import time
import warnings

import emcee
import numpy as np
from scipy.optimize import lsq_linear, minimize

from markhor import lines as L
from markhor.linefit.model import LineModel, build_spec


class LineFitter(object):
    """Flat priors inside the bounds and a Gaussian likelihood on the fit pixels."""

    def __init__(self, spec, wave, flux, err, fit_mask):
        self.spec = spec
        self.model = LineModel(spec)
        self.lo, self.hi = self.model.bounds[:, 0], self.model.bounds[:, 1]
        wave = np.asarray(wave, dtype=float)
        # Evaluate on the windows padded by the reach of the LSF windows at the largest dz,
        # which gives the same model there as the full grid.
        z, dzb = spec["z"], self.hi[self.model.index["dz"]]
        shift = max(abs(float(L.observed_wavelength(n, z + dzb, spec["medium"]))
                        - float(L.observed_wavelength(n, z, spec["medium"]))) for n in spec["lines"])
        pad = spec["lsf_half_width"] + spec["lsf_padding"] + shift + 5.0
        grid = np.zeros(wave.shape, dtype=bool)
        for w in spec["windows"]:
            grid |= (wave >= w["lo"] - pad) & (wave <= w["hi"] + pad)
        self.grid = np.where(grid)[0]
        self.wave_g = wave[self.grid]
        self.fit_pix = np.where(fit_mask)[0]
        self.pos = np.searchsorted(self.grid, self.fit_pix)
        self.data = np.asarray(flux, dtype=float)[self.fit_pix]
        self.err = np.asarray(err, dtype=float)[self.fit_pix]
        self.ivar = 1.0 / self.err ** 2
        self.n_pix = len(self.fit_pix)
        # continuum at the fit pixels: level[win] + slope[win] * (wave - ref[win])
        wf = wave[self.fit_pix]
        win = np.full(self.n_pix, -1)
        for k, w in enumerate(spec["windows"]):
            win[(wf >= w["lo"]) & (wf <= w["hi"])] = k
        idx = self.model.index
        self._il = np.array([idx[w["level"]] for w in spec["windows"]])[win]
        self._is = np.array([idx[w["slope"]] for w in spec["windows"]])[win]
        self._dx = wf - np.array([w["ref"] for w in spec["windows"]])[win]

    @property
    def ndim(self):
        return self.model.ndim

    def model_at_fit_pixels(self, theta):
        cont = theta[self._il] + theta[self._is] * self._dx
        return cont + self.model.lines_only(theta, self.wave_g)[self.pos]

    def chi2(self, theta):
        r = self.data - self.model_at_fit_pixels(theta)
        return float(np.dot(r * r, self.ivar))

    def log_prob(self, theta):
        if not np.all((theta > self.lo) & (theta < self.hi)):     # fitting.py:387-390
            return -np.inf
        c = self.chi2(theta)
        return -0.5 * c if np.isfinite(c) else -np.inf

    # ---- maximum likelihood ------------------------------------------------
    def param_scale(self, flux_scale):
        """Typical magnitude of each parameter, for a well-conditioned optimisation."""
        out = []
        for lab in self.model.labels:
            if lab.endswith("_slope"):
                out.append(flux_scale / 100.0)
            elif lab.startswith(("cont_", "flux_")):
                out.append(flux_scale)
            elif lab.startswith("sigma_v"):
                out.append(100.0)
            elif lab == "dz":
                out.append(1e-3)
            else:
                out.append(1.0)
        return np.array(out)

    def start(self, flux_scale):
        """Initial guess as fit_emission_lines.py:417-429 (fluxes = max flux, sigma 50 km/s,
        continuum level = mean flux, everything else mid-bounds), with the window mean."""
        theta = 0.5 * (self.lo + self.hi)
        for i, lab in enumerate(self.model.labels):
            if lab.startswith("flux_"):
                theta[i] = flux_scale
            elif lab.startswith("sigma_v"):
                theta[i] = np.clip(50.0, self.lo[i], self.hi[i])
            elif lab.endswith("_level"):
                w = next(w for w in self.spec["windows"] if w["level"] == lab)
                inw = (self.wave_g[self.pos] >= w["lo"]) & (self.wave_g[self.pos] <= w["hi"])
                theta[i] = np.mean(self.data[inw]) if inw.any() else 0.0
        return theta

    def scan_dz(self, theta, n_grid=81):
        """Grid over dz; at each step the continuum and fluxes (>= 0) enter linearly and are
        solved by least squares. Returns theta at the best dz (a robust ML starting point)."""
        idx = self.model.index
        flux_labels = [k for k in self.model.labels if k.startswith("flux_")]
        cont_labels = [k for k in self.model.labels if k.startswith("cont_")]
        cont_cols = []
        for k in cont_labels:
            tk = np.zeros_like(theta)
            tk[idx[k]] = 1.0
            cont_cols.append(self.model.continuum(tk, self.wave_g)[self.pos])
        best = None
        for dz in np.linspace(self.lo[idx["dz"]], self.hi[idx["dz"]], n_grid)[1:-1]:
            t = theta.copy()
            t[idx["dz"]] = dz
            cols = list(cont_cols)
            for k in flux_labels:
                tk = t.copy()
                for f in flux_labels:
                    tk[idx[f]] = 0.0
                tk[idx[k]] = 1.0
                cols.append(self.model.lines_only(tk, self.wave_g)[self.pos])
            a = np.array(cols).T / self.err[:, None]
            colscale = np.abs(a).max(axis=0)
            colscale[colscale == 0] = 1.0
            lb = [-np.inf] * len(cont_labels) + [0.0] * len(flux_labels)
            sol = lsq_linear(a / colscale, self.data / self.err,
                             bounds=(lb, [np.inf] * a.shape[1]))
            c2 = float(np.sum((a.dot(sol.x / colscale) - self.data / self.err) ** 2))
            if best is None or c2 < best[0]:
                x = sol.x / colscale
                for j, k in enumerate(cont_labels + flux_labels):
                    t[idx[k]] = x[j]
                best = (c2, t)
        return best[1]

    def maximize(self, theta0, flux_scale):
        """L-BFGS-B on -log L inside the bounds (fitting.py:538-575), in scaled units."""
        s = self.param_scale(flux_scale)
        theta0 = np.clip(theta0, self.lo, self.hi)

        def nll(x):
            c = self.chi2(x * s)
            return 0.5 * c if np.isfinite(c) else 1e300

        res = minimize(nll, theta0 / s, method="L-BFGS-B",
                       bounds=list(zip(self.lo / s, self.hi / s)),
                       options={"maxiter": 20000, "maxfun": 200000})
        return res.x * s, res

    # ---- MCMC --------------------------------------------------------------
    def initial_ball(self, centre, nwalkers, flux_scale, rng):
        """Walkers around ``centre`` with the jitter of fitting.py:648-671."""
        span = self.hi - self.lo
        centre = np.clip(centre, self.lo + 1e-6 * span, self.hi - 1e-6 * span)
        p0 = np.empty((nwalkers, self.ndim))
        for i, lab in enumerate(self.model.labels):
            c = centre[i]
            if lab.startswith("flux_") or lab.startswith("sigma_v"):
                p0[:, i] = c * rng.uniform(0.9, 1.1, nwalkers)
            elif lab.endswith("_level"):
                p0[:, i] = c + rng.normal(0.0, flux_scale * 0.05, nwalkers)
            elif lab.endswith("_slope"):
                p0[:, i] = rng.normal(c, flux_scale * 1e-7, nwalkers)
            elif lab == "dz":
                p0[:, i] = rng.normal(c, 1e-4, nwalkers)
            else:
                p0[:, i] = c + rng.uniform(-0.01, 0.01, nwalkers) * span[i]
        # reflect walkers that left the prior back inside it
        p0 = np.where(p0 <= self.lo, 2 * self.lo - p0, p0)
        p0 = np.where(p0 >= self.hi, 2 * self.hi - p0, p0)
        return np.clip(p0, self.lo + 1e-9 * span, self.hi - 1e-9 * span)

    def sample(self, centre, nwalkers, nsteps, burnin, thin, seed, flux_scale):
        rng = np.random.RandomState(seed)
        p0 = self.initial_ball(centre, nwalkers, flux_scale, rng)
        sampler = emcee.EnsembleSampler(nwalkers, self.ndim, self.log_prob)
        sampler.run_mcmc(emcee.State(p0, random_state=rng.get_state()), nsteps, progress=False)
        return sampler


def fit_mask(cfg, wave, flux, err, model, props=None):
    """Pixels used by the likelihood, plus the individual masks for reporting/plots."""
    lc = cfg.lines
    props = props or L.spectrum_props(cfg)
    valid = L.valid_pixels(flux, err)
    notch = L.notch_mask(wave, props.notch)
    sky = L.sky_mask(wave, L.sky_in_medium(lc.sky_lines, props.medium), lc.sky_half_width)
    inwin = model.in_windows(wave)
    return valid & ~notch & ~sky & inwin, {"valid": valid, "notch": notch, "sky": sky,
                                           "window": inwin}


def fit_spectrum(cfg, wave, flux, err, log=None, props=None):
    """Select lines, build the model, maximise the likelihood and run emcee.

    ``props`` (lines.spectrum_props): the spectrum's medium, LSF and notch; default cfg.muse's.
    Returns a dict with the spec, the selection, masks, the ML solution and the
    post-burn-in, thinned samples (see markhor.linefit.outputs for the products).
    """
    t0 = time.time()
    lc = cfg.lines
    mc = lc.mcmc
    wave = np.asarray(wave, dtype=float)
    flux = np.asarray(flux, dtype=float)
    err = np.asarray(err, dtype=float)
    props = props or L.spectrum_props(cfg)
    z, medium = cfg.z, props.medium

    selected, dropped = L.selection_from_config(cfg, wave, flux, err, props)
    # with an explicit lines.fit list, "dropped" holds warnings about lines that are kept
    notes = {k: v for k, v in dropped.items() if k in selected}
    dropped = dict((k, v) for k, v in dropped.items() if k not in selected)
    valid = L.valid_pixels(flux, err)
    flux_scale = float(np.max(np.abs(flux[valid])))
    kw = dict(z=z, medium=medium, lsf=props.lsf,
              continuum_half_width=float(lc.continuum_half_width),
              tie_widths=bool(lc.tie_widths), sigma_v_bounds=[float(b) for b in lc.sigma_v_bounds],
              dz_bound=float(lc.dz_bound), flux_scale=flux_scale)
    while True:
        if not selected:
            raise RuntimeError("no emission line can be fitted (dropped: {})".format(dict(dropped)))
        spec = build_spec(selected, **kw)
        mask, masks = fit_mask(cfg, wave, flux, err, LineModel(spec), props)
        empty = [n for n in selected
                 if not (mask & (np.abs(wave - L.observed_wavelength(n, z, medium)) <= 5.0)).any()]
        if not empty:
            break
        for n in empty:
            dropped[n] = "no usable pixels within 5 A of the line after masking"
            selected = [s for s in selected if s != n]
    _info(log, "fitting %s (dropped: %s)", ", ".join(selected),
          "; ".join("{}: {}".format(k, v) for k, v in dropped.items()) or "none")

    fitter = LineFitter(spec, wave, flux, err, mask)
    _info(log, "%d parameters, %d pixels in %d windows", fitter.ndim, fitter.n_pix,
          len(spec["windows"]))

    theta_start = fitter.scan_dz(fitter.start(flux_scale))
    theta_ml, res = fitter.maximize(theta_start, flux_scale)
    chi2_ml = fitter.chi2(theta_ml)
    _info(log, "maximum likelihood: chi2 = %.1f for %d dof (%s)", chi2_ml,
          fitter.n_pix - fitter.ndim, res.message)

    nwalkers = int(mc.nwalkers)
    if nwalkers < 2 * fitter.ndim + 2:
        nwalkers = 2 * fitter.ndim + 2
        _info(log, "raising nwalkers from %d to %d (emcee needs > 2 x %d parameters)",
              int(mc.nwalkers), nwalkers, fitter.ndim)
    t1 = time.time()
    sampler = fitter.sample(theta_ml, nwalkers, int(mc.nsteps), int(mc.burnin), int(mc.thin),
                            int(mc.seed), flux_scale)
    samples = sampler.get_chain(discard=int(mc.burnin), thin=int(mc.thin), flat=True)
    log_prob = sampler.get_log_prob(discard=int(mc.burnin), thin=int(mc.thin), flat=True)
    acc = sampler.acceptance_fraction
    emcee_log = logging.getLogger("emcee")
    level = emcee_log.level
    emcee_log.setLevel(logging.ERROR)     # the "chain is shorter than 50 tau" note; see summary
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tau = sampler.get_autocorr_time(discard=int(mc.burnin), quiet=True)
    except Exception:  # pragma: no cover - emcee raises on pathological chains
        tau = np.full(fitter.ndim, np.nan)
    finally:
        emcee_log.setLevel(level)
    _info(log, "emcee: %d walkers x %d steps in %.0f s, acceptance %.2f, max tau %.0f steps",
          nwalkers, int(mc.nsteps), time.time() - t1, float(np.mean(acc)), float(np.nanmax(tau)))

    theta_med = np.median(samples, axis=0)
    return {
        "spec": spec,
        "model": fitter.model,
        "selected": list(selected),
        "dropped": dict(dropped),
        "notes": notes,
        "wave": wave, "flux": flux, "err": err,
        "fit_mask": mask, "masks": masks,
        "flux_scale": flux_scale,
        "n_pix": fitter.n_pix,
        "theta_start": theta_start,
        "theta_ml": theta_ml,
        "chi2_ml": chi2_ml,
        "ml_success": bool(res.success),
        "ml_message": str(res.message),
        "theta_median": theta_med,
        "chi2_median": fitter.chi2(theta_med),
        "samples": samples,
        "log_prob": log_prob,
        "nwalkers": nwalkers,
        "acceptance": acc,
        "tau": np.asarray(tau, dtype=float),
        "seconds": time.time() - t0,
    }


def _info(log, msg, *args):
    if log is not None:
        log.info(msg, *args)
