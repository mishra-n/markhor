"""Reductions of the stored bagpipes posterior (the sed_products stage).

``reattach`` rebuilds the fitted galaxy from fit_settings.json (markhor.sed.fit) and loads
the chain from the sed_fit .h5; bagpipes then evaluates every kept sample. With
n_posterior >= the chain length, posterior.__init__'s unseeded np.random.choice is a
permutation, so every sample is used; all per-sample arrays below are put back in chain
order (``chain_index``), which makes the products deterministic.

sed_posteriors.npz, one row per sample (``posterior_arrays``):
  chain_index  row of the .h5 samples2d; lnlike, chisq_phot
  logmstar     bagpipes stellar_mass, log10 M*/Msun; log_formed_mass, mass_weighted_age_gyr
  sfr, logsfr  SFH averaged over the last ``sfr_timescale_myr`` (bagpipes' definition,
               star_formation_history._calculate_derived_quantities; bagpipes' own `sfr`
               uses config.sfr_timescale = 100 Myr, i.e. the age bins below 1e8 yr)
  ssfr         log10(sfr / M*) [1/yr]
  av, age_gyr, tau_gyr, metallicity
               dust:Av and the SFH component's age, tau, metallicity (Z/Zsun) when present
  l_bol        erg/s: spectrum_full x 4 pi d_L^2 (1 + z) integrated over bagpipes' rest-frame
               grid. Dust re-emission is included (energy balance), so this is bolometric.
  model_photometry (n, n_band) bagpipes' model fluxes; params (n, n_par), param_names
  scalars: z, lum_flux (4 pi d_L^2, cm2), sfr_timescale_myr, chain_length, sfh_component
The best-fit sample is min chisq_phot: this bagpipes records no ln_posterior.

calib_samples.npz: coefs (n, order + 1) from calib:0, calib:1, ...; domain = fit_settings
spec_domain (bagpipes' frame); medium "vacuum"; frame and z (fits with model_frame);
chain_index (see markhor.sed.calib).

sed_panel.npz: the port of bagpipes_plot_helpers.compute_sed_panel_data. Every array is
in calibrated space (photometry as the anchor), f_lambda in erg/s/cm2/A, observed frame,
vacuum Angstrom: wavelengths bagpipes returns (its spectrum, its redshifted model grid) are
moved back from its air frame with markhor.sed.fit.from_model. Same keys as the pre-markhor derived/sed_panel_data.npz:
  model_wave, model_flux     best-fit model on a fixed grid (3800-25000 A, 30000 points,
                             widened to cover every filter)
  band_wave, band_p16, band_p84
                             16th/84th percentiles of the posterior spectrum_full
  bw, bf, be                 fitted MUSE spectrum x best-fit calib, inverse-variance binned
                             in bin_width bins at nominal bin centres
  model_at_bw                model_flux binned like the data: the inverse-variance mean over
                             each bin's fitted pixels (bin_weights; in older products the model
                             at the bin centre, which drops into absorption lines)
  model_bw_err_lo/_hi        model_at_bw minus p16 / p84 minus model_at_bw of the posterior
                             spectra, binned the same way
  phot_x, phot_y, phot_err   bagpipes' filter wavelengths and the fitted photometry
  phot_idx                   band index (the colour-cycle index)
  model_at_phot              best-fit model averaged through each filter (photon weighted)
  model_phot_err_lo/_hi      the same 16-84 offsets through each filter
  bin_width, redshift, wave_range, run_dir
Added by markhor: phot_bands, phot_labels, phot_pivot (markhor pivot, A), filter_curves,
best_index (into sed_posteriors.npz).

stellar_absorption.npz (written by the stage through markhor.sed.absorption): per sample, in
chain order, the emission-line flux linefit misses under the stellar continuum.

Kept importable under Python 3.7 (the bagpipes environment).
"""

import copy
from collections import OrderedDict

import numpy as np

from markhor import filters
from markhor.sed import fit as sedfit
from markhor.sed.calib import calib_factor

try:  # numpy >= 2 renamed trapz
    _trapz = np.trapezoid
except AttributeError:  # pragma: no cover
    _trapz = np.trapz

# Observed-frame grid of the best-fit model (bagpipes_plot_helpers.py:277).
MODEL_GRID = (3800.0, 25000.0, 30000)


# ---------------------------------------------------------------------------
# reattaching the posterior
# ---------------------------------------------------------------------------

def reattach(settings, fit_dir, n_posterior):
    """The bagpipes fit for the stored posterior, with advanced quantities evaluated."""
    import bagpipes
    spectrum, photometry, _ = sedfit.load_fit_data(settings)
    sedfit.check_data(settings, spectrum, photometry)
    with sedfit.bagpipes_workdir(fit_dir, create=False):
        galaxy = sedfit.make_galaxy(settings, spectrum, photometry)
        # posterior.__init__ picks its samples with np.random.choice.
        np.random.seed(int(settings["seed"]))
        fit = bagpipes.fit(galaxy, settings["fit_instructions"], n_posterior=int(n_posterior))
        if not hasattr(fit, "posterior"):
            raise IOError("no posterior for {} under {}/pipes/posterior".format(galaxy.ID, fit_dir))
        if not sedfit.same_instructions(fit.fit_instructions, settings["fit_instructions"]):
            raise RuntimeError("the .h5 fit_instructions differ from fit_settings.json:\n  {}\n  {}".format(
                fit.fit_instructions, dict(settings["fit_instructions"])))
        fit.posterior.get_advanced_quantities()
    return fit


def sample_order(fit):
    """Positions that put bagpipes' posterior samples in chain order."""
    return np.argsort(np.asarray(fit.posterior.indices), kind="mergesort")


# ---------------------------------------------------------------------------
# per-sample quantities
# ---------------------------------------------------------------------------

def mean_sfr(sfh, ages, age_widths, timescale_yr):
    """SFR [Msun/yr] averaged over the age bins younger than ``timescale_yr`` (per sample)."""
    ages = np.asarray(ages, dtype=float)
    widths = np.asarray(age_widths, dtype=float)
    m = ages < timescale_yr
    if not m.any():
        raise ValueError("SFR timescale {:.3g} yr is below the first SFH age bin".format(timescale_yr))
    return (np.atleast_2d(sfh)[:, m] * widths[m]).sum(axis=1) / widths[m].sum()


def bolometric_luminosity(spectrum_full, wave_rest, lum_flux, z):
    """L_bol [erg/s] per sample from bagpipes' spectrum_full.

    model_galaxy.py:475-492 turns a rest-frame L_lambda into the observed flux as
    L_lambda / (4 pi d_L^2 (1 + z)) (lum_flux = 4 pi d_L^2), so the inversion is exact
    (compute_bagpipes_luminosity.py:236-253).
    """
    if not lum_flux > 1.0:
        raise ValueError("lum_flux={} (bagpipes sets 1 at z=0, where spectrum_full is already "
                         "a luminosity density)".format(lum_flux))
    return _trapz(np.asarray(spectrum_full) * lum_flux * (1.0 + z), x=np.asarray(wave_rest), axis=-1)


def sfh_components(fit_instructions):
    return [k for k, v in fit_instructions.items() if isinstance(v, dict) and "massformed" in v]


def _component_param(fit, order, comp, name):
    """Per-sample values of ``comp:name`` (fitted or fixed), or None."""
    key = "{}:{}".format(comp, name)
    samples = fit.posterior.samples
    if key in samples:
        return np.asarray(samples[key], dtype=float)[order]
    value = fit.fit_instructions.get(comp, {}).get(name)
    if sedfit._is_number(value):
        return np.full(len(order), float(value))
    return None


def posterior_arrays(fit, sfr_timescale_myr):
    """OrderedDict of per-sample arrays in chain order, plus scalars describing them."""
    post = fit.posterior
    order = sample_order(fit)
    idx = np.asarray(post.indices)[order]
    s = post.samples
    out = OrderedDict()
    out["chain_index"] = idx
    out["lnlike"] = np.asarray(fit.results["lnlike"], dtype=float)[idx]
    out["chisq_phot"] = np.asarray(s["chisq_phot"], dtype=float)[order]
    out["logmstar"] = np.asarray(s["stellar_mass"], dtype=float)[order]
    out["log_formed_mass"] = np.asarray(s["formed_mass"], dtype=float)[order]
    out["mass_weighted_age_gyr"] = np.asarray(s["mass_weighted_age"], dtype=float)[order]

    timescale_yr = float(sfr_timescale_myr) * 1e6
    sfr = mean_sfr(np.asarray(s["sfh"])[order], post.sfh.ages, post.sfh.age_widths, timescale_yr)
    if timescale_yr == bagpipes_sfr_timescale_yr():
        bp_sfr = np.asarray(s["sfr"], dtype=float)[order]
        if not np.allclose(sfr, bp_sfr, rtol=1e-10, atol=0.0):
            raise RuntimeError("SFR averaging disagrees with bagpipes' own sfr")
    with np.errstate(divide="ignore", invalid="ignore"):
        logsfr = np.where(sfr > 0, np.log10(sfr), np.nan)
    out["sfr"] = sfr
    out["logsfr"] = logsfr
    out["ssfr"] = logsfr - out["logmstar"]

    comps = sfh_components(fit.fit_instructions)
    comp = comps[0] if comps else None
    out["av"] = _component_param(fit, order, "dust", "Av")
    for name, key in (("age", "age_gyr"), ("tau", "tau_gyr"), ("metallicity", "metallicity")):
        out[key] = _component_param(fit, order, comp, name) if comp else None

    z = float(fit.fit_instructions["redshift"])
    mg = post.model_galaxy
    out["l_bol"] = bolometric_luminosity(np.asarray(s["spectrum_full"])[order], mg.wavelengths,
                                         mg.lum_flux, z)
    out["model_photometry"] = np.asarray(s["photometry"], dtype=float)[order]
    out["params"] = np.asarray(post.samples2d, dtype=float)[idx]
    out["param_names"] = np.array(post.fitted_model.params)
    meta = OrderedDict([("z", z), ("lum_flux", float(mg.lum_flux)), ("sfh_component", comp),
                        ("sfh_components", comps), ("chain_length", int(post.samples2d.shape[0])),
                        ("sfr_timescale_myr", float(sfr_timescale_myr)),
                        ("bagpipes_sfr_timescale_myr", bagpipes_sfr_timescale_yr() / 1e6)])
    return out, meta


def bagpipes_sfr_timescale_yr():
    """The averaging time of bagpipes' own `sfr` sample (bagpipes.config.sfr_timescale)."""
    import bagpipes
    return float(bagpipes.config.sfr_timescale)


def percentiles(values):
    """{"p16", "p50", "p84"} of the finite values, or None."""
    if values is None:
        return None
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return None
    p16, p50, p84 = np.percentile(a, [16, 50, 84])
    return OrderedDict([("p16", float(p16)), ("p50", float(p50)), ("p84", float(p84))])


def best_index(arrays):
    """Index of the best-fit sample: min chisq_phot (bagpipes_plot_helpers.py:169-177)."""
    return int(np.nanargmin(arrays["chisq_phot"]))


def summary(arrays, meta):
    out = OrderedDict()
    out["n_samples"] = int(len(arrays["chain_index"]))
    for key in ("logmstar", "logsfr", "ssfr", "av", "age_gyr", "tau_gyr", "metallicity", "l_bol"):
        out[key] = percentiles(arrays[key])
    out["sfr_timescale_myr"] = meta["sfr_timescale_myr"]
    out["best_index"] = best_index(arrays)
    out["best_criterion"] = "min chisq_phot"
    out["chain_length"] = meta["chain_length"]
    out["sfh_component"] = meta["sfh_component"]
    return out


def npz_arrays(arrays, meta):
    """sed_posteriors.npz contents (None entries dropped, scalars as 0-d arrays)."""
    out = OrderedDict((k, np.asarray(v)) for k, v in arrays.items() if v is not None)
    for k in ("z", "lum_flux", "sfr_timescale_myr", "chain_length"):
        out[k] = np.asarray(meta[k])
    out["sfh_component"] = np.asarray(meta["sfh_component"] or "")
    return out


# ---------------------------------------------------------------------------
# calibration samples
# ---------------------------------------------------------------------------

def calib_coefficients(fit):
    """(n, order + 1) Chebyshev coefficients, samples in chain order ('calib:0', 'calib:1', ...)."""
    samples = fit.posterior.samples
    order = sample_order(fit)
    cols = []
    while "calib:{}".format(len(cols)) in samples:
        cols.append(np.asarray(samples["calib:{}".format(len(cols))], dtype=float)[order])
    if not cols:
        return None
    return np.column_stack(cols)


def calib_check(fit, coefs, domain):
    """Max |calib_factor - bagpipes' own calib model| over every sample and fitted pixel."""
    ours = calib_factor(coefs, domain, fit.galaxy.spectrum[:, 0])
    theirs = np.asarray(fit.posterior.samples["calib"], dtype=float)[sample_order(fit)]
    return float(np.max(np.abs(ours - theirs)))


# ---------------------------------------------------------------------------
# SED panel (port of bagpipes_plot_helpers.compute_sed_panel_data)
# ---------------------------------------------------------------------------

def model_grid(filter_curves):
    """MODEL_GRID, widened at the same spacing to cover every filter's throughput."""
    lo, hi, n = MODEL_GRID
    step = (hi - lo) / (n - 1)
    for path in filter_curves:
        flo, fhi = filters.load_filter(path).wave_range
        lo, hi = min(lo, flo), max(hi, fhi)
    return np.linspace(lo, hi, int(round((hi - lo) / step)) + 1)


def read_curve(path):
    """(wavelength, throughput) as the pre-markhor code read it (np.loadtxt, unsorted)."""
    data = np.loadtxt(str(path))
    return data[:, 0], data[:, 1]


def band_flambda(wave, flux, curve, pivot):
    """Photon-weighted f_lambda of a spectrum through a filter, at ``pivot``.

    Port of model_flux_through_filter (bagpipes_plot_helpers.py:41-47) and
    compute_synthetic_mag (spectrometry/utils.py:263-329): the filter is cut to the
    spectrum's range, <f_lambda> = int f T lam / int T lam converted to f_nu with the cut
    filter's pivot, and back to f_lambda with ``pivot``. nan if <f_nu> <= 0.
    """
    fw, ft = curve
    wave = np.asarray(wave, dtype=float)
    m = (fw >= wave.min()) & (fw <= wave.max())
    if not m.any():
        return np.nan
    fw, ft = fw[m], ft[m]
    norm = _trapz(ft * fw, fw)
    if norm == 0:
        return np.nan
    f_eff = _trapz(np.interp(fw, wave, flux, left=0, right=0) * ft * fw, fw) / norm
    lp2 = norm / _trapz(ft / fw, fw)
    if not f_eff * lp2 > 0:
        return np.nan
    return f_eff * lp2 / pivot ** 2


def bin_spectrum(wave, flux, err, bin_width):
    """Inverse-variance mean in fixed-width bins starting at the first pixel, at the nominal
    bin centres (bagpipes_plot_helpers.py:50-90). Empty bins are nan."""
    if bin_width is None or bin_width <= 0:
        return wave, flux, err
    bins = np.arange(wave.min(), wave.max() + bin_width, bin_width)
    idx = np.digitize(wave, bins)
    bw, bf, be = [], [], []
    for b in range(1, len(bins)):
        bw.append((bins[b - 1] + bins[b]) / 2.0)
        sel = idx == b
        f_bin, e_bin = flux[sel], err[sel]
        valid = np.isfinite(f_bin) & np.isfinite(e_bin) & (e_bin > 0)
        if sel.any() and valid.any():
            weights = 1.0 / e_bin[valid] ** 2
            bf.append(np.average(f_bin[valid], weights=weights))
            be.append(np.sqrt(1.0 / np.sum(weights)))
        else:
            bf.append(np.nan)
            be.append(np.nan)
    return np.array(bw), np.array(bf), np.array(be)


def bin_weights(wave, flux, err, bin_width):
    """(n_bin, n_pix) weights of bin_spectrum's inverse-variance means: row b holds
    1/err^2 / sum(1/err^2) over bin b's valid pixels (finite flux and err, err > 0), so
    ``B.dot(x)`` is any per-pixel quantity binned like the data. Empty bins are nan rows."""
    wave = np.asarray(wave, dtype=float)
    flux = np.asarray(flux, dtype=float)
    err = np.asarray(err, dtype=float)
    bins = np.arange(wave.min(), wave.max() + bin_width, bin_width)
    idx = np.digitize(wave, bins)
    valid = np.isfinite(flux) & np.isfinite(err) & (err > 0)
    B = np.full((len(bins) - 1, wave.size), np.nan)
    for b in range(1, len(bins)):
        sel = (idx == b) & valid
        if sel.any():
            w = np.where(sel, 1.0 / np.where(sel, err, 1.0) ** 2, 0.0)
            B[b - 1] = w / w.sum()
    return B


def interp_bin_matrix(xp, x, B):
    """(len(xp), n_bin) K with ``row.dot(K) == B.dot(np.interp(x, xp, row))`` for any row
    on the grid ``xp`` (ascending, covering ``x``): linear interpolation onto ``x`` and the
    bin weights ``B`` in one matrix. nan columns for the empty bins."""
    xp = np.asarray(xp, dtype=float)
    x = np.asarray(x, dtype=float)
    j = np.clip(np.searchsorted(xp, x), 1, xp.size - 1)
    t = np.clip((x - xp[j - 1]) / (xp[j] - xp[j - 1]), 0.0, 1.0)
    K = np.zeros((xp.size, B.shape[0]))
    empty = ~np.isfinite(B).all(axis=1)
    Bz = np.where(np.isfinite(B), B, 0.0)
    np.add.at(K, j - 1, ((1.0 - t)[:, None] * Bz.T))
    np.add.at(K, j, (t[:, None] * Bz.T))
    K[:, empty] = np.nan
    return K


def sed_panel_data(fit, best_params, calib_best, spectrum_full, bin_width, settings):
    """The arrays of the SED panel (see the module docstring).

    ``best_params`` is the samples2d row of the best-fit sample, ``calib_best`` bagpipes'
    calib model for it on the fitted pixels (None without a spectrum), ``spectrum_full``
    the (n, n_wave) posterior spectra.
    """
    import bagpipes
    post = fit.posterior
    z = float(fit.fit_instructions["redshift"])
    out = OrderedDict()

    # Best-fit model on a fixed grid: the best sample's fitted parameters merged into the
    # model components (bagpipes_plot_helpers.py:213-281).
    fm = post.fitted_model
    fm._update_model_components(np.asarray(best_params, dtype=float))
    model = bagpipes.model_galaxy(copy.deepcopy(fm.model_components),
                                  spec_wavs=model_grid(settings["filter_curves"]))
    model_wave = sedfit.from_model(model.spectrum[:, 0], settings)
    model_flux = np.array(model.spectrum[:, 1], dtype=float)
    out["model_wave"] = model_wave
    out["model_flux"] = model_flux
    out["bin_width"] = np.asarray(float(bin_width))

    # 68% band of the posterior spectra; model_galaxy.wavelengths is rest frame.
    sf = np.asarray(spectrum_full, dtype=float)
    band_wave = sedfit.from_model(np.asarray(post.model_galaxy.wavelengths, dtype=float) * (1.0 + z), settings)
    out["band_wave"] = band_wave
    out["band_p16"] = np.percentile(sf, 16, axis=0)
    out["band_p84"] = np.percentile(sf, 84, axis=0)

    # MUSE spectrum in calibrated space (raw x calib), binned, with the model at the bins.
    galaxy = fit.galaxy
    if galaxy.spectrum_exists:
        wave_raw = sedfit.from_model(galaxy.spectrum[:, 0], settings)
        flux_raw = np.array(galaxy.spectrum[:, 1], dtype=float)
        err_raw = np.array(galaxy.spectrum[:, 2], dtype=float)
        flux_corr = flux_raw * calib_best
        err_corr = err_raw * np.abs(calib_best)
        bad = (flux_raw == 0) | (err_raw <= 0) | ~np.isfinite(flux_raw) | ~np.isfinite(err_raw)
        flux_corr[bad] = np.nan
        err_corr[bad] = np.nan
        bw, bf, be = bin_spectrum(wave_raw, flux_corr, err_corr, bin_width)
        # The model binned as the data are: the inverse-variance mean over each bin's fitted
        # pixels. Sampled at the bin centre instead, it drops into whatever absorption line
        # sits there (a Balmer line at a bin centre read as tens of sigma off the data).
        B = bin_weights(wave_raw, flux_corr, err_corr, bin_width)
        model_at_bw = B.dot(np.interp(wave_raw, model_wave, model_flux))
        samp = sf.dot(interp_bin_matrix(band_wave, wave_raw, B))
        out["bw"], out["bf"], out["be"] = bw, bf, be
        out["model_at_bw"] = model_at_bw
        out["model_bw_err_lo"] = model_at_bw - np.percentile(samp, 16, axis=0)
        out["model_bw_err_hi"] = np.percentile(samp, 84, axis=0) - model_at_bw

    # Photometry, and the model averaged through each filter.
    phot = np.asarray(galaxy.photometry, dtype=float)
    keep = np.isfinite(phot[:, 0])
    idxs = np.nonzero(keep)[0]
    curves = [read_curve(p) for p in settings["filter_curves"]]
    pivots = np.array([filters.load_filter(p).pivot for p in settings["filter_curves"]])
    model_at_phot = np.array([band_flambda(model_wave, model_flux, curves[i], pivots[i]) for i in idxs])
    out["phot_x"] = phot[keep, 0]
    out["phot_y"] = phot[keep, 1]
    out["phot_err"] = phot[keep, 2]
    out["phot_idx"] = idxs
    out["model_at_phot"] = model_at_phot
    samp = np.array([[band_flambda(band_wave, row, curves[i], pivots[i]) for i in idxs] for row in sf])
    with np.errstate(invalid="ignore"):
        p16 = np.nanpercentile(samp, 16, axis=0)
        p84 = np.nanpercentile(samp, 84, axis=0)
    out["model_phot_err_lo"] = np.where(np.isfinite(p16), model_at_phot - p16, 0.0)
    out["model_phot_err_hi"] = np.where(np.isfinite(p84), p84 - model_at_phot, 0.0)

    out["redshift"] = np.asarray(z)
    out["phot_bands"] = np.array([str(b) for b in np.asarray(settings["bands"])[idxs]])
    out["phot_labels"] = np.array([str(b) for b in np.asarray(settings["band_labels"])[idxs]])
    out["phot_pivot"] = pivots[idxs]
    out["filter_curves"] = np.array([str(p) for p in np.asarray(settings["filter_curves"])[idxs]])
    return out
