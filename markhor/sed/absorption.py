"""Stellar Balmer absorption under the emission lines, from the bagpipes posterior.

linefit models each line window as a straight continuum plus LSF-convolved Gaussians
(markhor.linefit.model). Under a Balmer emission line the stellar continuum has an
absorption trough tens of Angstrom wide: the window's straight continuum runs across the
trough's wings while the line's Gaussian, as narrow as the emission, sits in its core, so
the fitted emission flux falls short by part of the trough. linefit's model is linear in
its continuum levels, slopes and line fluxes (centres, widths and doublet ratios fixed),
so that shortfall is exactly what the same least-squares fit returns for a spectrum of
stellar continuum alone, sign reversed::

    flux_missed = -(line flux of linefit's model fitted to the stellar spectrum)

It is computed for every posterior sample of the bagpipes fit, from its ``spectrum_full``:
the dust-attenuated stellar model, which carries no nebular emission as long as the
fit_instructions have no ``nebular`` component (checked). The fit reproduces linefit's own:

  * the MUSE pixel grid of the fitted spectrum (spectrum_1d.fits WAVE, in its medium); the
    model is moved there from observed vacuum wavelengths by linear interpolation;
  * linefit's pixels (``linefit.fitter.fit_mask``): valid, outside the AO notch and the sky
    lines of the line-fit configuration, inside a window; weights 1/ERR^2;
  * linefit's design: a level and a slope per window, and for every free flux parameter its
    unit-flux, LSF-convolved profile at the chain-median centres, widths and doublet ratios.

bagpipes models the spectrum in the calibrated (photometric) flux scale, the scale of
calib_lines' fluxes, so ``flux_missed`` adds to those directly. ``ew_obs`` is
flux_missed over the fitted continuum at the line (observed-frame Angstrom). bagpipes
resolves its models at R = 1000 here (config.R_spec), coarser than MUSE (R ~ 2000-3500);
the troughs are tens of Angstrom wide, so this barely matters.

Kept importable under Python 3.7 (the bagpipes environment).
"""

import json

import numpy as np

from markhor import lines as L

BALMER = [n for n in L.LINES if L.kind_of(n) == "balmer"]


def chain_median_theta(chain):
    """Per-parameter median of the linefit chain samples (as markhor.linefit.model.evaluate)."""
    return np.median(np.asarray(chain["samples"], dtype=float), axis=0)


def fit_pixels(lm, wave, flux, err, notch, sky_lines, sky_half_width):
    """linefit's likelihood pixels (markhor.linefit.fitter.fit_mask) for model ``lm``."""
    valid = L.valid_pixels(flux, err)
    return (valid & ~L.notch_mask(wave, notch) & ~L.sky_mask(wave, list(sky_lines or []), sky_half_width)
            & lm.in_windows(wave))


def design_matrix(lm, theta, wave, pix):
    """(A, flux_labels, cont_labels): linefit's linear design on ``wave[pix]``.

    Columns: per window its level and its slope (lm.windows), then the unit-flux profile
    of each free flux parameter (``flux_<line>``: the line plus any line tied to it, at
    ``theta``'s centres, widths and doublet ratios).
    """
    wave = np.asarray(wave, dtype=float)
    cols, cont_labels = [], []
    for w in lm.windows:
        inw = ((wave >= w["lo"]) & (wave <= w["hi"])).astype(float)
        cols.append(inw)
        cols.append(inw * (wave - w["ref"]))
        cont_labels += [w["level"], w["slope"]]
    flux_labels = [k for k in lm.labels if k.startswith("flux_")]
    base = np.array(theta, dtype=float)
    for k in flux_labels:
        base[lm.index[k]] = 0.0
    for k in flux_labels:
        t = base.copy()
        t[lm.index[k]] = 1.0
        cols.append(lm.lines_only(t, wave))
    A = np.column_stack(cols)[pix]
    return A, flux_labels, cont_labels


def model_on_pixels(model_wave_vac, model_flux, pix_wave_vac):
    """Linear interpolation of every row of ``model_flux`` (n, n_model) onto ``pix_wave_vac``."""
    mw = np.asarray(model_wave_vac, dtype=float)
    S = np.atleast_2d(np.asarray(model_flux, dtype=float))
    x = np.asarray(pix_wave_vac, dtype=float)
    if x.min() < mw[0] or x.max() > mw[-1]:
        raise ValueError("the stellar model ({:.0f}-{:.0f} A) does not cover the line windows "
                         "({:.0f}-{:.0f} A)".format(mw[0], mw[-1], x.min(), x.max()))
    j = np.clip(np.searchsorted(mw, x), 1, mw.size - 1)
    t = (x - mw[j - 1]) / (mw[j] - mw[j - 1])
    return S[:, j - 1] * (1.0 - t) + S[:, j] * t


def missed_flux(lm, theta, wave, flux, err, model_wave_vac, model_flux, medium,
                notch=None, sky_lines=(), sky_half_width=10.0):
    """Emission-line flux linefit misses under the stellar continuum, per model row.

    ``wave``, ``flux``, ``err``: the fitted MUSE spectrum (medium ``medium``);
    ``model_wave_vac``, ``model_flux`` (n, n_model): stellar model spectra, observed vacuum
    Angstrom, the calibrated flux scale. Returns a dict:
      flux_missed  (n, n_line) -(flux linefit's fit gives the stellar spectrum), lm.lines order
      continuum    (n, n_line) the fitted window continuum at each line centre
      ew_obs       (n, n_line) flux_missed / continuum [observed A]
      n_pix        pixels used
    """
    wave = np.asarray(wave, dtype=float)
    pix = fit_pixels(lm, wave, flux, err, notch, sky_lines, sky_half_width)
    if pix.sum() < 3:
        raise ValueError("no line-fit pixels to measure the stellar absorption on")
    A, flux_labels, cont_labels = design_matrix(lm, theta, wave, pix)
    pw = wave[pix]
    pw_vac = np.asarray(L.air_to_vac(pw), dtype=float) if medium == "air" else pw
    M = model_on_pixels(model_wave_vac, model_flux, pw_vac)            # (n, n_pix)
    sw = 1.0 / np.asarray(err, dtype=float)[pix]
    X = np.linalg.lstsq(A * sw[:, None], (M * sw[None, :]).T, rcond=None)[0]   # (n_par, n)
    n = M.shape[0]
    th = np.tile(np.asarray(theta, dtype=float), (n, 1))
    for i, k in enumerate(cont_labels + flux_labels):
        th[:, lm.index[k]] = X[i]
    fitted = lm.line_fluxes(th)                                       # (n, n_line)
    cont = lm.continuum_at(th, np.tile(lm.line_centres(np.asarray(theta, dtype=float)), (n, 1)))
    missed = -fitted
    with np.errstate(divide="ignore", invalid="ignore"):
        ew = np.where(cont > 0, missed / cont, np.nan)
    return {"flux_missed": missed, "continuum": cont, "ew_obs": ew, "n_pix": int(pix.sum())}


def from_chain(chain, spectrum, model_wave_vac, model_flux, notch=None):
    """missed_flux for a loaded linefit chain.npz and spectrum (wave, flux, err).

    Sky lines (air) and their half width come from the chain's own line-fit configuration
    (config_json) and are moved to the chain's medium; the notch is the cube's (muse.notch, the spectrum's medium), as linefit
    used it. Returns missed_flux's dict plus ``lines`` and ``balmer`` (bool per line).
    """
    from markhor.linefit.model import model_from_chain
    lm = model_from_chain(chain)
    raw = chain["config_json"] if "config_json" in chain else "{}"
    lcfg = json.loads(str(raw.item() if hasattr(raw, "item") else raw) or "{}")
    medium = str(chain["medium"]) if "medium" in chain else lm.medium
    wave, flux, err = spectrum
    out = missed_flux(lm, chain_median_theta(chain), wave, flux, err, model_wave_vac, model_flux,
                      medium, notch=notch, sky_lines=L.sky_in_medium(lcfg.get("sky_lines"), medium),
                      sky_half_width=float(lcfg.get("sky_half_width") or 0.0))
    out["lines"] = list(lm.lines)
    out["balmer"] = np.array([n in BALMER for n in lm.lines])
    return out
