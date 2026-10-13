"""The flux scale of a slit spectrum's emission lines, from their equivalent widths and the
photometry-only bagpipes fit. The slit spectrum's continuum is fitted nowhere.

A slit spectrum (markhor.slitspec) is only relatively flux-calibrated, and its slit holds part of
the galaxy. Its emission lines are put on the photometric scale through their equivalent widths:
a line's flux is EW x the model continuum at the line, with the EW measured against the line's own
local baseline in linefit (the straight continuum of its +-continuum_half_width window, fitted with
the line; nothing outside the line windows) and the model continuum from every posterior sample of
the photometry-only fit (bagpipes ``posterior.predict`` on the slit grid, smoothed to the slit LSF,
with linefit's window model fitted to it: markhor.sed.absorption, so both baselines are defined the
same way).

So that the line ratios stay those of the spectrum (the Balmer decrement, BPT, metallicity), one
scale serves all lines of a galaxy: per posterior sample s

    k_s = sum_w W_w (C_model,s(w) / C_slit,j(s)(w)) / sum_w W_w

over the line windows w whose local baseline is detected (S/N >= MIN_WINDOW_SNR), with C the window
continuum at its first line's centre, C_slit from a random linefit chain sample j(s) (the baseline's
own noise), and W_w the baseline's S/N^2. A line's flux is then F_raw x k_s, which equals
EW x C_model at that line wherever the slit's relative calibration follows the model's continuum
shape; the per-window ratios are reported, and their spread measures how far it does not.

k_s is written as an order-0 calibration (calib_samples.npz, markhor.sed.calib: calibrated flux =
data x calib), so calib_lines, sfr and ism need no change. Kept importable under Python 3.7.
"""

import math

import numpy as np

from markhor import lines as L

MIN_WINDOW_SNR = 2.0        # a window's local baseline counts towards the scale above this S/N


def lsf_fwhm(wave, spec):
    """FWHM [A] at ``wave`` from a ``fwhm_poly:c0,c1,...`` string."""
    return 2.3548 * np.asarray(L.lsf_sigma(wave, spec), dtype=float)


def convolve_to_lsf(wave, flux2d, lsf_spec, r_model=1000.0):
    """The model spectra (n, n_pix) on the slit grid smoothed from bagpipes' R = r_model to the
    slit's LSF: a Gaussian of sigma^2 = sigma_slit^2 - sigma_model^2 at the median wavelength."""
    from scipy.ndimage import gaussian_filter1d
    lam = float(np.median(wave))
    s_slit = float(lsf_fwhm(lam, lsf_spec)) / 2.3548
    s_model = lam / r_model / 2.3548
    extra = math.sqrt(max(s_slit ** 2 - s_model ** 2, 0.0))
    step = float(np.median(np.diff(wave)))
    if extra / step < 0.3:
        return np.asarray(flux2d, dtype=float)
    return gaussian_filter1d(np.asarray(flux2d, dtype=float), extra / step, axis=-1, mode="nearest")


def window_lines(lm):
    """[(window index, first line index in lm.lines, [line names])] of the line model's windows."""
    out = []
    for k, w in enumerate(lm.windows):
        names = [n for n in lm.lines if lm.window_of.get(n) == k]
        if names:
            out.append((k, list(lm.lines).index(names[0]), names))
    return out


def ew_scale(cont_model, cont_slit, windows, seed=7, min_window_snr=MIN_WINDOW_SNR):
    """The per-sample line flux scale k (see the module docstring).

    ``cont_model`` (n_post, n_line): the model's window continuum at each line (posterior samples,
    chain order); ``cont_slit`` (n_chain, n_line): linefit's local baseline at each line (chain
    samples); ``windows``: window_lines. Returns a dict: k (n_post), windows (per-window record:
    lines, slit baseline S/N, ratio median and spread, weight, used), scale (median k), scale_snr.
    """
    cm = np.atleast_2d(np.asarray(cont_model, dtype=float))
    cs = np.atleast_2d(np.asarray(cont_slit, dtype=float))
    rng = np.random.RandomState(int(seed))
    recs, use = [], []
    for k, j, names in windows:
        c = cs[:, j]
        med, sd = float(np.median(c)), float(np.std(c))
        snr = med / sd if sd > 0 else float("inf")
        ok = med > 0 and snr >= float(min_window_snr) and np.all(np.isfinite(cm[:, j]))
        ratio = np.median(cm[:, j]) / med if med > 0 else float("nan")
        recs.append({"window": k, "lines": names, "baseline_snr": snr, "ratio": float(ratio),
                     "ratio_spread": float(np.std(cm[:, j]) / med) if med > 0 else float("nan"),
                     "weight": snr ** 2 if ok else 0.0, "used": bool(ok)})
        if ok:
            use.append((j, snr ** 2))
    if not use:
        raise ValueError("no line window has a detected local baseline (S/N >= {}): the lines' EWs, and so "
                         "their flux scale, are not measured".format(min_window_snr))
    js = np.array([u[0] for u in use])
    W = np.array([u[1] for u in use])
    pick = rng.randint(cs.shape[0], size=cm.shape[0])            # a chain sample per posterior sample
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = cm[:, js] / cs[pick][:, js]                     # (n_post, n_window)
    ratios = np.where(np.isfinite(ratios) & (cs[pick][:, js] > 0), ratios, np.nan)
    Wm = np.where(np.isfinite(ratios), W[None, :], 0.0)
    k = np.nansum(ratios * Wm, axis=1) / np.sum(Wm, axis=1)
    k = np.where(np.isfinite(k), k, np.nanmedian(k))
    scale = float(np.median(k))
    snr = scale / float(np.std(k)) if np.std(k) > 0 else float("inf")
    return {"k": k, "windows": recs, "scale": scale, "scale_snr": snr, "n_windows": int(len(use))}


def check(result, min_snr):
    """Problems that stop the stage: k <= 0, or a scale measured below min_snr."""
    out = []
    frac = float(np.mean(result["k"] > 0))
    if frac < 0.99:
        out.append("the line flux scale is <= 0 in {:.1%} of the samples".format(1 - frac))
    if not result["scale_snr"] >= float(min_snr):
        out.append("the line flux scale has S/N {:.1f} < slit_calib.min_snr {}".format(result["scale_snr"], min_snr))
    return out
