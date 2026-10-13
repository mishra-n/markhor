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

Per posterior sample s, the window ratio C_model,s(w) / C_slit,j(s)(w) is formed for every line
window w, with C the window continuum at its first line's centre and C_slit from a random linefit
chain sample j(s) (the baseline's own noise). One global scale

    k_s = sum_w W_w (C_model,s(w) / C_slit,j(s)(w)) / sum_w W_w

averages them over the windows whose local baseline is detected (S/N >= MIN_WINDOW_SNR), weighted
by the baseline's S/N^2 (W_w).

slit_calib.line_scale chooses how the lines use it (applied in calib_lines, ``line_scale`` here):
- ``per_line`` (default): each line window whose baseline has S/N >= slit_calib.min_baseline_snr
  at its strongest line gets the factor C_model,s / C_slit,i there, with C_slit from the same
  linefit chain sample i as the flux (linefit's own EW posterior): that line's flux is its EW x
  C_model, and the window's other lines keep the spectrum's ratio to it ([NII]/Halpha, doublets).
  The ratio of lines in different windows is then that of their EWs x the model continuum's, free
  of the slit's relative calibration. Lines in windows on an undetected baseline take the global k.
- ``global``: every line x k_s, so all line ratios are the slit spectrum's.
The overlap test against MUSE (docs/slit_dwarfs_2026-10-12.md) found the global scale's Balmer
decrements 0.2 dex above MUSE's: the slit reductions' relative calibration.

k_s is written as an order-0 calibration (calib_samples.npz, markhor.sed.calib: calibrated flux =
data x calib). calib_lines replaces it per line under ``per_line``, from linefit's chain and the
model continua in stellar_absorption.npz; sfr and ism need no change. Kept importable under
Python 3.7.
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
        cmed = float(np.median(cm[:, j]))
        recs.append({"window": k, "lines": names, "baseline_snr": snr, "ratio": float(ratio),
                     # the model continuum's own fractional spread over the posterior
                     "ratio_spread": float(np.std(cm[:, j]) / cmed) if cmed > 0 else float("nan"),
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


def line_scale(cal_global, chain_index, calib_index, cont_slit, cont_model, min_baseline_snr, groups=None):
    """Per-line calibration factors (slit_calib.line_scale per_line; see the module docstring).

    ``cal_global`` (n_draw, n_line): the global scale of each draw (calib_lines' order-0 calib);
    ``chain_index`` / ``calib_index`` (n_draw,): each draw's linefit chain sample and posterior
    sample; ``cont_slit`` (n_chain, n_line): linefit's local baseline at each line, per chain sample;
    ``cont_model`` (n_post, n_line): the model's window continuum at each line, per posterior sample;
    ``groups``: [(reference line index, [line indices])] per line window (None: every line alone).

    One factor per window, cont_model / cont_slit at its reference line (its strongest), so the lines
    of a window keep the spectrum's ratios ([NII]/Halpha, the [SII] doublet) and the reference line's
    flux is its EW x the model continuum. A window whose baseline at the reference is detected at
    S/N >= min_baseline_snr gets it; a draw whose baseline sample is <= 0 (EW undefined; ~0.1% at
    S/N 3) keeps the global scale. Returns (calib (n_draw, n_line), per-line mode "ew" | "global",
    baseline S/N at each line's reference (n_line,), fraction of draws on the global scale (n_line,)).
    """
    cs = np.atleast_2d(np.asarray(cont_slit, dtype=float))
    cm = np.atleast_2d(np.asarray(cont_model, dtype=float))
    ci = np.asarray(chain_index, dtype=int)
    pi = np.asarray(calib_index, dtype=int)
    calib = np.array(cal_global, dtype=float, copy=True)
    n_line = cs.shape[1]
    groups = groups if groups is not None else [(j, [j]) for j in range(n_line)]
    modes, snrs, fallback = ["global"] * n_line, np.full(n_line, np.nan), np.ones(n_line)
    for ref, members in groups:
        c = cs[:, ref]
        med, sd = float(np.median(c)), float(np.std(c))
        snr = med / sd if sd > 0 else float("inf")
        snrs[list(members)] = snr
        if not (med > 0 and snr >= float(min_baseline_snr) and np.all(np.isfinite(cm[:, ref]))):
            continue
        den = c[ci]
        ok = den > 0
        fac = cm[pi[ok], ref] / den[ok]
        for j in members:
            calib[ok, j] = fac
            modes[j] = "ew"
            fallback[j] = float(np.mean(~ok))
    return calib, modes, snrs, fallback


def check(result, min_snr):
    """Problems that stop the stage: k <= 0, or a scale measured below min_snr."""
    out = []
    frac = float(np.mean(result["k"] > 0))
    if frac < 0.99:
        out.append("the line flux scale is <= 0 in {:.1%} of the samples".format(1 - frac))
    if not result["scale_snr"] >= float(min_snr):
        out.append("the line flux scale has S/N {:.1f} < slit_calib.min_snr {}".format(result["scale_snr"], min_snr))
    return out
