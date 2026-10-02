"""Emission-line model: linear continuum per window plus LSF-convolved Gaussians.

Port of the pre-markhor spectrometry/fitting.py EmissionLineFitter model and
spectrometry/models.py convolve_model_per_window. The parameterisation is described by a
JSON-able *spec* (stored as ``model_json`` in linefit/chain.npz), so the model can be
rebuilt without the fitter::

    from markhor.linefit.model import evaluate
    chain = dict(np.load("linefit/chain.npz"))
    model, continuum = evaluate(chain, wave)        # posterior-median parameters

Parameters (``labels``), in this order:
    cont_<window>_slope, cont_<window>_level   continuum = level + slope * (wave - ref)
    sigma_v | sigma_v_<group>                  intrinsic velocity dispersion [km/s]
    flux_<line>                                line flux [erg/s/cm^2]
    ratio_<num>_<den>                          flux ratio of a density-sensitive doublet
    dz                                         line centres = observed_wavelength(line, z + dz)

A window is the wavelength range +-continuum_half_width around the lines of one continuum
group (markhor.lines.group_of), fixed at the nominal z; overlapping windows are merged.
Rest wavelengths are vacuum and are converted to the spectrum's medium.

Line profile (spec ``profile``):
    pixel_integrated  one Gaussian of sigma_tot^2 = sigma_int^2 + sigma_LSF(centre)^2 (the
                      analytic convolution of the intrinsic line with the Gaussian LSF),
                      integrated over each pixel (edges at the midpoints between wavelengths)
                      and divided by the pixel width. Conserves the line flux for any width
                      and sub-pixel position.
    (absent)          the legacy profile of chains from before 2026-10-02: the intrinsic
                      Gaussian sampled at pixel centres, then convolved numerically with the
                      LSF (convolve_per_window). Its flux depends on the line's position in
                      the pixel once sigma_int is below about half a pixel (sigma_v < 30-40
                      km/s on MUSE).
"""

import json
from collections import OrderedDict

import numpy as np
from scipy.special import ndtr

from markhor import lines as L

# convolve_model_per_window settings (fitting.py:366, models.py:31)
LSF_HALF_WIDTH = 20.0
LSF_PADDING = 4.0
GAUSS_NSIGMA = 5.0
SQRT_2PI = np.sqrt(2.0 * np.pi)
PROFILE = "pixel_integrated"


def build_spec(fit_lines, z, medium, lsf, continuum_half_width, tie_widths, sigma_v_bounds,
               dz_bound, flux_scale, profile=PROFILE):
    """Parameterisation for the lines ``fit_lines`` (ordered by wavelength here).

    ``flux_scale`` (the spectrum's maximum |flux|) sets the continuum and flux bounds as
    in fitting.py:113-120,188: continuum within +-10 flux_scale, line fluxes in
    (0, 1000 flux_scale).
    """
    fit_lines = sorted(fit_lines, key=L.rest_wavelength)
    fs = float(flux_scale)
    nominal = {n: float(L.observed_wavelength(n, z, medium)) for n in fit_lines}

    groups = OrderedDict()
    for n in fit_lines:
        groups.setdefault(L.group_of(n), []).append(n)
    spans = sorted(([min(nominal[n] for n in ls) - continuum_half_width,
                     max(nominal[n] for n in ls) + continuum_half_width, [g], list(ls)]
                    for g, ls in groups.items()), key=lambda s: s[0])
    merged = []
    for lo, hi, gs, ls in spans:
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
            merged[-1][2] += gs
            merged[-1][3] += ls
        else:
            merged.append([lo, hi, gs, ls])

    labels, bounds, windows = [], [], []
    for lo, hi, gs, ls in merged:
        name = "+".join(gs)
        windows.append({"name": name, "groups": gs, "lines": sorted(ls, key=L.rest_wavelength),
                        "lo": lo, "hi": hi, "ref": 0.5 * (lo + hi),
                        "slope": "cont_{}_slope".format(name),
                        "level": "cont_{}_level".format(name)})
        labels += ["cont_{}_slope".format(name), "cont_{}_level".format(name)]
        bounds += [[-10.0 * fs, 10.0 * fs], [-10.0 * fs, 10.0 * fs]]

    sigma_of = {}
    if tie_widths:
        labels.append("sigma_v")
        bounds.append(list(sigma_v_bounds))
        sigma_of = {n: "sigma_v" for n in fit_lines}
    else:
        for g, ls in groups.items():
            labels.append("sigma_v_" + g)
            bounds.append(list(sigma_v_bounds))
            for n in ls:
                sigma_of[n] = "sigma_v_" + g

    # doublet ties (fitting.py:189-205, with the markhor.lines ratios)
    tied, ratio_of = OrderedDict(), OrderedDict()
    for strong, weak, ratio in L.FIXED_DOUBLETS:
        if strong in nominal and weak in nominal:
            tied[weak] = [strong, float(ratio)]
    for num, den, rb in L.FREE_DOUBLETS:
        if num in nominal and den in nominal and num not in tied and den not in tied:
            ratio_of[num] = [den, "ratio_{}_{}".format(num, den), list(rb)]

    for n in fit_lines:
        if n not in tied and n not in ratio_of:
            labels.append("flux_" + n)
            bounds.append([0.0, 1000.0 * fs])
    flux_of = OrderedDict()
    for n in fit_lines:
        if n in tied:
            strong, ratio = tied[n]
            flux_of[n] = {"flux": "flux_" + strong, "factor": 1.0 / ratio, "ratio": None}
        elif n in ratio_of:
            den, rlabel, _ = ratio_of[n]
            flux_of[n] = {"flux": "flux_" + den, "factor": 1.0, "ratio": rlabel}
        else:
            flux_of[n] = {"flux": "flux_" + n, "factor": 1.0, "ratio": None}
    for num, (den, rlabel, rb) in ratio_of.items():
        labels.append(rlabel)
        bounds.append(list(rb))

    labels.append("dz")
    bounds.append([-float(dz_bound), float(dz_bound)])

    return {
        "z": float(z), "medium": str(medium), "lsf": str(lsf),
        "lines": list(fit_lines),
        "labels": labels,
        "bounds": bounds,
        "windows": windows,
        "sigma_of": sigma_of,
        "flux_of": flux_of,
        "tied": tied,
        "ratios": {n: {"denominator": v[0], "label": v[1], "bounds": v[2]}
                   for n, v in ratio_of.items()},
        "lsf_half_width": LSF_HALF_WIDTH,
        "lsf_padding": LSF_PADDING,
        "gauss_nsigma": GAUSS_NSIGMA,
        **({"profile": profile} if profile else {}),
    }


class LineModel(object):
    """Evaluates the model described by a spec (see ``build_spec``)."""

    def __init__(self, spec):
        self.spec = spec
        self.labels = list(spec["labels"])
        self.index = {k: i for i, k in enumerate(self.labels)}
        self.lines = list(spec["lines"])
        self.z = float(spec["z"])
        self.medium = spec["medium"]
        self.lsf = spec["lsf"]
        self.profile = spec.get("profile")
        if self.profile not in (None, PROFILE):
            raise ValueError("unknown line profile {!r}".format(self.profile))
        self.windows = spec["windows"]
        self.bounds = np.array(spec["bounds"], dtype=float)
        self.rest = np.array([L.rest_wavelength(n) for n in self.lines])
        self.window_of = {}
        for k, w in enumerate(self.windows):
            for n in w["lines"]:
                self.window_of[n] = k
        fo = spec["flux_of"]
        self._flux_idx = np.array([self.index[fo[n]["flux"]] for n in self.lines])
        self._flux_fac = np.array([fo[n]["factor"] for n in self.lines])
        self._ratio_idx = [self.index[fo[n]["ratio"]] if fo[n]["ratio"] else None
                           for n in self.lines]
        self._sigma_idx = np.array([self.index[spec["sigma_of"][n]] for n in self.lines])
        self._ratios = [(j, ri) for j, ri in enumerate(self._ratio_idx) if ri is not None]
        self._dz = self.index["dz"]
        self._win = [(w["lo"], w["hi"], w["ref"], self.index[w["level"]], self.index[w["slope"]])
                     for w in self.windows]

    @property
    def ndim(self):
        return len(self.labels)

    # ---- per-line quantities (theta may be (n_par,) or (n, n_par)) ---------
    def line_fluxes(self, theta):
        t = np.atleast_2d(theta)
        f = t[:, self._flux_idx] * self._flux_fac
        for j, ri in enumerate(self._ratio_idx):
            if ri is not None:
                f[:, j] = f[:, j] * t[:, ri]
        return f if np.ndim(theta) == 2 else f[0]

    def line_sigmas(self, theta):
        t = np.atleast_2d(theta)
        s = t[:, self._sigma_idx]
        return s if np.ndim(theta) == 2 else s[0]

    def line_centres(self, theta):
        """Observed centres [A, spectrum medium]."""
        t = np.atleast_2d(theta)
        lam = self.rest[None, :] * (1.0 + self.z + t[:, self._dz][:, None])
        c = np.asarray(L.vac_to_air(lam) if self.medium == "air" else lam, dtype=float)
        return c if np.ndim(theta) == 2 else c[0]

    def continuum_at(self, theta, wave_per_line):
        """Continuum of each line's window at the given wavelength(s) [(n, n_line)]."""
        t = np.atleast_2d(theta)
        w = np.atleast_2d(wave_per_line)
        out = np.empty((max(t.shape[0], w.shape[0]), len(self.lines)))
        for j, n in enumerate(self.lines):
            win = self.windows[self.window_of[n]]
            out[:, j] = (t[:, self.index[win["level"]]]
                         + t[:, self.index[win["slope"]]] * (w[:, j] - win["ref"]))
        return out if np.ndim(theta) == 2 else out[0]

    # ---- spectra ----------------------------------------------------------
    def in_windows(self, wave):
        wave = np.asarray(wave, dtype=float)
        m = np.zeros(wave.shape, dtype=bool)
        for lo, hi, _, _, _ in self._win:
            m |= (wave >= lo) & (wave <= hi)
        return m

    def continuum(self, theta, wave):
        """Linear continuum in every window; NaN outside the windows."""
        wave = np.asarray(wave, dtype=float)
        out = np.full(wave.shape, np.nan)
        for lo, hi, ref, il, isl in self._win:
            m = (wave >= lo) & (wave <= hi)
            out[m] = theta[il] + theta[isl] * (wave[m] - ref)
        return out

    def lines_only(self, theta, wave):
        """LSF-convolved emission lines on an ascending ``wave`` (fitting.py:256-375)."""
        wave = np.asarray(wave, dtype=float)
        theta = np.asarray(theta, dtype=float)
        flux = theta[self._flux_idx] * self._flux_fac
        for j, ri in self._ratios:
            flux[j] = flux[j] * theta[ri]
        lam = self.rest * (1.0 + self.z + theta[self._dz])
        centres = L.vac_to_air(lam) if self.medium == "air" else lam
        nsig = self.spec["gauss_nsigma"]
        if self.profile == PROFILE:
            return pixel_integrated_lines(wave, flux, theta[self._sigma_idx], centres, nsig, self.lsf)
        model = np.zeros(wave.shape)
        for f, sv, c in zip(flux, theta[self._sigma_idx], centres):
            sw = max(sv / L.C_KMS * c, 1e-6)
            lo = wave.searchsorted(c - nsig * sw, side="right")
            hi = wave.searchsorted(c + nsig * sw, side="left")
            x = (wave[lo:hi] - c) / sw
            model[lo:hi] += f / (sw * SQRT_2PI) * np.exp(-0.5 * x * x)
        return convolve_per_window(wave, model, centres, self.spec["lsf_half_width"],
                                   self.spec["lsf_padding"], self.lsf)

    def __call__(self, theta, wave):
        """(model, continuum) on ``wave``; both NaN outside the fitted windows."""
        wave = np.asarray(wave, dtype=float)
        if wave.ndim == 1 and wave.size > 1 and np.any(np.diff(wave) < 0):
            order = np.argsort(wave)
            model, cont = self(theta, wave[order])
            out_m, out_c = np.empty(wave.shape), np.empty(wave.shape)
            out_m[order], out_c[order] = model, cont
            return out_m, out_c
        cont = self.continuum(theta, wave)
        return cont + self.lines_only(theta, wave), cont


def pixel_edges(wave):
    """Pixel edges of an ascending grid: midpoints, the end pixels as wide as their neighbour."""
    wave = np.asarray(wave, dtype=float)
    if wave.size < 2:
        raise ValueError("need at least two wavelengths")
    mid = 0.5 * (wave[1:] + wave[:-1])
    return np.concatenate(([wave[0] - (mid[0] - wave[0])], mid, [wave[-1] + (wave[-1] - mid[-1])]))


def pixel_integrated_lines(wave, flux, sigma_v, centres, nsig=GAUSS_NSIGMA, lsf="muse_udf"):
    """Lines as LSF-broadened Gaussians integrated over each pixel of an ascending ``wave``.

    sigma_tot^2 = (sigma_v / c * centre)^2 + lsf_sigma(centre)^2; pixel i holds
    flux * [Phi((b_i - c) / sigma_tot) - Phi((a_i - c) / sigma_tot)] / (b_i - a_i), with
    a_i, b_i its edges (pixel_edges). Pixels beyond nsig sigma_tot of a line get none of it.
    """
    wave = np.asarray(wave, dtype=float)
    edges = pixel_edges(wave)
    width = edges[1:] - edges[:-1]
    model = np.zeros(wave.shape)
    centres = np.atleast_1d(np.asarray(centres, dtype=float))
    lsf_sig = np.atleast_1d(L.lsf_sigma(centres, lsf))
    for f, sv, c, sl in zip(np.atleast_1d(flux), np.atleast_1d(sigma_v), centres, lsf_sig):
        st = np.sqrt((sv / L.C_KMS * c) ** 2 + sl ** 2)
        lo = max(int(edges.searchsorted(c - nsig * st, side="right")) - 1, 0)
        hi = min(int(edges.searchsorted(c + nsig * st, side="left")), wave.size)
        if hi <= lo:
            continue
        cdf = ndtr((edges[lo:hi + 1] - c) / st)
        model[lo:hi] += f * (cdf[1:] - cdf[:-1]) / width[lo:hi]
    return model


def convolve_per_window(wave, model, centres, half_width=LSF_HALF_WIDTH, padding=LSF_PADDING,
                        lsf="muse_udf"):
    """Convolve ``model`` (on an ascending ``wave``) with the LSF around each centre.

    Port of models.py convolve_model_per_window / convolve_with_lsf: a Gaussian kernel of
    sigma lsf_sigma(centre) in pixels of the local grid (median step), 4-sigma wide, with
    'reflect' boundaries on the window padded by ``padding``; overlapping windows are
    averaged and pixels outside every window are left unconvolved.
    """
    total = np.zeros(model.shape)
    count = np.zeros(model.shape)
    centres = np.atleast_1d(np.asarray(centres, dtype=float))
    for c, lsf_sig in zip(centres, np.atleast_1d(L.lsf_sigma(centres, lsf))):
        lo = wave.searchsorted(c - half_width - padding, side="left")
        hi = wave.searchsorted(c + half_width + padding, side="right")
        if hi - lo < 3:
            continue
        w = wave[lo:hi]
        sigma_pix = lsf_sig / _median(w[1:] - w[:-1])
        k = int(np.ceil(4.0 * sigma_pix))
        x = np.arange(-k, k + 1)
        kernel = np.exp(-0.5 * (x / sigma_pix) ** 2)
        seg = model[lo:hi]
        n = seg.size
        if k < n:   # scipy.ndimage 'reflect' = half-sample symmetric extension
            seg = np.concatenate((seg[k - 1::-1], seg, seg[:n - k - 1:-1]))
        else:
            seg = np.pad(seg, k, mode="symmetric")
        conv = np.convolve(seg, kernel / kernel.sum(), mode="valid")
        c0 = w.searchsorted(c - half_width, side="left")
        c1 = w.searchsorted(c + half_width, side="right")
        total[lo + c0:lo + c1] += conv[c0:c1]
        count[lo + c0:lo + c1] += 1.0
    out = model.copy()
    used = count > 0
    out[used] = total[used] / count[used]
    return out


def _median(x):
    """np.median of a small 1-D array without its overhead."""
    n = x.size
    if n % 2:
        return np.partition(x, n // 2)[n // 2]
    p = np.partition(x, [n // 2 - 1, n // 2])
    return (p[n // 2 - 1] + p[n // 2]) / 2.0


def _spec_from_chain(chain):
    spec = chain["model_json"]
    return json.loads(str(spec.item() if hasattr(spec, "item") else spec))


def model_from_chain(chain):
    """LineModel of a loaded linefit/chain.npz (dict or NpzFile)."""
    return LineModel(_spec_from_chain(chain))


def evaluate(chain, wave, theta=None):
    """Rebuild the line-fit model on ``wave`` from linefit/chain.npz.

    Parameters
    ----------
    chain : dict or NpzFile
        The loaded chain.npz (``dict(np.load(path))``).
    wave : array
        Wavelengths [A] in the fitted spectrum's medium (``chain["medium"]``), ascending.
        With the pixel-integrated profile any sampling gives each pixel's mean flux density
        (a finer grid draws the continuous profile). The legacy profile (chains without
        ``profile``) applies the LSF numerically on this grid: uniform spacing only, and
        not flux-conserving for narrow lines.
    theta : None, (n_par,) or (m, n_par)
        Parameter vector(s) in the order of ``chain["labels"]``. None: the per-parameter
        posterior median of ``chain["samples"]``.

    Returns
    -------
    (model, continuum) : arrays shaped like ``wave`` (or (m, n_wave) for 2-D theta), in
        erg/s/cm^2/A. ``model`` is continuum + LSF-convolved lines. Both are NaN outside
        the fitted continuum windows.
    """
    lm = model_from_chain(chain)
    wave = np.asarray(wave, dtype=float)
    if theta is None:
        theta = np.median(np.asarray(chain["samples"], dtype=float), axis=0)
    theta = np.asarray(theta, dtype=float)
    if theta.ndim == 1:
        return lm(theta, wave)
    out = [lm(t, wave) for t in theta]
    return np.array([o[0] for o in out]), np.array([o[1] for o in out])
