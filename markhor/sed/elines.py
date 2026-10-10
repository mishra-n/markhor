"""Emission lines fitted inside bagpipes, simultaneously with the stellar SED.

bagpipes.lines_in_sed.enabled adds a ``lines`` component to the fit_instructions: Gaussian
emission lines with one shared velocity dispersion and redshift offset, added to the model
*after* bagpipes has built its stellar spectrum, both to the model spectrum (on the fitted
MUSE pixels) and to the model photometry (through every filter). bagpipes 1.3.5 is not
modified: ``LinePatch`` wraps ``model_galaxy.update`` at runtime, as
markhor.sed.fit.seeded_multinest wraps MultiNest. ``spectrum_full`` (and so UVJ, L_bol and
markhor.sed.absorption) stays the stellar model alone.

The ``lines`` component (plain values: bagpipes stores str(fit_instructions) in the .h5):
    sigma_v            (lo, hi) km/s, intrinsic; the MUSE LSF (lines.lsf_sigma) is added in
                       quadrature, so a line is one Gaussian integrated over each pixel, as
                       in linefit (markhor.linefit.model.pixel_integrated_lines)
    dz                 (lo, hi); line centres at rest x (1 + z + dz), vacuum, moved to
                       bagpipes' model frame (lines.vac_to_model)
    flux_<line>        (lo, hi) in FLUX_UNIT erg/s/cm2: one per sampled line. Uniform
                       priors for the lines on the fitted spectrum; a Gaussian prior (from
                       linefit) for a ``phot_only`` line, which no fitted pixel constrains
    ratio_<num>_<den>  (lo, hi): a density-sensitive doublet (lines.FREE_DOUBLETS),
                       F(num) = ratio x F(den)
    tie_<weak>         float: F(weak) = F(strong) / tie (lines.FIXED_DOUBLETS)
    spec_lines, phot_lines, ties
                       comma-separated names (str): the lines on the fitted spectrum, the
                       phot_only lines, and "weak:strong" pairs
The fluxes are on the photometric (calibrated) scale: bagpipes fits model / calib to the
uncalibrated spectrum and the photometry to the model itself.

The photometry gains F lam_c T(lam_c) / int lam T dlam per line per band (lam observed),
which is bagpipes' photon-weighted band average (filters/filter_set.py get_photometry) of
a delta function; the normalisation is computed on bagpipes' own grid, so the two agree.

Kept importable under Python 3.7 (the bagpipes environment); bagpipes is imported lazily.
"""

import contextlib
import sys
from collections import OrderedDict

import numpy as np
from scipy.special import ndtr

from markhor import lines as L

COMPONENT = "lines"
FLUX_UNIT = 1e-17           # erg/s/cm2 per unit of a flux_<line> parameter
NSIG = 5.0                  # a line reaches this many sigma_tot from its centre
LSF = "muse_udf"


# ---------------------------------------------------------------------------
# the component
# ---------------------------------------------------------------------------

def _names(value):
    return [s for s in str(value or "").split(",") if s]


def structure(comp):
    """(spec_lines, phot_lines, {weak: (strong, ratio)}, {num: (den, ratio key)}) of a
    ``lines`` component (the fit_instructions block or its model_components values)."""
    spec, phot = _names(comp.get("spec_lines")), _names(comp.get("phot_lines"))
    tied = OrderedDict()
    for pair in _names(comp.get("ties")):
        weak, strong = pair.split(":")
        tied[weak] = (strong, "tie_" + weak)
    ratios = OrderedDict()
    for key in comp:
        if key.startswith("ratio_") and not key.endswith(("_prior", "_mu", "_sigma")):
            for num, den, _ in L.FREE_DOUBLETS:
                if key == "ratio_{}_{}".format(num, den):
                    ratios[num] = (den, key)
    return spec, phot, tied, ratios


def line_fluxes(comp):
    """OrderedDict line -> flux [erg/s/cm2] for parameter values ``comp`` (scalars or
    per-sample arrays), in rest-wavelength order."""
    spec, phot, tied, ratios = structure(comp)
    out = OrderedDict()
    for name in sorted(spec + phot, key=L.rest_wavelength):
        if name in tied:
            strong, key = tied[name]
            out[name] = np.asarray(comp["flux_" + strong], dtype=float) * FLUX_UNIT / float(comp[key])
        elif name in ratios:
            den, key = ratios[name]
            out[name] = (np.asarray(comp["flux_" + den], dtype=float) * FLUX_UNIT
                         * np.asarray(comp[key], dtype=float))
        else:
            out[name] = np.asarray(comp["flux_" + name], dtype=float) * FLUX_UNIT
    return out


def centres_vac(names, z, dz):
    """Observed vacuum centres at z + dz (lines.observed_wavelength)."""
    return np.array([L.rest_wavelength(n) for n in names]) * (1.0 + float(z) + float(dz))


def _flux_stats(summary, name):
    p = summary["line_flux"][name]
    sigma = 0.5 * (float(p["p84"]) - float(p["p16"]))
    return float(p["p50"]), max(sigma, 1e-3 * abs(float(p["p50"])), 1e-22)


def plan(linefit_summary, wave_range, edge_margin=20.0):
    """(spec_lines, phot_lines): linefit's lines whose observed vacuum centre lies inside
    ``wave_range`` (shrunk by ``edge_margin``; all of them without a range) and the rest."""
    fitted = list(linefit_summary["lines"])
    z = float(linefit_summary["z"])
    if not wave_range:
        return sorted(fitted, key=L.rest_wavelength), []
    lo, hi = float(wave_range[0]) + edge_margin, float(wave_range[1]) - edge_margin
    spec, phot = [], []
    for n in sorted(fitted, key=L.rest_wavelength):
        (spec if lo <= L.observed_wavelength(n, z, "vacuum") <= hi else phot).append(n)
    return spec, phot


def instructions(linefit_summary, spec_lines, phot_lines, sigma_v_bounds, dz_bound,
                 nsigma=(5.0, 20.0), factor_hi=3.0, phot_only_frac=0.1):
    """The ``lines`` fit_instructions block (see the module docstring).

    Uniform flux priors from linefit's measurement F +- s (uncalibrated):
    [-nsigma[0] s, factor_hi max(F, 0) + nsigma[1] s], wide enough for any calibration
    factor the polynomial allows. A phot_only line gets a Gaussian prior of mean F and
    width s (+ phot_only_frac F in quadrature, for the unknown calibration), truncated
    the same way.
    """
    names = sorted(list(spec_lines) + list(phot_lines), key=L.rest_wavelength)
    phot_set = set(phot_lines)
    tied, ratios = OrderedDict(), OrderedDict()
    for strong, weak, ratio in L.FIXED_DOUBLETS:
        if strong in names and weak in names and ((strong in phot_set) == (weak in phot_set)):
            tied[weak] = (strong, float(ratio))
    for num, den, rb in L.FREE_DOUBLETS:
        if (num in names and den in names and num not in tied and den not in tied
                and (num in phot_set) == (den in phot_set)):
            ratios[num] = (den, (float(rb[0]), float(rb[1])))
    comp = OrderedDict()
    comp["spec_lines"] = ",".join(n for n in names if n not in phot_set)
    comp["phot_lines"] = ",".join(n for n in names if n in phot_set)
    comp["ties"] = ",".join("{}:{}".format(w, s) for w, (s, _) in tied.items())
    comp["sigma_v"] = (float(sigma_v_bounds[0]), float(sigma_v_bounds[1]))
    comp["dz"] = (-float(dz_bound), float(dz_bound))
    for weak, (strong, ratio) in tied.items():
        comp["tie_" + weak] = ratio
    for num, (den, rb) in ratios.items():
        comp["ratio_{}_{}".format(num, den)] = rb
    for n in names:
        if n in tied or n in ratios:
            continue
        f, s = _flux_stats(linefit_summary, n)
        if n in phot_set:
            s = float(np.hypot(s, phot_only_frac * f))
        lo = -float(nsigma[0]) * s
        hi = float(factor_hi) * max(f, 0.0) + float(nsigma[1]) * s
        key = "flux_" + n
        comp[key] = (lo / FLUX_UNIT, hi / FLUX_UNIT)
        if n in phot_set:
            comp[key + "_prior"] = "Gaussian"
            comp[key + "_prior_mu"] = f / FLUX_UNIT
            comp[key + "_prior_sigma"] = s / FLUX_UNIT
    return dict(comp)


# ---------------------------------------------------------------------------
# the model
# ---------------------------------------------------------------------------

def midpoint_edges(wave):
    """(lo, hi) pixel edges of an ascending grid: midpoints, end pixels as wide as their
    neighbour (markhor.linefit.model.pixel_edges)."""
    wave = np.asarray(wave, dtype=float)
    mid = 0.5 * (wave[1:] + wave[:-1])
    edges = np.concatenate(([wave[0] - (mid[0] - wave[0])], mid, [wave[-1] + (wave[-1] - mid[-1])]))
    return edges[:-1], edges[1:]


def profile(lo, hi, flux, centres, sigma_tot):
    """Gaussians of total ``flux`` integrated over pixels [lo, hi) and divided by their
    widths (flux density). ``lo``/``hi`` need not be contiguous (masked gaps)."""
    out = np.zeros(lo.shape)
    width = hi - lo
    for f, c, st in zip(np.atleast_1d(flux), np.atleast_1d(centres), np.atleast_1d(sigma_tot)):
        a = lo.searchsorted(c - NSIG * st, side="left") - 1
        b = hi.searchsorted(c + NSIG * st, side="right") + 1
        a, b = max(int(a), 0), min(int(b), lo.size)
        if b <= a:
            continue
        out[a:b] += f * (ndtr((hi[a:b] - c) / st) - ndtr((lo[a:b] - c) / st)) / width[a:b]
    return out


def sigma_tot(centres_vac_, sigma_v):
    """Gaussian sigma [A] of each line: intrinsic sigma_v and the MUSE LSF in quadrature."""
    c = np.asarray(centres_vac_, dtype=float)
    return np.sqrt((float(sigma_v) / L.C_KMS * c) ** 2 + np.asarray(L.lsf_sigma(c, LSF)) ** 2)


def band_weights(mg, centres_model, z):
    """(n_line, n_band): the f_lambda a unit line flux adds to each of bagpipes' bands."""
    fs = mg.filter_set
    zp1 = 1.0 + float(z)
    key = ("_markhor_band_norm", float(z))
    norm = getattr(mg, "_markhor_band_norm", None)
    if norm is None or norm[0] != key:
        redshifted = fs.wavelengths * zp1
        filters_z = np.zeros_like(fs.filt_array)
        for i in range(len(fs.filt_list)):
            filters_z[:, i] = np.interp(redshifted, fs.wavelengths, fs.filt_array[:, i], left=0, right=0)
        # get_photometry's norm is the rest-frame integral; x (1 + z)^2 gives int lam T dlam
        # in the observed frame.
        n_obs = np.sum(filters_z * np.expand_dims(fs.widths * fs.wavelengths, axis=1), axis=0) * zp1 ** 2
        norm = (key, n_obs)
        mg._markhor_band_norm = norm
    n_obs = norm[1]
    c = np.atleast_1d(np.asarray(centres_model, dtype=float))
    w = np.zeros((c.size, len(fs.filt_list)))
    for i, filt in enumerate(fs.filt_list):
        curve = fs.filt_dict[filt]
        w[:, i] = c * np.interp(c, curve[:, 0], curve[:, 1], left=0, right=0) / n_obs[i]
    return w


class LinePatch(object):
    """Context manager: bagpipes' model_galaxy.update adds the ``lines`` component.

    ``spectra``: [(model-frame wavelengths, lo edges, hi edges)] of spectra whose true
    pixel edges are known (the fitted, masked MUSE spectrum: its gaps would otherwise make
    the pixels next to them too wide); any other grid uses midpoint edges.
    """

    def __init__(self, spectra=()):
        self.spectra = [tuple(np.asarray(a, dtype=float) for a in s) for s in spectra]
        self._orig = None

    def edges(self, wave):
        wave = np.asarray(wave, dtype=float)
        for w, lo, hi in self.spectra:
            if w.shape == wave.shape and np.array_equal(w, wave):
                return lo, hi
        return midpoint_edges(wave)

    def __enter__(self):
        import bagpipes  # noqa: F401
        cls = sys.modules["bagpipes.models.model_galaxy"].model_galaxy
        if getattr(cls.update, "_markhor_lines", False):
            raise RuntimeError("LinePatch is already active")
        self._cls, self._orig = cls, cls.update
        orig, patch = self._orig, self

        def update(mg, model_components):
            orig(mg, model_components)
            comp = model_components.get(COMPONENT)
            if comp is not None:
                patch.add_lines(mg, comp, model_components["redshift"])

        update._markhor_lines = True
        cls.update = update
        return self

    def __exit__(self, *exc):
        self._cls.update = self._orig
        return False

    def add_lines(self, mg, comp, z):
        fluxes = line_fluxes(comp)
        names = list(fluxes)
        if not names:
            return
        f = np.array([float(fluxes[n]) for n in names])
        c_vac = centres_vac(names, z, comp["dz"])
        c_model = np.atleast_1d(L.vac_to_model(c_vac, z))
        if mg.spec_wavs is not None:
            if mg.spec_units != "ergscma":
                raise ValueError("lines_in_sed needs spec_units ergscma")
            cache = getattr(mg, "_markhor_edges", None)
            if cache is None or cache[0] is not mg.spec_wavs:
                cache = (mg.spec_wavs,) + tuple(self.edges(mg.spec_wavs))
                mg._markhor_edges = cache
            mg.spectrum[:, 1] += profile(cache[1], cache[2], f, c_model, sigma_tot(c_vac, comp["sigma_v"]))
        if mg.filt_list is not None:
            if mg.phot_units != "ergscma":
                raise ValueError("lines_in_sed needs phot_units ergscma")
            mg.photometry = mg.photometry + f.dot(band_weights(mg, c_model, z))


@contextlib.contextmanager
def maybe_patch(fit_instructions, spectra=()):
    """LinePatch when ``fit_instructions`` has a ``lines`` component, else nothing."""
    if COMPONENT in fit_instructions:
        with LinePatch(spectra) as p:
            yield p
    else:
        yield None


# ---------------------------------------------------------------------------
# posterior
# ---------------------------------------------------------------------------

def posterior_lines(fit, order):
    """Per-sample line fluxes from a bagpipes posterior, samples in ``order``.

    Returns OrderedDict: lines, flux (n, n_line) erg/s/cm2, spec (n_line,) bool (on the
    fitted spectrum, else phot_only), tied_to (n_line,) str, sigma_v, dz (n,).
    """
    comp = dict(fit.fit_instructions[COMPONENT])
    samples = fit.posterior.samples
    for key in list(comp):
        name = COMPONENT + ":" + key
        if name in samples:
            comp[key] = np.asarray(samples[name], dtype=float)[order]
    fluxes = line_fluxes(comp)
    spec, _, tied, ratios = structure(comp)
    names = list(fluxes)
    n = len(order)
    out = OrderedDict()
    out["lines"] = np.array(names)
    out["flux"] = np.column_stack([np.broadcast_to(fluxes[k], (n,)) for k in names]) if names else np.zeros((n, 0))
    out["spec"] = np.array([k in spec for k in names], dtype=bool)
    out["tied_to"] = np.array([tied[k][0] if k in tied else "" for k in names])
    out["ratio_to"] = np.array([ratios[k][0] if k in ratios else "" for k in names])
    out["sigma_v"] = np.broadcast_to(np.asarray(comp["sigma_v"], dtype=float), (n,)).copy()
    out["dz"] = np.broadcast_to(np.asarray(comp["dz"], dtype=float), (n,)).copy()
    out["flux_unit_param"] = np.float64(FLUX_UNIT)
    return out
