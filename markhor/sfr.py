"""Line star-formation rates, Calzetti (2000) dust corrections and the star-forming main sequence.

Conventions
-----------
* SFR from Halpha follows Kennicutt & Evans (2012, Kroupa IMF):
  log SFR = log L(Halpha) - log_c_halpha (cfg.sfr.log_c_halpha = 41.27).
  Any other Balmer line is scaled to Halpha through its intrinsic Case B ratio
  (markhor.lines.CASE_B), so Hbeta uses 41.27 - log10(2.86) = 40.814. The pre-markhor
  SFR_relation.py rounded this to 40.82.
* Attenuation follows the Calzetti et al. (2000) curve k(lambda) with R_V = 4.05, for stars
  and gas alike: A_lambda = k(lambda) A_V / R_V.
* Balmer decrement for two Balmer lines, one redder and one bluer:
  E(B-V) = 2.5 / (k_blue - k_red) * log10[(F_red / F_blue) / (F_red / F_blue)_CaseB].
* Percentile summaries are {"p16", "p50", "p84"} (docs/products.md).

The figure stage imports ``main_sequence(logm, z, relation) -> (logsfr, sigma)`` and
``MAIN_SEQUENCES``.
"""

from collections import OrderedDict

import numpy as np

from markhor.lines import CASE_B, rest_wavelength

R_V_CALZETTI = 4.05

# Balmer lines usable for an SFR or a decrement, in order of preference.
BALMER_PREFERENCE = ["Halpha", "Hbeta", "Hgamma", "Hdelta"]

# Boogaard et al. 2018, A&A 619, A27 (arXiv:1808.04900), Eq. (4) and Table 1:
#   log SFR = a log(M*/M0) + b + c log[(1 + z) / (1 + z0)],   M0 = 10^8.5 Msun, z0 = 0.55,
# with sigma the intrinsic scatter in log SFR, for a Chabrier (2003) IMF. Their SFRs come from
# dust-corrected Hbeta/Halpha (Kennicutt 1998 x 0.62).
#   boogaard2018          the paper's main result (Sect. 5.1, "we will refer primarily to the fit
#                         based on all the data, Eq. (11)"): full sample, bias-corrected.
#   boogaard2018_lowmass  Eq. (13): the log M* < 9.5 subsample, bias-corrected. The pre-markhor
#                         spectrometry/utils.py boogaard_ms used these numbers.
MAIN_SEQUENCES = OrderedDict([
    ("boogaard2018", {
        "a": 0.83, "b": -0.83, "c": 1.74, "logm0": 8.5, "z0": 0.55, "sigma": 0.44,
        "imf": "Chabrier (2003)",
        "reference": "Boogaard et al. 2018, A&A 619, A27, Eq. (11) / Table 1 "
                     "(full sample, bias-corrected)"}),
    ("boogaard2018_lowmass", {
        "a": 0.83, "b": -0.79, "c": 2.22, "logm0": 8.5, "z0": 0.55, "sigma": 0.47,
        "imf": "Chabrier (2003)",
        "reference": "Boogaard et al. 2018, A&A 619, A27, Eq. (13) / Table 1 "
                     "(log M* < 9.5, bias-corrected)"}),
])


# ---------------------------------------------------------------------------
# summaries
# ---------------------------------------------------------------------------

def pct(samples):
    """{"p16", "p50", "p84"} of the finite samples; None if there are none."""
    x = np.asarray(samples, dtype=float).ravel()
    x = x[np.isfinite(x)]
    if x.size == 0:
        return None
    p16, p50, p84 = np.percentile(x, [16, 50, 84])
    return {"p16": float(p16), "p50": float(p50), "p84": float(p84)}


def snr(samples):
    """Median over half the 16-84 percentile range (the ews.csv definition)."""
    p = pct(samples)
    if p is None:
        return float("nan")
    half = 0.5 * (p["p84"] - p["p16"])
    return p["p50"] / half if half > 0 else float("inf")


def sfr_upper_limit(flux, loglum, line, log_c_halpha, a_line, nsigma=3.0, dist=None):
    """Upper limit on log SFR from the draws of an undetected line.

    The flux limit is max(median, 0) + nsigma x half the 16-84 range of the flux draws (their
    sign included); the log L of that flux uses the distance factor of the draws (log L - log F,
    the same for every draw) -- or ``dist`` (log10 of the luminosity of a unit flux) when no draw
    is positive -- and the median line attenuation dereddens it.
    """
    flux = np.asarray(flux, dtype=float)
    p = pct(flux)
    width = 0.5 * (p["p84"] - p["p16"])
    f_lim = max(p["p50"], 0.0) + nsigma * width
    pos = (flux > 0) & np.isfinite(loglum)
    if not f_lim > 0 or not (pos.any() or dist is not None):
        raise ValueError("no positive flux draw to set the luminosity scale of {}".format(line))
    if pos.any():
        dist = float(np.median(loglum[pos] - np.log10(flux[pos])))
    logl_lim = np.log10(f_lim) + dist
    a_med = float(np.nanmedian(np.asarray(a_line, dtype=float)))
    logsfr_lim = float(log_sfr(np.array([logl_lim]), line, log_c_halpha, np.array([a_med]))[0])
    return {"nsigma": float(nsigma), "flux": float(f_lim), "loglum": float(logl_lim),
            "a_line": a_med, "logsfr": logsfr_lim}


def inflate(p, extra):
    """Widen both sides of a percentile summary by ``extra`` in quadrature."""
    if p is None:
        return None
    extra = float(extra or 0.0)
    lo = np.hypot(p["p50"] - p["p16"], extra)
    hi = np.hypot(p["p84"] - p["p50"], extra)
    return {"p16": p["p50"] - float(lo), "p50": p["p50"], "p84": p["p50"] + float(hi)}


def shift(p, offset):
    if p is None:
        return None
    return {k: v + float(offset) for k, v in p.items()}


def split_normal_draws(p, n, rng):
    """Draws from a two-piece normal with the given p16/p50/p84 (for summary-only inputs)."""
    u = rng.standard_normal(n)
    lo = p["p50"] - p["p16"]
    hi = p["p84"] - p["p50"]
    return p["p50"] + np.where(u < 0, u * lo, u * hi)


# ---------------------------------------------------------------------------
# dust
# ---------------------------------------------------------------------------

def calzetti_k(wave, r_v=R_V_CALZETTI):
    """Calzetti et al. (2000) Eq. (4): k(lambda) for ``wave`` in Angstrom (0.12-2.2 micron).

    bagpipes' own Calzetti curve has 2.695 instead of 2.659 in the blue branch, a 0.2 %
    difference in k(Hbeta).
    """
    lam = np.asarray(wave, dtype=float) / 1e4
    if np.any((lam < 0.12) | (lam > 2.2)):
        raise ValueError("Calzetti (2000) k(lambda) is defined for 1200-22000 A")
    blue = 2.659 * (-2.156 + 1.509 / lam - 0.198 / lam ** 2 + 0.011 / lam ** 3) + r_v
    red = 2.659 * (-1.857 + 1.040 / lam) + r_v
    out = np.where(lam < 0.63, blue, red)
    return out if out.ndim else float(out)


def line_attenuation(line, av, r_v=R_V_CALZETTI):
    """A(line) in mag for a V-band attenuation ``av`` (scalar or per sample)."""
    return calzetti_k(rest_wavelength(line), r_v) / r_v * np.asarray(av, dtype=float)


def case_b_ratio(red, blue):
    return CASE_B[red] / CASE_B[blue]


def ebv_from_decrement(flux_red, flux_blue, red, blue, r_v=R_V_CALZETTI):
    """Per-sample E(B-V) of the gas from two Balmer lines; nan where a flux is not positive.

    Returns (ebv, observed ratio F_red / F_blue).
    """
    if rest_wavelength(red) <= rest_wavelength(blue):
        red, blue = blue, red
        flux_red, flux_blue = flux_blue, flux_red
    f_red = np.asarray(flux_red, dtype=float)
    f_blue = np.asarray(flux_blue, dtype=float)
    k_red = calzetti_k(rest_wavelength(red), r_v)
    k_blue = calzetti_k(rest_wavelength(blue), r_v)
    good = (f_red > 0) & (f_blue > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(good, f_red / f_blue, np.nan)
        ebv = 2.5 / (k_blue - k_red) * np.log10(ratio / case_b_ratio(red, blue))
    return ebv, ratio


# ---------------------------------------------------------------------------
# recipe and decrement choice
# ---------------------------------------------------------------------------

RECIPE_ORDER = ("Halpha", "Hbeta", "Hgamma", "Hdelta")


def choose_recipe(lines, recipe="auto"):
    """The SFR line: the first fitted Balmer line of RECIPE_ORDER ('auto'), or the one requested.

    Hgamma and Hdelta are the fallback when Halpha is out of range and Hbeta was not fitted
    (e.g. on a sky line); every Balmer line goes through its Case B ratio to Halpha.
    """
    lines = list(lines)
    if recipe == "auto":
        for name in RECIPE_ORDER:
            if name in lines:
                return name
        raise ValueError("sfr.recipe auto needs a Balmer line ({}) among the lines {}".format(
            ", ".join(RECIPE_ORDER), lines))
    name = {n.lower(): n for n in RECIPE_ORDER}.get(str(recipe).lower())
    if name is None:
        raise ValueError("sfr.recipe must be auto, halpha, hbeta, hgamma or hdelta (got {!r})".format(recipe))
    if name not in lines:
        raise ValueError("sfr.recipe {} but {} is not among the lines {}".format(
            recipe, name, lines))
    return name


def decrement_candidates(line, lines, tied_to=None):
    """Second Balmer lines for a decrement with ``line``, in order of preference.

    A line tied to another one by a fixed ratio carries no independent information and is
    skipped.
    """
    tied_to = tied_to or {}
    return [name for name in BALMER_PREFERENCE
            if name != line and name in lines and not tied_to.get(name)]


def log_c_line(line, log_c_halpha):
    """log10 of the L -> SFR constant of a Balmer line, scaled from Halpha by Case B."""
    return float(log_c_halpha) - float(np.log10(CASE_B["Halpha"] / CASE_B[line]))


def log_sfr(loglum, line, log_c_halpha, a_line=0.0):
    """log SFR from log L(line) [erg/s], corrected by ``a_line`` mag of attenuation."""
    return np.asarray(loglum, dtype=float) + 0.4 * np.asarray(a_line, dtype=float) \
        - log_c_line(line, log_c_halpha)


# ---------------------------------------------------------------------------
# main sequence
# ---------------------------------------------------------------------------

def main_sequence_params(relation="boogaard2018"):
    try:
        return MAIN_SEQUENCES[relation]
    except KeyError:
        raise KeyError("unknown main sequence '{}' (known: {})".format(
            relation, ", ".join(MAIN_SEQUENCES)))


def main_sequence(logm, z, relation="boogaard2018"):
    """(log SFR [Msun/yr], intrinsic scatter [dex]) of the main sequence at log M*, z."""
    p = main_sequence_params(relation)
    logm = np.asarray(logm, dtype=float)
    logsfr = (p["a"] * (logm - p["logm0"]) + p["b"]
              + p["c"] * np.log10((1.0 + np.asarray(z, dtype=float)) / (1.0 + p["z0"])))
    return (logsfr if logsfr.ndim else float(logsfr)), float(p["sigma"])
