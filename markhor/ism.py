"""Gas-phase metallicity and ionization class from emission-line flux draws.

Pure numpy (no scipy, no matplotlib). The ism stage (markhor/stages/ism.py) reads the
products, calls ``analyse`` and draws the diagnostics.

Draws
-----
Everything works on the rows of calib_lines/line_posteriors.npz (calibrated line-flux
draws), paired row by row with the sfr stage's per-draw gas attenuation (sfr_draws.npz
``av_gas``). Each draw is dust-corrected with markhor.sfr.line_attenuation (Calzetti et al.
2000, R_V = 4.05); every index, metallicity sample and class is one value per draw.

Species
-------
A *species* is a fitted line (markhor.lines names) or a composite (COMPOSITES):

    OII_3727+3729    [OII] 3727 + 3729      (both members must be fitted)
    SII_6718+6732    [SII] 6718 + 6732      (both members must be fitted)
    OIII_4960+5008   [OIII] 4960 + 5008

A member of a fixed-ratio doublet (markhor.lines.FIXED_DOUBLETS) that was not fitted is
added from its partner through the atomic ratio, so [OIII] 4960 + 5008 needs only one of
them, and an unfitted [OIII] 5008 or [NII] 6585 is derived from 4960 / 6549. A member tied
to its partner in the line fit (chain.npz tied_json) is already expanded in
line_posteriors.npz, so the tied column is simply summed: [OIII]tot = 5008 x (1 + 1/2.98).

Detections and limits: the S/N of a species is the median over half the 16-84 range of
its observed (calibrated, not dust-corrected) draws, the ews.csv definition. Below
``min_snr`` the species is an upper limit, F_lim = limit_nsigma x half the 16-84 range of
the same draws; the limit is dust-corrected per draw (at the mean member wavelength) like
a detection.

Stellar Balmer absorption (``absorption``): flux draws added to the observed Balmer lines
before the dust correction; the stage builds them as EW_abs x continuum (see there). S/N
and limits are always those of the measured emission.

Indices (INDICES, log10)
------------------------
    N2    [NII]6585 / Ha             S2    [SII]6718+6732 / Ha
    R3    [OIII]5008 / Hb            R2    [OII]3727+3729 / Hb
    R23   ([OII] + [OIII]4960+5008) / Hb
    O32   [OIII]5008 / [OII]         (Curti's O3O2)
    O3N2  R3 - N2                    O3S2  R3 - S2
    RS32  log(10^R3 + 10^S2)         Ne3O2 [NeIII]3869 / [OII]
    O1    [OI]6302 / Ha              (the [OI]-BPT abscissa)
    N2O2  [NII]6585 / [OII]          N2S2  [NII]6585 / [SII]
                                     (N/O tracers, Perez-Montero & Contini 2009; not used for O/H)

An index containing limit species is an *upper* limit when every limit enters a numerator,
a *lower* limit when every limit enters a denominator, and *unconstrained* (not used)
otherwise. Its per-draw value is then the index with each limit species at its limit.

Metallicity (Curti et al. 2020, MNRAS 491, 944, Table 2)
--------------------------------------------------------
log R = sum_n c_n x^n with x = 12 + log(O/H) - 8.69 (CURTI2020). For each draw,

    chi2(x) = sum_measured ((log R_i - log R_cal,i(x)) / s_i)^2
              - 2 sum_upper ln Phi((log R_lim,i - log R_cal,i(x)) / s_i)
              - 2 sum_lower ln Phi((log R_cal,i(x) - log R_lim,i) / s_i)

on the grid ``ism.metallicity.grid``, where s_i is the calibration's Table 2 RMS: its
scatter in log R at fixed O/H, the sigma_R,cal of Curti's own chi2 (their Sect. 2.3). The
measurement error enters through the draws, so each draw's posterior exp(-chi2/2) x prior
carries only the calibration scatter, and one 12 + log(O/H) is drawn from it by inverse
CDF (piecewise constant over the grid cells). The mixture of the per-draw posteriors
gives the branches: its peaks, merged when the dip between them is shallower than
BRANCH_MIN_DEPTH, weighted by the mixture mass in each basin. ``bimodal`` is set when a
second branch holds at least ``bimodal_min_weight``.

``indices: auto`` uses {R2, R3, N2, S2} that are available and constrained: independent
line ratios, so no line is counted twice (O3N2 = R3 - N2 would double-count R3 and N2).
Every Curti diagnostic is calibrated on 7.6 <= 12 + log(O/H) <= 8.9 (Sect. 2.3); outside it
the polynomials are extrapolations. Curti et al. also drop R3 when log R3 > 0.5 and R2 when
log R2 > 0.45 (near their plateaus); ``analyse`` keeps them and flags it.

Reference values (Pettini & Pagel 2004): N2 -> 8.90 + 0.57 N2 (-2.5 < N2 < -0.3, 0.18 dex)
and O3N2 -> 8.73 - 0.32 O3N2 (O3N2 < 1.9, 0.14 dex).

Classification (DIAGRAMS; class fractions over the draws)
---------------------------------------------------------
    nii_bpt  N2 vs R3: Kauffmann et al. 2003 (SF), Kewley et al. 2001 (maximum starburst),
             Schawinski et al. 2007 (Seyfert / LINER)       -> SF, Composite, Seyfert, LINER
    sii_bpt  S2 vs R3: Kewley et al. 2001, 2006              -> SF, Seyfert, LINER
    oi_bpt   O1 vs R3: Kewley et al. 2001, 2006              -> SF, Seyfert, LINER
    mex      log M* vs R3: Juneau et al. 2014                -> SF, Composite, AGN
    blue     R2 vs R3: Lamareille 2010                       -> SF, Seyfert2, LINER

``mex_*`` and ``blue_*`` are the pre-markhor spectrometry/agn_diagnostics.py functions,
vectorized; ``classify_mex`` / ``classify_blue`` return exactly what its per-point
classifiers do. Lamareille (2010) defined the blue diagram with equivalent-width ratios;
here, as in the pre-markhor analysis, it takes (dust-corrected) flux ratios, and only the
SF / AGN and Seyfert 2 / LINER lines are used (not the SF/Sy2 and SF/LINER mixing zones).

A limit axis is classified at its limit and 1 dex beyond it (lower for an upper limit):
where the classes agree the draw gets that class and the diagram the ``limit`` flag,
otherwise the draw is ``ambiguous``.
"""

from collections import OrderedDict

import numpy as np

from markhor.lines import FIXED_DOUBLETS, LINES, rest_wavelength
from markhor.sfr import R_V_CALZETTI, calzetti_k, line_attenuation, pct, snr

ZSUN_OH12 = 8.69            # Curti et al. 2020: x = 12 + log(O/H) - 8.69 (Allende Prieto+01)

# ---------------------------------------------------------------------------
# species, indices
# ---------------------------------------------------------------------------

COMPOSITES = OrderedDict([
    ("OII_3727+3729", ("OII_3727", "OII_3729")),
    ("SII_6718+6732", ("SII_6718", "SII_6732")),
    ("OIII_4960+5008", ("OIII_4960", "OIII_5008")),
])
OII, SII, OIII_TOT = list(COMPOSITES)

# member -> (partner, factor): member flux = partner flux x factor
_RATIO_PARTNER = {}
for _strong, _weak, _ratio in FIXED_DOUBLETS:
    _RATIO_PARTNER[_weak] = (_strong, 1.0 / _ratio)
    _RATIO_PARTNER[_strong] = (_weak, float(_ratio))

# name -> (terms, definition). log10 of the sum over terms of prod species^power.
INDICES = OrderedDict([
    ("N2", ([{"NII_6585": 1, "Halpha": -1}], "[NII]6585/Ha")),
    ("S2", ([{SII: 1, "Halpha": -1}], "[SII]6718+6732/Ha")),
    ("R3", ([{"OIII_5008": 1, "Hbeta": -1}], "[OIII]5008/Hb")),
    ("R2", ([{OII: 1, "Hbeta": -1}], "[OII]3727+3729/Hb")),
    ("R23", ([{OII: 1, "Hbeta": -1}, {OIII_TOT: 1, "Hbeta": -1}],
             "([OII]3727+3729 + [OIII]4960+5008)/Hb")),
    ("O32", ([{"OIII_5008": 1, OII: -1}], "[OIII]5008/[OII]3727+3729")),
    ("O3N2", ([{"OIII_5008": 1, "Hbeta": -1, "NII_6585": -1, "Halpha": 1}], "R3/N2")),
    ("O3S2", ([{"OIII_5008": 1, "Hbeta": -1, SII: -1, "Halpha": 1}], "R3/S2")),
    ("RS32", ([{"OIII_5008": 1, "Hbeta": -1}, {SII: 1, "Halpha": -1}], "R3 + S2 (linear)")),
    ("Ne3O2", ([{"NeIII_3869": 1, OII: -1}], "[NeIII]3869/[OII]3727+3729")),
    ("O1", ([{"OI_6302": 1, "Halpha": -1}], "[OI]6302/Ha")),
    ("N2O2", ([{"NII_6585": 1, OII: -1}], "[NII]6585/[OII]3727+3729")),
    ("N2S2", ([{"NII_6585": 1, SII: -1}], "[NII]6585/[SII]6718+6732")),
])

# ---------------------------------------------------------------------------
# Curti et al. 2020, MNRAS 491, 944 (arXiv:1910.00597), Table 2, transcribed from the
# accepted manuscript's LaTeX source (tab:cal_coeff):
#   coef   c0..cN of log R = sum c_n x^n, x = 12 + log(O/H) - 8.69
#   rms    RMS of the fit: scatter in log R at fixed O/H (the chi2 sigma used here)
#   sigma  scatter along 12 + log(O/H) at fixed log R (recorded, not used in the chi2)
# O32 is Curti's O3O2. The source also has an older, commented-out copy of the table
# (O3S2 c4 = 0.331) and a commented-out per-diagnostic range column; neither was published
# and neither is used. The published text gives 7.6-8.9 for every diagnostic.
# ---------------------------------------------------------------------------
CURTI2020 = OrderedDict([
    ("R2", {"coef": (0.435, -1.362, -5.655, -4.851, -0.478, 0.736), "rms": 0.11, "sigma": 0.10}),
    ("R3", {"coef": (-0.277, -3.549, -3.593, -0.981), "rms": 0.09, "sigma": 0.07}),
    ("O32", {"coef": (-0.691, -2.944, -1.308), "rms": 0.15, "sigma": 0.14}),
    ("R23", {"coef": (0.527, -1.569, -1.652, -0.421), "rms": 0.06, "sigma": 0.12}),
    ("N2", {"coef": (-0.489, 1.513, -2.554, -5.293, -2.867), "rms": 0.16, "sigma": 0.10}),
    ("O3N2", {"coef": (0.281, -4.765, -2.268), "rms": 0.21, "sigma": 0.09}),
    ("S2", {"coef": (-0.442, -0.360, -6.271, -8.339, -3.559), "rms": 0.11, "sigma": 0.06}),
    ("RS32", {"coef": (-0.054, -2.546, -1.970, 0.082, 0.222), "rms": 0.07, "sigma": 0.08}),
    ("O3S2", {"coef": (0.191, -4.292, -2.538, 0.053, 0.332), "rms": 0.17, "sigma": 0.11}),
])
CURTI2020_RANGE = (7.6, 8.9)
CURTI2020_REFERENCE = "Curti et al. 2020, MNRAS 491, 944 (arXiv:1910.00597), Table 2"
# Curti et al. 2020 Sect. 2.3: R3 and R2 are not used near their plateaus.
CURTI2020_PLATEAU = {"R3": 0.5, "R2": 0.45}

AUTO_INDICES = ("R2", "R3", "N2", "S2")
BRANCH_MIN_DEPTH = 0.2      # a dip must fall 20% below the lower peak to separate branches
BRANCH_MIN_WEIGHT = 0.01    # lighter branches are merged into their neighbour

# Pettini & Pagel 2004, MNRAS 348, L59: 12 + log(O/H) = a + b x
PP04 = OrderedDict([
    ("n2", {"index": "N2", "a": 8.90, "b": 0.57, "range": (-2.5, -0.3), "sigma": 0.18}),
    ("o3n2", {"index": "O3N2", "a": 8.73, "b": -0.32, "range": (None, 1.9), "sigma": 0.14}),
])
PP04_REFERENCE = "Pettini & Pagel 2004, MNRAS 348, L59"


def curti_log_ratio(index, oh12):
    """log R of a Curti et al. (2020) calibration at 12 + log(O/H) = ``oh12``."""
    try:
        coef = CURTI2020[index]["coef"]
    except KeyError:
        raise KeyError("no Curti et al. 2020 calibration for '{}' (have {})".format(
            index, ", ".join(CURTI2020)))
    x = np.asarray(oh12, dtype=float) - ZSUN_OH12
    return np.polynomial.polynomial.polyval(x, coef)


def pp04_n2(n2):
    p = PP04["n2"]
    return p["a"] + p["b"] * np.asarray(n2, dtype=float)


def pp04_o3n2(o3n2):
    p = PP04["o3n2"]
    return p["a"] + p["b"] * np.asarray(o3n2, dtype=float)


# ---------------------------------------------------------------------------
# log Phi without scipy
# ---------------------------------------------------------------------------

# Numerical Recipes erfcc (Chebyshev fit): fractional error < 1.2e-7 for every argument.
_ERFC_COEF = (-1.26551223, 1.00002368, 0.37409196, 0.09678418, -0.18628806, 0.27886807,
              -1.13520398, 1.48851587, -0.82215223, 0.17087277)


def _log_erfc_nonneg(u):
    """ln erfc(u) for u >= 0, without underflow for large u."""
    t = 1.0 / (1.0 + 0.5 * u)
    poly = np.zeros_like(t)
    for c in _ERFC_COEF[:0:-1]:
        poly = (poly + c) * t
    return np.log(t) - u * u + _ERFC_COEF[0] + poly


def log_ndtr(z):
    """ln Phi(z) of the standard normal CDF, stable in both tails (nan stays nan)."""
    z = np.asarray(z, dtype=float)
    u = -z / np.sqrt(2.0)
    out = np.full(z.shape, np.nan)
    lo = u >= 0                       # z <= 0: Phi = erfc(u) / 2
    hi = u < 0                        # z > 0:  Phi = 1 - erfc(-u) / 2
    out[lo] = np.log(0.5) + _log_erfc_nonneg(u[lo])
    out[hi] = np.log1p(-0.5 * np.exp(_log_erfc_nonneg(-u[hi])))
    return out if out.ndim else float(out)


# ---------------------------------------------------------------------------
# species
# ---------------------------------------------------------------------------

class Species(object):
    """One fitted line or composite.

    obs       (n,) observed calibrated flux draws (emission only)
    corr      (n,) + stellar absorption (Balmer), dust-corrected per draw
    snr       median / half the 16-84 range of ``obs``
    detected  snr >= min_snr
    f_lim     limit_nsigma x half the 16-84 range of ``obs`` (None if detected)
    lim_corr  (n,) (f_lim + absorption) dust-corrected per draw (None if detected)
    """

    def __init__(self, name, members, obs, corr, snr_value, detected, f_lim=None,
                 lim_corr=None, notes=()):
        self.name = name
        self.members = list(members)
        self.obs = obs
        self.corr = corr
        self.snr = snr_value
        self.detected = detected
        self.f_lim = f_lim
        self.lim_corr = lim_corr
        self.notes = list(notes)

    def draws(self):
        """What an index uses: corrected draws if detected, else the corrected limit."""
        return self.corr if self.detected else self.lim_corr

    def record(self, nsigma):
        out = OrderedDict()
        out["members"] = self.members
        out["snr"] = _finite_or_none(self.snr)
        out["detected"] = bool(self.detected)
        out["flux_obs"] = pct(self.obs)
        out["flux_corr"] = pct(self.corr)
        out["limit"] = None if self.detected else OrderedDict([
            ("nsigma", float(nsigma)), ("flux_obs", float(self.f_lim)),
            ("flux_corr", pct(self.lim_corr))])
        if self.notes:
            out["notes"] = self.notes
        return out


def _finite_or_none(v):
    v = float(v)
    return v if np.isfinite(v) else None


def _member_draws(lines, flux, member):
    """(observed draws, note) of one member line: its own column, else its fixed-ratio
    partner's column times the atomic ratio, else (None, None)."""
    if member in lines:
        return flux[:, lines.index(member)], None
    partner = _RATIO_PARTNER.get(member)
    if partner is not None and partner[0] in lines:
        return (flux[:, lines.index(partner[0])] * partner[1],
                "{} = {} x {:.4g} (fixed ratio)".format(member, partner[0], partner[1]))
    return None, None


def _dust_factor(wave_rest, av):
    """10^(0.4 A_lambda) for the Calzetti curve at a rest wavelength (per draw)."""
    return 10.0 ** (0.4 * calzetti_k(wave_rest) / R_V_CALZETTI * av)


def make_species(name, members, lines, flux, av, absorption=None, min_snr=3.0,
                 limit_nsigma=3.0):
    """Species ``name`` summed over ``members``; None if a member is unavailable."""
    absorption = absorption or {}
    obs_parts, notes = [], []
    for m in members:
        d, note = _member_draws(lines, flux, m)
        if d is None:
            return None
        obs_parts.append(np.asarray(d, dtype=float))
        if note:
            notes.append(note)
    obs = np.sum(obs_parts, axis=0)
    p = pct(obs)
    if p is None:
        return None
    s = snr(obs)
    detected = bool(p["p50"] > 0 and s >= min_snr)        # inf (noise-free) passes, nan fails
    abs_parts = [np.broadcast_to(np.asarray(absorption.get(m, 0.0), dtype=float), obs.shape)
                 for m in members]
    for m, a in zip(members, abs_parts):
        if np.any(a != 0):
            notes.append("{}: stellar absorption added back (median {:.3g})".format(
                m, float(np.median(a))))
    with np.errstate(invalid="ignore", over="ignore"):
        corr = np.sum([(o + a) * 10.0 ** (0.4 * line_attenuation(m, av))
                       for m, o, a in zip(members, obs_parts, abs_parts)], axis=0)
    f_lim = lim_corr = None
    if not detected:
        f_lim = float(limit_nsigma) * 0.5 * (p["p84"] - p["p16"])
        if not f_lim > 0:
            return None
        lam = float(np.mean([rest_wavelength(m) for m in members]))
        with np.errstate(invalid="ignore", over="ignore"):
            lim_corr = (f_lim + np.sum(abs_parts, axis=0)) * _dust_factor(lam, av)
        lim_corr = np.array(np.broadcast_to(lim_corr, obs.shape), dtype=float)
    return Species(name, members, obs, corr, s, detected, f_lim, lim_corr, notes)


def build_species(lines, flux, av=None, absorption=None, min_snr=3.0, limit_nsigma=3.0):
    """OrderedDict of every available Species: the fitted lines (plus a strong fixed-ratio
    member derived from its fitted partner), then the composites.

    ``flux`` is (n, n_line) in ``lines`` order; ``av`` the per-draw A_V,gas (None: no dust
    correction); ``absorption`` {line: (n,) flux added to that line before the dust
    correction}.
    """
    lines = [str(x) for x in lines]
    flux = np.atleast_2d(np.asarray(flux, dtype=float))
    if flux.shape[1] != len(lines):
        raise ValueError("flux has {} columns for {} lines".format(flux.shape[1], len(lines)))
    n = flux.shape[0]
    av = np.zeros(n) if av is None else np.broadcast_to(np.asarray(av, dtype=float), (n,))
    kw = dict(lines=lines, flux=flux, av=av, absorption=absorption, min_snr=min_snr,
              limit_nsigma=limit_nsigma)
    singles = [x for x in lines if x in LINES]
    for strong, weak, _ in FIXED_DOUBLETS:
        if strong not in lines and weak in lines:
            singles.append(strong)
    out = OrderedDict()
    for name in sorted(singles, key=rest_wavelength):
        sp = make_species(name, [name], **kw)
        if sp is not None:
            out[name] = sp
    for name, members in COMPOSITES.items():
        sp = make_species(name, members, **kw)
        if sp is not None:
            out[name] = sp
    return out


# ---------------------------------------------------------------------------
# indices
# ---------------------------------------------------------------------------

def index_species(name):
    terms = INDICES[name][0]
    seen = []
    for t in terms:
        for s in t:
            if s not in seen:
                seen.append(s)
    return seen


def compute_index(name, species):
    """dict(kind, values (n,) or None, species, limits, reason) of one index.

    kind: measured | upper | lower | unconstrained | unavailable.
    """
    if name not in INDICES:
        raise KeyError("unknown index '{}' (have {})".format(name, ", ".join(INDICES)))
    terms, definition = INDICES[name]
    used = index_species(name)
    out = {"name": name, "definition": definition, "species": used, "limits": [],
           "values": None, "reason": None}
    missing = [s for s in used if s not in species]
    if missing:
        out["kind"] = "unavailable"
        out["reason"] = "needs {}, not fitted".format(", ".join(missing))
        return out
    limits = [s for s in used if not species[s].detected]
    out["limits"] = limits
    signs = set()
    for t in terms:
        for s, power in t.items():
            if s in limits:
                signs.add(1 if power > 0 else -1)
    if not signs:
        kind = "measured"
    elif signs == {1}:
        kind = "upper"
    elif signs == {-1}:
        kind = "lower"
    else:
        out["kind"] = "unconstrained"
        out["reason"] = "limits in both numerator and denominator ({})".format(", ".join(limits))
        return out
    total = 0.0
    good = True
    for t in terms:
        prod = 1.0
        for s, power in t.items():
            f = species[s].draws()
            good = good & np.isfinite(f) & (f > 0)
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                prod = prod * np.where(f > 0, f, np.nan) ** power
        total = total + prod
    with np.errstate(divide="ignore", invalid="ignore"):
        values = np.where(good, np.log10(np.where(good, total, 1.0)), np.nan)
    out["kind"] = kind
    out["values"] = values
    return out


def compute_indices(species, names=None):
    return OrderedDict((n, compute_index(n, species)) for n in (names or INDICES))


# |sum of power x k(lambda)| below this (Calzetti k; 0.5 = 0.05 dex at A_V = 1) counts as
# dust-insensitive (R3, N2, S2, Ne3O2); above it an index without a dust correction is
# one-sided.
DUST_SENSITIVITY_MIN = 0.5


def _species_wave(name):
    members = COMPOSITES.get(name, (name,))
    return float(np.mean([rest_wavelength(m) for m in members]))


def dust_sensitivity(name):
    """Per term of an index: D = sum over species of power x k(lambda) (Calzetti).

    The observed log index is the true one minus 0.4 E(B-V) D, so D > 0 means dust lowers the
    index (R2: [OII] is bluer than Hbeta) and D < 0 raises it (O32).
    """
    return [float(sum(p * calzetti_k(_species_wave(s)) for s, p in t.items()))
            for t in INDICES[name][0]]


def censor_for_unknown_dust(ixs, min_d=DUST_SENSITIVITY_MIN):
    """Indices measured without a dust correction, made one-sided where dust matters.

    A dust-sensitive index (any term |D| > min_d, see dust_sensitivity) becomes a lower limit
    when dust can only have lowered it (every term D > -min_d), an upper limit when it can only
    have raised it, and unconstrained otherwise or when it already is a limit the other way.
    Dust-insensitive indices are unchanged.
    """
    out = OrderedDict()
    for name, ix in ixs.items():
        ix = dict(ix)
        out[name] = ix
        if ix["kind"] in ("unavailable", "unconstrained"):
            continue
        d = dust_sensitivity(name)
        if all(abs(v) <= min_d for v in d):
            continue
        if all(v > -min_d for v in d):
            sense = "lower"
        elif all(v < min_d for v in d):
            sense = "upper"
        else:
            sense = None
        ix["dust"] = "uncorrected (no dust correction); D = {}".format(
            ", ".join("{:+.2f}".format(v) for v in d))
        if sense is None or ix["kind"] not in ("measured", sense):
            ix["kind"] = "unconstrained"
            ix["values"] = None
            ix["reason"] = ("no dust correction: dust-sensitive index ({}) {}".format(
                ix["dust"], "with mixed sense" if sense is None else
                "already a limit the other way"))
        else:
            ix["kind"] = sense
    return out


def index_record(ix):
    out = OrderedDict()
    out["kind"] = ix["kind"]
    out["pct"] = pct(ix["values"]) if ix["values"] is not None else None
    out["lines"] = ix["species"]
    out["limits"] = ix["limits"]
    out["definition"] = ix["definition"]
    if ix["values"] is not None:
        out["frac_finite"] = float(np.mean(np.isfinite(ix["values"])))
    if ix.get("reason"):
        out["reason"] = ix["reason"]
    if ix.get("dust"):
        out["dust"] = ix["dust"]
    return out


# ---------------------------------------------------------------------------
# metallicity
# ---------------------------------------------------------------------------

def metallicity_grid(spec):
    """(lo, hi, step) -> grid of 12 + log(O/H) values, both ends included."""
    lo, hi, step = (float(v) for v in spec)
    if not (hi > lo and step > 0):
        raise ValueError("ism.metallicity.grid must be [lo, hi, step] with hi > lo, step > 0")
    n = int(round((hi - lo) / step)) + 1
    return lo + step * np.arange(n)


def chi2_terms(term_list, grid):
    """(chi2 (n, g), number of finite terms per draw (n,)).

    ``term_list``: [(index, values (n,), kind)] with kind measured | upper | lower.
    """
    chi2 = None
    count = None
    for name, values, kind in term_list:
        model = curti_log_ratio(name, grid)[None, :]
        s = CURTI2020[name]["rms"]
        v = np.asarray(values, dtype=float)[:, None]
        ok = np.isfinite(v)
        d = (np.where(ok, v, 0.0) - model) / s
        if kind == "measured":
            c = d * d
        elif kind == "upper":
            c = -2.0 * log_ndtr(d)
        elif kind == "lower":
            c = -2.0 * log_ndtr(-d)
        else:
            raise ValueError("term kind must be measured, upper or lower (got {!r})".format(kind))
        c = np.where(ok, c, 0.0)
        chi2 = c if chi2 is None else chi2 + c
        count = ok[:, 0].astype(int) if count is None else count + ok[:, 0]
    return chi2, count


def posterior_draws(term_list, grid, u, prior=None, chunk=2000):
    """Sample one 12 + log(O/H) per draw by inverse CDF of exp(-chi2/2) x prior.

    ``u`` (n,) uniforms in [0, 1). Returns (samples (n,), mixture (g,), chi2_min (n,),
    n_terms (n,)): the mixture is the mean of the normalized per-draw posteriors over the
    draws with at least one finite term (it sums to 1 over the grid cells). Draws without
    a finite term get nan.
    """
    grid = np.asarray(grid, dtype=float)
    step = grid[1] - grid[0]
    n = len(u)
    samples = np.full(n, np.nan)
    chi2_min = np.full(n, np.nan)
    n_terms = np.zeros(n, dtype=int)
    mixture = np.zeros(grid.size)
    n_valid = 0
    logprior = 0.0 if prior is None else np.log(np.asarray(prior, dtype=float))[None, :]
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        part = [(nm, np.asarray(v)[a:b], k) for nm, v, k in term_list]
        chi2, count = chi2_terms(part, grid)
        n_terms[a:b] = count
        valid = count > 0
        if not valid.any():
            continue
        lnp = -0.5 * chi2[valid] + logprior
        lnp_max = lnp.max(axis=1, keepdims=True)
        p = np.exp(lnp - lnp_max)
        p /= p.sum(axis=1, keepdims=True)
        mixture += p.sum(axis=0)
        n_valid += int(valid.sum())
        cdf = np.cumsum(p, axis=1)
        uu = np.asarray(u[a:b], dtype=float)[valid]
        k = np.minimum((cdf < uu[:, None]).sum(axis=1), grid.size - 1)
        rows = np.arange(k.size)
        below = np.where(k > 0, cdf[rows, np.maximum(k - 1, 0)], 0.0)
        frac = np.clip((uu - below) / np.where(p[rows, k] > 0, p[rows, k], 1.0), 0.0, 1.0)
        x = grid[k] - 0.5 * step + frac * step
        idx = np.arange(a, b)[valid]
        samples[idx] = np.clip(x, grid[0], grid[-1])
        chi2_min[idx] = chi2[valid].min(axis=1)
    if n_valid:
        mixture /= n_valid
    return samples, mixture, chi2_min, n_terms


def find_branches(grid, mixture, min_depth=BRANCH_MIN_DEPTH, min_weight=BRANCH_MIN_WEIGHT):
    """Peaks of the mixture posterior with the mass of their basins.

    Local maxima are merged with a neighbour when the dip between them stays above
    (1 - min_depth) x the lower peak, or when their basin holds less than ``min_weight``.
    Returns [{"oh12": peak, "weight", "range": [lo, hi], "i_peak", "i_lo", "i_hi"}] in grid
    order (basin edges in grid indices, inclusive).
    """
    grid = np.asarray(grid, dtype=float)
    m = np.asarray(mixture, dtype=float)
    if m.size == 0 or not np.any(m > 0):
        return []
    g = m.size
    peaks = []
    for i in range(g):
        left = m[i - 1] if i > 0 else -np.inf
        right = m[i + 1] if i < g - 1 else -np.inf
        if m[i] > left and m[i] >= right and m[i] > 0:
            peaks.append(i)
    if not peaks:
        peaks = [int(np.argmax(m))]

    def valleys(pk):
        return [pk[j] + int(np.argmin(m[pk[j]:pk[j + 1] + 1])) for j in range(len(pk) - 1)]

    def basins(pk):
        v = valleys(pk)
        edges = [0] + v + [g - 1]
        out = []
        for j, p in enumerate(pk):
            lo = edges[j] if j == 0 else edges[j] + 1
            hi = edges[j + 1]
            out.append((p, lo, hi, float(m[lo:hi + 1].sum())))
        return out

    changed = True
    while changed and len(peaks) > 1:
        changed = False
        v = valleys(peaks)
        # the shallowest dip first
        depth = [1.0 - m[v[j]] / min(m[peaks[j]], m[peaks[j + 1]]) for j in range(len(v))]
        j = int(np.argmin(depth))
        if depth[j] < min_depth:
            drop = peaks[j] if m[peaks[j]] < m[peaks[j + 1]] else peaks[j + 1]
            peaks.remove(drop)
            changed = True
            continue
        bs = basins(peaks)
        total = sum(b[3] for b in bs)
        light = [k for k, b in enumerate(bs) if b[3] < min_weight * total]
        if light:
            k = min(light, key=lambda k: bs[k][3])
            peaks.pop(k)
            changed = True
    bs = basins(peaks)
    total = sum(b[3] for b in bs) or 1.0
    return [{"oh12": float(grid[p]), "weight": float(w / total),
             "range": [float(grid[lo]), float(grid[hi])], "i_peak": int(p),
             "i_lo": int(lo), "i_hi": int(hi)} for p, lo, hi, w in bs]


def select_indices(requested, indices):
    """(used, skipped) index names for the metallicity.

    ``requested`` is "auto" (AUTO_INDICES) or a list of CURTI2020 names. An index is used
    when it is measured or a limit; skipped ones map to the reason.
    """
    if requested in (None, "auto"):
        names = list(AUTO_INDICES)
    else:
        names = [str(x) for x in requested]
        bad = [x for x in names if x not in CURTI2020]
        if bad:
            raise ValueError("ism.metallicity.indices: no Curti et al. 2020 calibration for {} "
                             "(have {})".format(bad, ", ".join(CURTI2020)))
    used, skipped = [], OrderedDict()
    for name in names:
        ix = indices.get(name) or {"kind": "unavailable", "reason": "not computed"}
        if ix["kind"] in ("measured", "upper", "lower"):
            used.append(name)
        else:
            skipped[name] = ix.get("reason") or ix["kind"]
    return used, skipped


def metallicity(indices, requested="auto", grid=(7.0, 9.3, 0.005), prior="flat",
                bimodal_min_weight=0.2, rng=None, calibration="curti2020", n=None):
    """(summary dict, arrays dict) of the Curti et al. (2020) metallicity.

    ``indices`` is compute_indices(...), ``n`` the number of draws (default: the length of
    the first computed index). ``rng`` draws the inverse-CDF uniforms.
    """
    if calibration != "curti2020":
        raise ValueError("ism.metallicity.calibration: only curti2020 is implemented "
                         "(got {!r})".format(calibration))
    if prior != "flat":
        raise ValueError("ism.metallicity.prior: only flat is implemented (got {!r})".format(prior))
    grid_spec = [float(v) for v in grid]
    grid = metallicity_grid(grid_spec)
    used, skipped = select_indices(requested, indices)
    summary = OrderedDict([("available", bool(used)), ("calibration", calibration),
                           ("reference", CURTI2020_REFERENCE)])
    if n is None:
        n = next((len(ix["values"]) for ix in indices.values() if ix["values"] is not None), 0)
    arrays = {"oh12_grid": grid, "oh12_posterior": np.zeros(grid.size),
              "oh12": np.full(n, np.nan), "chi2_min": np.full(n, np.nan),
              "n_terms": np.zeros(n, dtype=int)}
    summary["indices_requested"] = requested if requested in (None, "auto") else list(requested)
    summary["indices_used"] = used
    summary["limits_used"] = [x for x in used if indices[x]["kind"] != "measured"]
    summary["indices_skipped"] = skipped
    if not used:
        summary.update([("oh12", None), ("mode", None), ("branches", []), ("bimodal", False),
                        ("in_calibration_range", False), ("frac_in_calibration_range", None),
                        ("calibration_range", list(CURTI2020_RANGE)), ("flags", []),
                        ("zsun_oh12", ZSUN_OH12)])
        summary["reason"] = "no usable index ({})".format(
            "; ".join("{}: {}".format(k, v) for k, v in skipped.items()) or "none requested")
        return summary, arrays
    rng = np.random.default_rng() if rng is None else rng
    terms = [(x, indices[x]["values"], indices[x]["kind"]) for x in used]
    u = rng.random(n)
    samples, mixture, chi2_min, n_terms = posterior_draws(terms, grid, u)
    valid = np.isfinite(samples)
    arrays.update(oh12=samples, oh12_posterior=mixture, chi2_min=chi2_min, n_terms=n_terms)

    branches = find_branches(grid, mixture)
    for b in branches:
        inside = valid & (samples >= grid[b["i_lo"]] - 0.5 * (grid[1] - grid[0])) \
            & (samples <= grid[b["i_hi"]] + 0.5 * (grid[1] - grid[0]))
        b["pct"] = pct(samples[inside])
    weights = sorted((b["weight"] for b in branches), reverse=True)
    p = pct(samples)
    lo, hi = CURTI2020_RANGE
    flags = []
    for x in used:
        thr = CURTI2020_PLATEAU.get(x)
        vals = np.asarray(indices[x]["values"], dtype=float)
        vals = vals[np.isfinite(vals)]
        if thr is not None and indices[x]["kind"] == "measured" and vals.size \
                and np.median(vals) > thr:
            flags.append("{} near its plateau (median log {} = {:.2f} > {}; Curti et al. 2020 "
                         "do not use it there)".format(x, x, float(np.median(vals)), thr))
    if summary["limits_used"] and len(summary["limits_used"]) == len(used):
        flags.append("limits only: the posterior is bounded by the prior on one side")
    summary.update([
        ("oh12", p),
        ("mode", float(grid[int(np.argmax(mixture))]) if mixture.any() else None),
        ("branches", [OrderedDict([("oh12", b["oh12"]), ("weight", b["weight"]),
                                   ("range", b["range"]), ("pct", b["pct"])])
                      for b in sorted(branches, key=lambda b: -b["weight"])]),
        ("bimodal", bool(len(weights) > 1 and weights[1] >= float(bimodal_min_weight))),
        ("bimodal_min_weight", float(bimodal_min_weight)),
        ("in_calibration_range", bool(p is not None and p["p16"] >= lo and p["p84"] <= hi)),
        ("frac_in_calibration_range",
         float(np.mean((samples[valid] >= lo) & (samples[valid] <= hi))) if valid.any() else None),
        ("calibration_range", [lo, hi]),
        ("sigma_cal", OrderedDict((x, CURTI2020[x]["rms"]) for x in used)),
        ("sigma_cal_meaning", "Curti et al. 2020 Table 2 RMS: scatter in log R at fixed O/H"),
        ("sigma_oh", OrderedDict((x, CURTI2020[x]["sigma"]) for x in used)),
        ("grid", grid_spec),
        ("prior", prior),
        ("n_valid", int(valid.sum())),
        ("flags", flags),
        ("zsun_oh12", ZSUN_OH12),
        ("reason", None),
    ])
    return summary, arrays


def pp04(indices):
    """Pettini & Pagel (2004) N2 and O3N2 metallicities: {"n2": {...}, "o3n2": {...}}."""
    out = OrderedDict()
    for key, spec in PP04.items():
        ix = indices.get(spec["index"])
        rec = OrderedDict([("index", spec["index"]), ("reference", PP04_REFERENCE),
                           ("relation", "{:.2f} {} {:.2f} x {}".format(
                               spec["a"], "+" if spec["b"] > 0 else "-", abs(spec["b"]),
                               spec["index"])),
                           ("sigma_sys", spec["sigma"]), ("valid_range", list(spec["range"]))])
        if ix is None or ix["values"] is None:
            rec["available"] = False
            rec["reason"] = (ix or {}).get("reason") or "index not computed"
            out[key] = rec
            continue
        v = ix["values"]
        oh = spec["a"] + spec["b"] * v
        lo, hi = spec["range"]
        ok = np.isfinite(v)
        inside = ok & (v > (-np.inf if lo is None else lo)) & (v < (np.inf if hi is None else hi))
        kind = ix["kind"]
        if kind in ("upper", "lower") and spec["b"] < 0:
            kind = "lower" if kind == "upper" else "upper"
        rec["available"] = True
        rec["kind"] = kind
        rec["oh12"] = pct(oh)
        rec["index_pct"] = pct(v)
        rec["frac_in_valid_range"] = float(np.mean(inside[ok])) if ok.any() else None
        out[key] = rec
    return out


# ---------------------------------------------------------------------------
# classification boundaries
# ---------------------------------------------------------------------------

def kauffmann03(x):
    """[NII]-BPT star-forming boundary (Kauffmann et al. 2003); SF below, x < 0.05."""
    with np.errstate(divide="ignore"):
        return 0.61 / (np.asarray(x, dtype=float) - 0.05) + 1.30


def kewley01_nii(x):
    """[NII]-BPT maximum-starburst line (Kewley et al. 2001); x < 0.47."""
    with np.errstate(divide="ignore"):
        return 0.61 / (np.asarray(x, dtype=float) - 0.47) + 1.19


def schawinski07(x):
    """[NII]-BPT Seyfert (above) / LINER (below) line (Schawinski et al. 2007)."""
    return 1.05 * np.asarray(x, dtype=float) + 0.45


def kewley01_sii(x):
    """[SII]-BPT maximum-starburst line (Kewley et al. 2001); x < 0.32."""
    with np.errstate(divide="ignore"):
        return 0.72 / (np.asarray(x, dtype=float) - 0.32) + 1.30


def kewley06_sii(x):
    """[SII]-BPT Seyfert / LINER line (Kewley et al. 2006)."""
    return 1.89 * np.asarray(x, dtype=float) + 0.76


def kewley01_oi(x):
    """[OI]-BPT maximum-starburst line (Kewley et al. 2001); x < -0.59."""
    with np.errstate(divide="ignore"):
        return 0.73 / (np.asarray(x, dtype=float) + 0.59) + 1.33


def kewley06_oi(x):
    """[OI]-BPT Seyfert / LINER line (Kewley et al. 2006)."""
    return 1.18 * np.asarray(x, dtype=float) + 1.30


# --- MEx and blue diagram: spectrometry/agn_diagnostics.py, vectorized -----------

def mex_upper(logM):
    """Upper demarcation; galaxies ABOVE are AGN. Juneau+2014 Eq.1."""
    logM = np.asarray(logM, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        lo = 0.375 / (logM - 10.5) + 1.14
    hi = 410.24 - 109.333 * logM + 9.71731 * logM**2 - 0.288244 * logM**3
    return np.where(logM < 10.0, lo, hi)


def mex_lower(logM):
    """Lower demarcation; galaxies BELOW are star-forming. Juneau+2014 Eq.2."""
    logM = np.asarray(logM, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        lo = 0.375 / (logM - 10.5) + 1.14
    hi = 352.066 - 93.8249 * logM + 8.32651 * logM**2 - 0.246416 * logM**3
    return np.where(logM < 9.6, lo, hi)


def blue_sf_agn(log_o2hb):
    """SF/AGN boundary; SF are BELOW. Lamareille 2010 Eq.1: y = 0.11/(x-0.92) + 0.85."""
    x = np.asarray(log_o2hb, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 0.11 / (x - 0.92) + 0.85


def blue_sy2_liner(log_o2hb):
    """Within the AGN region: Sy2 ABOVE, LINER BELOW. Lamareille 2010: y = 0.95 x - 0.4."""
    return 0.95 * np.asarray(log_o2hb, float) - 0.4


# ---------------------------------------------------------------------------
# classifiers (vectorized; "" marks a draw with a non-finite coordinate)
# ---------------------------------------------------------------------------

CLASS_DTYPE = "<U12"


def _xy(x, y):
    x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    return x, y, np.isfinite(x) & np.isfinite(y)


def classify_nii_bpt(x, y):
    """SF / Composite / Seyfert / LINER in the [NII]-BPT diagram."""
    x, y, ok = _xy(x, y)
    with np.errstate(invalid="ignore"):
        sf = (x < 0.05) & (y < kauffmann03(x))
        agn = (x >= 0.47) | (y >= kewley01_nii(x))
        sey = agn & (y >= schawinski07(x))
    out = np.where(sf, "SF", np.where(~agn, "Composite", np.where(sey, "Seyfert", "LINER")))
    return np.where(ok, out, "").astype(CLASS_DTYPE)


def classify_sii_bpt(x, y):
    """SF / Seyfert / LINER in the [SII]-BPT diagram."""
    x, y, ok = _xy(x, y)
    with np.errstate(invalid="ignore"):
        sf = (x < 0.32) & (y < kewley01_sii(x))
        sey = y >= kewley06_sii(x)
    out = np.where(sf, "SF", np.where(sey, "Seyfert", "LINER"))
    return np.where(ok, out, "").astype(CLASS_DTYPE)


def classify_oi_bpt(x, y):
    """SF / Seyfert / LINER in the [OI]-BPT diagram."""
    x, y, ok = _xy(x, y)
    with np.errstate(invalid="ignore"):
        sf = (x < -0.59) & (y < kewley01_oi(x))
        sey = y >= kewley06_oi(x)
    out = np.where(sf, "SF", np.where(sey, "Seyfert", "LINER"))
    return np.where(ok, out, "").astype(CLASS_DTYPE)


def classify_mex(logM, log_o3hb):
    """'SF', 'Composite' or 'AGN' per point (agn_diagnostics.classify_mex, vectorized)."""
    m, y, ok = _xy(logM, log_o3hb)
    with np.errstate(invalid="ignore"):
        out = np.where(y > mex_upper(m), "AGN", np.where(y < mex_lower(m), "SF", "Composite"))
    return np.where(ok, out, "").astype(CLASS_DTYPE)


def classify_blue(log_o2hb, log_o3hb):
    """'SF', 'Seyfert2' or 'LINER' per point (agn_diagnostics.classify_blue, vectorized)."""
    x, y, ok = _xy(log_o2hb, log_o3hb)
    with np.errstate(invalid="ignore"):
        is_agn = (x >= 0.92) | (y > blue_sf_agn(x))
        out = np.where(~is_agn, "SF", np.where(y > blue_sy2_liner(x), "Seyfert2", "LINER"))
    return np.where(ok, out, "").astype(CLASS_DTYPE)


DIAGRAMS = OrderedDict([
    ("nii_bpt", {"x": "N2", "y": "R3", "classify": classify_nii_bpt, "label": "[NII]-BPT",
                 "classes": ("SF", "Composite", "Seyfert", "LINER"),
                 "reference": "Kauffmann et al. 2003; Kewley et al. 2001; Schawinski et al. 2007"}),
    ("sii_bpt", {"x": "S2", "y": "R3", "classify": classify_sii_bpt, "label": "[SII]-BPT",
                 "classes": ("SF", "Seyfert", "LINER"),
                 "reference": "Kewley et al. 2001, 2006"}),
    ("oi_bpt", {"x": "O1", "y": "R3", "classify": classify_oi_bpt, "label": "[OI]-BPT",
                "classes": ("SF", "Seyfert", "LINER"),
                "reference": "Kewley et al. 2001, 2006"}),
    ("mex", {"x": "logmstar", "y": "R3", "classify": classify_mex, "label": "MEx",
             "classes": ("SF", "Composite", "AGN"), "reference": "Juneau et al. 2014"}),
    ("blue", {"x": "R2", "y": "R3", "classify": classify_blue, "label": "blue",
              "classes": ("SF", "Seyfert2", "LINER"), "reference": "Lamareille 2010"}),
])
LIMIT_SHIFT_DEX = 1.0


def classify_with_limits(func, x, y, x_kind="measured", y_kind="measured",
                         shift=LIMIT_SHIFT_DEX):
    """Per-draw classes; a limit axis is evaluated at the limit and ``shift`` dex beyond it
    (lower for an upper limit, higher for a lower limit). Draws whose classes disagree are
    'ambiguous'; draws with a non-finite coordinate are ''."""
    def offsets(kind):
        if kind == "measured":
            return [0.0]
        if kind == "upper":
            return [0.0, -shift]
        if kind == "lower":
            return [0.0, shift]
        raise ValueError("axis kind must be measured, upper or lower (got {!r})".format(kind))

    results = [func(np.asarray(x, dtype=float) + dx, np.asarray(y, dtype=float) + dy)
               for dx in offsets(x_kind) for dy in offsets(y_kind)]
    first = results[0]
    agree = np.ones(first.shape, dtype=bool)
    for r in results[1:]:
        agree &= r == first
    out = np.where(agree, first, "ambiguous").astype(CLASS_DTYPE)
    return np.where(first == "", "", out).astype(CLASS_DTYPE)


def classify(diagram, indices, logmstar=None):
    """(summary dict, per-draw classes or None) of one diagram."""
    if diagram not in DIAGRAMS:
        raise ValueError("unknown diagram '{}' (have {})".format(diagram, ", ".join(DIAGRAMS)))
    d = DIAGRAMS[diagram]
    rec = OrderedDict([("available", False), ("label", d["label"]), ("x", d["x"]),
                       ("y", d["y"]), ("reference", d["reference"]), ("fractions", {}),
                       ("class", None), ("fraction", None), ("n", 0), ("limits", []),
                       ("flags", []), ("reason", None)])
    axes = []
    for axis in ("x", "y"):
        name = d[axis]
        if name == "logmstar":
            if logmstar is None or not np.any(np.isfinite(logmstar)):
                rec["reason"] = "no stellar mass"
                return rec, None
            axes.append((np.asarray(logmstar, dtype=float), "measured", []))
            continue
        ix = indices.get(name)
        if ix is None or ix["values"] is None:
            rec["reason"] = "{} {}".format(name, (ix or {}).get("reason") or "not computed")
            return rec, None
        axes.append((ix["values"], ix["kind"], ix["limits"]))
    (x, xk, xl), (y, yk, yl) = axes
    classes = classify_with_limits(d["classify"], x, y, xk, yk)
    valid = classes != ""
    n = int(valid.sum())
    if n == 0:
        rec["reason"] = "no draw with finite coordinates"
        return rec, classes
    names = list(d["classes"]) + ["ambiguous"]
    counts = OrderedDict((c, int(np.sum(classes[valid] == c))) for c in names)
    fractions = OrderedDict((c, k / float(n)) for c, k in counts.items() if k > 0)
    limits = []
    for axis, kind, lim in (("x", xk, xl), ("y", yk, yl)):
        if kind != "measured":
            limits.append(OrderedDict([("axis", axis), ("index", d[axis]), ("kind", kind),
                                       ("lines", lim)]))
    flags = []
    if limits:
        flags.append("limit")
    if "ambiguous" in fractions:
        flags.append("ambiguous_draws")
    best = max(fractions, key=fractions.get)
    rec.update([("available", True), ("fractions", fractions), ("class", best),
                ("fraction", fractions[best]), ("n", n), ("limits", limits), ("flags", flags)])
    return rec, classes


# ---------------------------------------------------------------------------
# everything
# ---------------------------------------------------------------------------

def analyse(lines, flux, av=None, logmstar=None, absorption=None, min_snr=3.0,
            limit_nsigma=3.0, indices="auto", grid=(7.0, 9.3, 0.005), prior="flat",
            bimodal_min_weight=0.2, calibration="curti2020", diagrams=tuple(DIAGRAMS),
            use_pp04=True, rng=None, dust_known=True):
    """Species, indices, metallicity, PP04 and classes of one set of flux draws.

    Returns a dict with the ism.json sections ``lines``, ``indices``, ``metallicity`` and
    ``classification`` (JSON-able) plus ``species``, ``index_draws`` (the compute_index
    dicts) and ``arrays`` (per-draw arrays for ism_draws.npz). Without a dust correction
    (``dust_known`` False) dust-sensitive indices are one-sided (censor_for_unknown_dust).
    """
    species = build_species(lines, flux, av=av, absorption=absorption, min_snr=min_snr,
                            limit_nsigma=limit_nsigma)
    n = np.atleast_2d(np.asarray(flux)).shape[0]
    ixs = compute_indices(species)
    if not dust_known:
        ixs = censor_for_unknown_dust(ixs)
    met, met_arrays = metallicity(ixs, requested=indices, grid=grid, prior=prior,
                                  bimodal_min_weight=bimodal_min_weight, rng=rng,
                                  calibration=calibration, n=n)
    if use_pp04:
        pp = pp04(ixs)
        met["pp04_n2"] = pp["n2"]
        met["pp04_o3n2"] = pp["o3n2"]
    else:
        met["pp04_n2"] = met["pp04_o3n2"] = None
    classes = OrderedDict()
    class_draws = OrderedDict()
    for name in diagrams:
        rec, cl = classify(name, ixs, logmstar)
        classes[name] = rec
        if cl is not None:
            class_draws[name] = cl
    arrays = dict(met_arrays)
    arrays["index_names"] = np.array(list(ixs))
    arrays["index_kinds"] = np.array([ix["kind"] for ix in ixs.values()])
    arrays["index_values"] = np.column_stack(
        [ix["values"] if ix["values"] is not None else np.full(n, np.nan)
         for ix in ixs.values()])
    arrays["species"] = np.array(list(species))
    arrays["flux_obs"] = np.column_stack([s.obs for s in species.values()]) if species \
        else np.zeros((n, 0))
    arrays["flux_corr"] = np.column_stack([s.corr for s in species.values()]) if species \
        else np.zeros((n, 0))
    arrays["detected"] = np.array([s.detected for s in species.values()], dtype=bool)
    arrays["diagrams"] = np.array(list(class_draws))
    arrays["classes"] = (np.column_stack(list(class_draws.values())) if class_draws
                         else np.zeros((n, 0), dtype=CLASS_DTYPE))
    return {
        "species": species,
        "index_draws": ixs,
        "lines": OrderedDict((k, s.record(limit_nsigma)) for k, s in species.items()),
        "indices": OrderedDict((k, index_record(ix)) for k, ix in ixs.items()),
        "metallicity": met,
        "classification": classes,
        "arrays": arrays,
    }


REFERENCES = [
    CURTI2020_REFERENCE,
    PP04_REFERENCE,
    "Kauffmann et al. 2003, MNRAS 346, 1055",
    "Kewley et al. 2001, ApJ 556, 121",
    "Kewley et al. 2006, MNRAS 372, 961",
    "Schawinski et al. 2007, MNRAS 382, 1415",
    "Juneau et al. 2014, ApJ 788, 88",
    "Lamareille 2010, A&A 509, A53",
    "Calzetti et al. 2000, ApJ 533, 682",
]
