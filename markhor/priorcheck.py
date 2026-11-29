"""Was a fitted value set by the data, or by its prior?

A fit always returns a median and an interval, also for a parameter the data say nothing about: the
interval is then the prior's. This module asks, for each side of a posterior, whether the data
close it or something else does, and turns the answers into a kind:

  measured        both sides closed by the data            median with its 16-84% interval
  upper           the low side is open                     an upper limit (the 95th percentile)
  lower           the high side is open                    a lower limit (the 5th percentile)
  upper_prior,    a limit whose own value moves with the   no value: the limit is the prior's
  lower_prior     bound on its open side
  prior_shaped    both sides closed, but the interval is   no value: say which prior sets it
                  more than half the prior's (for a prior
                  flat in log, also when it is that wide
                  in the value itself: the interval then
                  depends on the prior being flat in log)
  unconstrained   both sides open                          no value

A side is open when any of these holds (the samples must be joint posterior draws):

  edge mass       more than 5% of the posterior lies within an edge window of the bound. The window
                  is 10% of the prior box, or one posterior standard deviation if that is narrower.
  edge density    the posterior's density in that window is more than a quarter of its peak density
                  (both in the variable the prior is flat in): the posterior has not fallen off by
                  the time it reaches the bound.
  own bound       dropping the samples in that window (the posterior as it would be with the bound
                  one window tighter) moves the 5% or 95% point on that side by more than a quarter
                  of the posterior's standard deviation.
  another bound   dropping the samples that sit in ANOTHER parameter's edge window moves this
                  parameter's 5% or 95% point by more than a quarter of a standard deviation: its
                  tail exists only because the other parameter is pressed against its box. (An age
                  whose old tail goes with a star-formation timescale at its upper bound.)

A limit is then checked once more: if tightening the open bound moves the limit itself by more than
an eighth of a standard deviation, the limit's value is the prior's too (``*_prior``).

Some bounds are physical: a dust attenuation cannot be negative, and stars cannot be older than the
universe. A posterior that reaches such a bound still gives a limit, and the limit may be quoted
with the bound named; the last check is skipped for it, and a physical bound of another parameter
never counts against this one.

``sed_check(run_dir)`` applies all of this to a finished bagpipes fit, with the bounds the fit
really had (``sed_priors``: bagpipes rejects any star-formation history that starts before the Big
Bang, whatever the age box says). Stellar mass and star-formation rate are computed from several
parameters and have no box of their own: they are checked against the other parameters' bounds
only, and are marked ``derived``.

This is a screen, not a proof. It cannot see a dependence on a bound that the samples do not
reach, nor on the model itself (the star-formation history assumed, a fixed redshift). Before a
value goes into a paper, refit with the boxes widened and see whether it stays (docs/priors.md).

Kept importable under Python 3.7.
"""

import json
from collections import OrderedDict
from pathlib import Path

import numpy as np

EDGE_FRACTION = 0.10      # edge window, as a fraction of the box
OPEN_MASS = 0.05          # a side is open when more than this share of the posterior is in its window
OPEN_DENSITY = 0.25       # ... or when its density in the window exceeds this fraction of its peak density
DENSITY_BINS = 20         # bins across the box for the peak density (more when the posterior is narrow)
SHAPED_RATIO = 0.5        # prior_shaped above this width ratio
SHIFT_SD = 0.25           # a side is open when tightening a bound moves its 5% / 95% point by more [sd]
LIMIT_SHIFT_SD = 0.125    # a limit is the prior's when tightening its open bound moves it by more [sd]
MIN_KEPT = 50             # samples that must remain after a window is dropped, for a shift to count
MIN_WINDOW_SHARE = 0.01   # another parameter's window must hold this share of the samples to be tested

KINDS = ("measured", "upper", "lower", "upper_prior", "lower_prior", "prior_shaped", "unconstrained")
QUOTABLE = ("measured", "upper", "lower")

# bagpipes rejects a star-formation history that starts before the Big Bang, with this cosmology
# (bagpipes.utils.cosmo), whatever cosmology the rest of the pipeline uses
BAGPIPES_H0, BAGPIPES_OM0 = 70.0, 0.3
AGE_KEYS = ("age", "age_max")
NOT_SFH = ("dust", "nebular", "noise", "calib", "veldisp", "agn")


def make_prior(lo, hi, log=False, physical_lo=False, physical_hi=False, gaussian=None, note=""):
    """A prior as ``check`` wants it: flat on [lo, hi] (``log``: flat in log10), or a Gaussian
    (``gaussian=(mu, sigma)``) truncated to [lo, hi]. ``physical_lo`` / ``physical_hi`` mark a bound
    that no value can cross (A_V >= 0), as opposed to an edge somebody chose."""
    if not hi > lo:
        raise ValueError("the prior needs hi > lo")
    return OrderedDict([("lo", float(lo)), ("hi", float(hi)), ("log", bool(log)),
                        ("physical_lo", bool(physical_lo)), ("physical_hi", bool(physical_hi)),
                        ("gaussian", None if gaussian is None else (float(gaussian[0]), float(gaussian[1]))),
                        ("note", str(note))])


def _spread(x):
    a, b = np.percentile(x, [16, 84])
    return 0.5 * float(b - a)


def _own(x, prior):
    """One parameter against its own prior: the edge windows, the edge masses, the width ratio, and
    the reasons each side is open."""
    lo, hi, log = prior["lo"], prior["hi"], prior["log"]
    if log:
        u = np.log10(np.clip(x, lo if lo > 0 else np.finfo(float).tiny, None))
        a, b = np.log10(lo), np.log10(hi)
    else:
        u, a, b = x, lo, hi
    box = b - a
    u16, u84 = np.percentile(u, [16, 84])
    window = min(EDGE_FRACTION * box, max(0.5 * float(u84 - u16), 1e-12))
    in_lo, in_hi = u <= a + window, u >= b - window
    if prior["gaussian"] is not None:
        width_ratio = _spread(x) / prior["gaussian"][1]
    else:
        width_ratio = float((u84 - u16) / (0.68 * box))
    sd = max(_spread(x), 1e-300)
    q05, q95 = np.percentile(x, [5, 95])
    # a prior flat in log: the same comparison in the value itself, central 90% widths. A posterior
    # narrow in log but as wide as the prior in the value would move under a prior flat in the value.
    width_ratio_linear = None
    if log and prior["gaussian"] is None:
        width_ratio_linear = float((q95 - q05) / (10.0 ** (a + 0.95 * box) - 10.0 ** (a + 0.05 * box)))
    # the peak density across the box, in the variable the prior is flat in (bins fine enough for a
    # narrow posterior, coarse enough to hold ~50 samples each)
    unit = np.clip((u - a) / box, 0.0, 1.0)
    bins = int(np.clip(np.ceil(1.0 / max(min(1.0 / DENSITY_BINS, 0.25 * float(u84 - u16) / box), 1e-6)),
                       DENSITY_BINS, 400))
    bins = max(DENSITY_BINS, min(bins, unit.size // 50))
    peak = float(np.histogram(unit, bins=bins, range=(0.0, 1.0), density=True)[0].max())
    out = {"width_ratio": float(width_ratio), "width_ratio_linear": width_ratio_linear,
           "mass_lo": float(np.mean(in_lo)), "mass_hi": float(np.mean(in_hi)),
           "in_lo": in_lo, "in_hi": in_hi, "sd": sd, "why_lo": [], "why_hi": []}
    for side, cut, mass, q, pct in (("lo", in_lo, out["mass_lo"], q05, 5), ("hi", in_hi, out["mass_hi"], q95, 95)):
        density = mass / (window / box) / peak if peak > 0 else 0.0
        out["density_" + side] = float(density)
        if mass > OPEN_MASS:
            out["why_" + side].append("{:.0f}% of the posterior is next to the bound".format(100 * mass))
        elif density > OPEN_DENSITY:
            out["why_" + side].append("its density next to the bound is {:.0f}% of its peak".format(100 * density))
        if cut.any() and (~cut).sum() >= MIN_KEPT:
            shift = (np.percentile(x[~cut], pct) - q) / sd
            if abs(shift) > SHIFT_SD:
                out["why_" + side].append("tightening the bound moves its {}% point by {:+.2f} sd".format(pct, shift))
    return out


def _held(t, others, skip=None):
    """Sides of quantity ``t`` (an array) that another parameter's bound holds up. ``others`` is
    {name: (prior, own)}. Returns (why_lo, why_hi)."""
    sd = max(_spread(t), 1e-300)
    q05, q95 = np.percentile(t, [5, 95])
    why_lo, why_hi = [], []
    for name, (prior, own) in others.items():
        if name == skip:
            continue
        for side in ("lo", "hi"):
            cut = own["in_" + side]
            if prior["physical_" + side] or cut.mean() < MIN_WINDOW_SHARE or (~cut).sum() < MIN_KEPT:
                continue
            d05, d95 = (np.percentile(t[~cut], [5, 95]) - [q05, q95]) / sd
            where = "{} at its {} bound".format(name, "lower" if side == "lo" else "upper")
            if -d95 > SHIFT_SD:
                why_hi.append("its high tail goes with {} ({:+.2f} sd without those samples)".format(where, d95))
            if d05 > SHIFT_SD:
                why_lo.append("its low tail goes with {} ({:+.2f} sd without those samples)".format(where, d05))
    return why_lo, why_hi


def _finish(x, prior, own, held_lo, held_hi):
    pct = dict(zip(("p05", "p16", "p50", "p84", "p95"), (float(v) for v in np.percentile(x, [5, 16, 50, 84, 95]))))
    why_lo, why_hi = list(own["why_lo"]) + list(held_lo), list(own["why_hi"]) + list(held_hi)
    open_lo, open_hi = bool(why_lo), bool(why_hi)
    if open_lo and open_hi:
        kind = "unconstrained"
    elif open_lo:
        kind = "upper"
    elif open_hi:
        kind = "lower"
    elif prior is not None and max(own["width_ratio"], own["width_ratio_linear"] or 0.0) > SHAPED_RATIO:
        kind = "prior_shaped"
    else:
        kind = "measured"
    # a limit whose own value follows the open bound is not a limit from the data
    if prior is not None and kind in ("upper", "lower"):
        side, key, p = ("lo", "p95", 95) if kind == "upper" else ("hi", "p05", 5)
        cut = own["in_" + side]
        if not prior["physical_" + side] and cut.any() and (~cut).sum() >= MIN_KEPT:
            shift = (np.percentile(x[~cut], p) - pct[key]) / own["sd"]
            if abs(shift) > LIMIT_SHIFT_SD:
                kind += "_prior"
                (why_lo if side == "lo" else why_hi).append(
                    "the {}% limit itself moves by {:+.2f} sd when the bound is tightened".format(p, shift))
    out = OrderedDict([("kind", kind), ("open_lo", open_lo), ("open_hi", open_hi),
                       ("why_lo", why_lo), ("why_hi", why_hi)])
    if prior is None:
        out.update([("derived", True), ("width_ratio", None), ("mass_lo", None), ("mass_hi", None),
                    ("at_physical_lo", False), ("at_physical_hi", False), ("prior", None), ("prior_flat_in", None)])
    else:
        out.update([("derived", False), ("width_ratio", own["width_ratio"]),
                    ("width_ratio_linear", own["width_ratio_linear"]),
                    ("mass_lo", own["mass_lo"]), ("mass_hi", own["mass_hi"]),
                    ("density_lo", own["density_lo"]), ("density_hi", own["density_hi"]),
                    # the side is open only because the posterior reaches its own physical bound
                    ("at_physical_lo", bool(prior["physical_lo"] and own["why_lo"] and not held_lo)),
                    ("at_physical_hi", bool(prior["physical_hi"] and own["why_hi"] and not held_hi)),
                    ("prior", [prior["lo"], prior["hi"]]),
                    ("prior_flat_in", "gaussian" if prior["gaussian"] is not None else ("log10" if prior["log"] else "linear")),
                    ("prior_gaussian", prior["gaussian"]), ("prior_note", prior["note"])])
    out.update(pct)
    return out


def _clean(samples):
    x = np.asarray(samples, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 20:
        raise ValueError("too few samples to classify ({})".format(x.size))
    return x


def classify(samples, lo, hi, log=False, physical_lo=False, physical_hi=False, gaussian=None):
    """The kind of ONE parameter from its posterior ``samples`` and its prior on [lo, hi] (see
    make_prior). Returns a dict: kind, open_lo / open_hi with the reasons (why_lo, why_hi),
    width_ratio (and width_ratio_linear for a prior flat in log), mass_lo, mass_hi (the posterior
    shares in the two edge windows), density_lo, density_hi (its density there over its peak
    density), at_physical_lo / at_physical_hi, and p05, p16, p50, p84, p95. The other parameters of the fit are not looked at:
    use ``check`` (or ``sed_check``) for a whole fit."""
    prior = make_prior(lo, hi, log, physical_lo, physical_hi, gaussian)
    x = _clean(samples)
    return _finish(x, prior, _own(x, prior), [], [])


def check(samples, priors, derived=None):
    """Every parameter of a fit, each against its own prior and against the other parameters' bounds.

    ``samples``: {name: 1-D array}, joint posterior draws (the same row is the same draw in every
    array). ``priors``: {name: make_prior(...)}; a parameter without a prior is left out.
    ``derived``: {name: array} of quantities computed from the parameters, on the same rows; they
    have no prior of their own here and are only checked against the parameters' bounds.
    Returns an ordered {name: result}, the fitted parameters first (see ``classify``)."""
    names = [n for n in samples if n in priors]
    arrays = {n: np.asarray(samples[n], dtype=float) for n in names}
    extra = OrderedDict((n, np.asarray(v, dtype=float)) for n, v in (derived or {}).items())
    n_rows = set(a.shape[0] for a in list(arrays.values()) + list(extra.values()))
    if len(n_rows) > 1:
        raise ValueError("the sample arrays have different lengths: {}".format(sorted(n_rows)))
    good = np.ones(n_rows.pop() if n_rows else 0, dtype=bool)
    for a in arrays.values():
        good &= np.isfinite(a)
    if good.sum() < 20:
        raise ValueError("too few samples to classify ({})".format(int(good.sum())))
    arrays = {n: a[good] for n, a in arrays.items()}
    own = OrderedDict((n, _own(arrays[n], priors[n])) for n in names)
    others = OrderedDict((n, (priors[n], own[n])) for n in names)
    out = OrderedDict()
    for n in names:
        held_lo, held_hi = _held(arrays[n], others, skip=n)
        out[n] = _finish(arrays[n], priors[n], own[n], held_lo, held_hi)
    for n, a in extra.items():
        t = a[good]
        ok = np.isfinite(t)
        if ok.sum() < 20:
            continue
        sub = OrderedDict((m, (p, dict(o, in_lo=o["in_lo"][ok], in_hi=o["in_hi"][ok]))) for m, (p, o) in others.items())
        held_lo, held_hi = _held(t[ok], sub)
        out[n] = _finish(t[ok], None, {"why_lo": [], "why_hi": [], "sd": _spread(t[ok])}, held_lo, held_hi)
    return out


def quote(result, digits=2):
    """What may be said about a classified quantity (see the module docstring)."""
    kind = result["kind"]
    f = "{:." + str(int(digits)) + "f}"
    if kind == "measured":
        return (f + " +" + f + " -" + f).format(result["p50"], result["p84"] - result["p50"],
                                                 result["p50"] - result["p16"])
    if kind == "upper":
        text = ("< " + f + " (95%)").format(result["p95"])
        if result.get("at_physical_lo"):
            text += "; cannot be below {:g}".format(result["prior"][0])
        return text
    if kind == "lower":
        text = ("> " + f + " (5%)").format(result["p05"])
        if result.get("at_physical_hi"):
            text += "; cannot be above {:.4g}".format(result["prior"][1])
        return text
    if kind in ("upper_prior", "lower_prior"):
        return "not measured: the limit follows its prior bound"
    if kind == "prior_shaped":
        linear = result.get("width_ratio_linear") or 0.0
        if linear > max(result["width_ratio"], SHAPED_RATIO):
            return ("not measured: as wide as the prior in the value itself ({:.0f}% of its width); "
                    "the interval depends on the prior being flat in log".format(100 * linear))
        return "not measured: the interval is the prior's ({:.0f}% of its width)".format(100 * result["width_ratio"])
    return "not measured: open on both sides"


def side_text(result, side):
    """One side of a result in words: 'closed by the data', or why it is open."""
    why = result["why_" + side]
    if not why:
        return "closed by the data"
    lead = "at its physical bound: " if result.get("at_physical_" + side) else "open: "
    return lead + "; ".join(why)


def format_table(results, digits=2):
    """A text table of ``check`` results: name, kind, what may be quoted, and each side."""
    width = max([len(n) for n in results] + [9])
    lines = ["{:<{w}}  {:<13}  {:<34}  {}".format("quantity", "kind", "what may be quoted", "low side | high side", w=width)]
    for name, r in results.items():
        lines.append("{:<{w}}  {:<13}  {:<34}  {} | {}".format(
            name + (" (derived)" if r.get("derived") else ""), r["kind"], quote(r, digits),
            side_text(r, "lo"), side_text(r, "hi"), w=width))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# bagpipes fits
# ---------------------------------------------------------------------------

def sed_parameters(fit_instructions):
    """{parameter name: (lo, hi, log)} of the fitted parameters of a bagpipes ``fit_instructions``
    dict, as written: every [lo, hi] entry, with ``<name>_prior: log_10`` making it flat in log10.
    ``sed_priors`` gives the bounds the fit really had."""
    out = OrderedDict()
    for comp, block in fit_instructions.items():
        if not isinstance(block, dict):
            continue
        for key, value in block.items():
            if isinstance(value, (list, tuple)) and len(value) == 2 and not isinstance(value[0], str):
                out["{}:{}".format(comp, key)] = (float(value[0]), float(value[1]),
                                                  str(block.get(key + "_prior", "uniform")) == "log_10")
    return out


def age_of_universe_gyr(z):
    """The age of the universe at redshift ``z`` in bagpipes' cosmology [Gyr]: the oldest a
    star-formation history may be in a bagpipes fit."""
    from astropy.cosmology import FlatLambdaCDM
    return float(FlatLambdaCDM(H0=BAGPIPES_H0, Om0=BAGPIPES_OM0).age(float(z)).value)


def sed_priors(fit_instructions, z=None):
    """{parameter name: prior} (make_prior) of a bagpipes fit, with the bounds the fit really had:

    - an age (``age``, ``age_max``) is cut at the age of the universe at ``z``, a physical bound
      (bagpipes gives zero likelihood to a history that starts before the Big Bang);
    - a dust parameter whose box starts at 0 has a physical lower bound;
    - ``<name>_prior: Gaussian`` is a Gaussian (mu, sigma) truncated to the box.

    Without ``z`` the age box is taken as written."""
    out = OrderedDict()
    t_max = age_of_universe_gyr(z) if z is not None else None
    for comp, block in fit_instructions.items():
        if not isinstance(block, dict):
            continue
        for key, value in block.items():
            if not (isinstance(value, (list, tuple)) and len(value) == 2 and not isinstance(value[0], str)):
                continue
            lo, hi = float(value[0]), float(value[1])
            kind = str(block.get(key + "_prior", "uniform"))
            physical_lo = physical_hi = False
            note = ""
            if comp.startswith("dust") and lo == 0.0:
                physical_lo, note = True, "cannot be negative"
            if t_max is not None and key in AGE_KEYS and not comp.startswith(NOT_SFH) and hi > t_max > lo:
                hi, physical_hi = t_max, True
                note = "cut at the age of the universe at z = {:g} ({:.2f} Gyr)".format(float(z), t_max)
            gaussian = None
            if kind == "Gaussian":
                gaussian = (float(block[key + "_prior_mu"]), float(block[key + "_prior_sigma"]))
            out["{}:{}".format(comp, key)] = make_prior(lo, hi, kind == "log_10", physical_lo, physical_hi,
                                                        gaussian, note)
    return out


DERIVED = OrderedDict([("logmstar", "log M*"), ("logsfr", "log SFR (SED)")])


def line_sfr_check(run_dir):
    """The gas A_V and the line star-formation rate of a finished run (``<run_dir>/sfr/``).

    The A_V from the Balmer decrement cannot be negative: draws below the Case B ratio are set to
    zero. It is classified against that physical floor. When it is an upper limit, so is the dust
    correction, and the corrected rate is a ``range``: from the 5% point of the rate without dust
    to the 95% point of the rate with it. Returns a dict: ``av`` (a ``classify`` result, or None
    when no decrement was measured), ``kind`` (measured, range, or what sfr.json records for a
    line that is not detected), ``low`` and ``high`` (the range, else None) and ``quote``."""
    run_dir = Path(run_dir)
    with open(str(run_dir / "sfr" / "sfr.json")) as fh:
        sfr = json.load(fh)
    dust = sfr.get("dust") or {}
    kind = {"value": "measured"}.get(sfr.get("logsfr_line_kind"), sfr.get("logsfr_line_kind"))
    out = OrderedDict([("av", None), ("kind", kind), ("low", None), ("high", None), ("quote", None)])
    draws = run_dir / "sfr" / "sfr_draws.npz"
    if not (dust.get("av_gas") and draws.is_file()):
        return out
    with np.load(str(draws), allow_pickle=False) as d:
        av, logsfr, a_line = d["av_gas"], d["logsfr"], d["a_line"]
    # zero is the physical floor; the upper end of the box only gives the check a range
    out["av"] = classify(av, 0.0, max(5.0, 2.0 * float(np.nanmax(av))), physical_lo=True)
    if kind == "measured" and out["av"]["kind"] != "measured":
        ok = np.isfinite(logsfr) & np.isfinite(a_line)
        out["low"] = float(np.percentile((logsfr - 0.4 * a_line)[ok], 5))
        out["high"] = float(np.percentile(logsfr[ok], 95))
        out["kind"] = "range"
        out["quote"] = "{:.2f} to {:.2f} (no dust, 5%, to with dust, 95%)".format(out["low"], out["high"])
    return out


def sed_check(run_dir):
    """``check`` on the bagpipes fit of a finished run (``<run_dir>/sed_fit/fit_settings.json`` and
    ``<run_dir>/sed_products/sed_posteriors.npz``): every fitted parameter, the calibration and
    noise terms included, then the stellar mass and the star-formation rate as derived quantities.
    Returns (results, priors)."""
    run_dir = Path(run_dir)
    with open(str(run_dir / "sed_fit" / "fit_settings.json")) as fh:
        settings = json.load(fh)
    priors = sed_priors(settings["fit_instructions"], z=settings.get("z"))
    with np.load(str(run_dir / "sed_products" / "sed_posteriors.npz"), allow_pickle=False) as d:
        names = [str(n) for n in d["param_names"]]
        samples = OrderedDict((n, d["params"][:, j]) for j, n in enumerate(names))
        derived = OrderedDict((k, d[k]) for k in DERIVED if k in d.files)
    return check(samples, priors, derived=derived), priors
