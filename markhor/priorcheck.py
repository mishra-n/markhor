"""A first look at whether a posterior was set by the data or by its prior.

A fit always returns a median and an interval, also for a parameter the data say nothing about: the
interval is then the prior's. For a parameter with a flat prior between two bounds, two numbers tell
the cases apart:

  width ratio   the posterior's central 68% width over the prior's (0.68 x the box). Near 1: the
                posterior is the prior.
  edge mass     the share of the posterior within an edge window of each bound (10% of the box, or
                the posterior's own 1-sigma width if that is narrower). Above 5%, the data do not
                close that side: the bound does.

``classify`` turns them into a kind, and ``quote`` into what may be said:

  measured        both sides closed by the data            median with its 16-84% interval
  upper           the low side is open                     an upper limit (the 95th percentile)
  lower           the high side is open                    a lower limit (the 5th percentile)
  prior_shaped    both sides closed, but the interval is   no value: say which prior sets it
                  more than half the prior's
  unconstrained   both sides open                          no value

A bound that is physical (a dust attenuation cannot be negative) still leaves that side open: the
result is then a limit, with the bound named.

This is a quick screen, not a proof. A kind of ``measured`` can still depend on the model (the
star-formation history assumed, a fixed redshift). To be sure of a value that matters, refit with the
bounds moved and see whether it follows them. Quantities derived from several parameters (a stellar
mass, a star-formation rate) have no box of their own and are not classified here.

Kept importable under Python 3.7.
"""

import numpy as np

EDGE_FRACTION = 0.10      # edge window, as a fraction of the box
OPEN_MASS = 0.05          # a side is open when more than this share of the posterior is in its window
SHAPED_RATIO = 0.5        # prior_shaped above this width ratio

KINDS = ("measured", "upper", "lower", "prior_shaped", "unconstrained")


def classify(samples, lo, hi, log=False):
    """The kind of a parameter from its posterior ``samples`` and its flat prior on [lo, hi]
    (``log``: flat in log10 of the parameter). Returns a dict: kind, width_ratio, mass_lo,
    mass_hi (the posterior shares in the two edge windows), and p05, p16, p50, p84, p95."""
    x = np.asarray(samples, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 20:
        raise ValueError("too few samples to classify ({})".format(x.size))
    if not hi > lo:
        raise ValueError("the prior needs hi > lo")
    pct = dict(zip(("p05", "p16", "p50", "p84", "p95"), np.percentile(x, [5, 16, 50, 84, 95])))
    u = np.log10(np.clip(x, lo if lo > 0 else np.finfo(float).tiny, None)) if log else x
    a, b = (np.log10(lo), np.log10(hi)) if log else (float(lo), float(hi))
    u16, u84 = np.percentile(u, [16, 84])
    box = b - a
    width_ratio = float((u84 - u16) / (0.68 * box))
    window = min(EDGE_FRACTION * box, max(0.5 * (u84 - u16), 1e-12))
    mass_lo = float(np.mean(u <= a + window))
    mass_hi = float(np.mean(u >= b - window))
    open_lo, open_hi = mass_lo > OPEN_MASS, mass_hi > OPEN_MASS
    if open_lo and open_hi:
        kind = "unconstrained"
    elif open_lo:
        kind = "upper"
    elif open_hi:
        kind = "lower"
    elif width_ratio > SHAPED_RATIO:
        kind = "prior_shaped"
    else:
        kind = "measured"
    out = {"kind": kind, "width_ratio": width_ratio, "mass_lo": mass_lo, "mass_hi": mass_hi,
           "prior": [float(lo), float(hi)], "prior_flat_in": "log10" if log else "linear"}
    out.update({k: float(v) for k, v in pct.items()})
    return out


def quote(result, digits=2):
    """What may be said about a classified parameter (see the module docstring)."""
    kind = result["kind"]
    f = "{:." + str(int(digits)) + "f}"
    if kind == "measured":
        return (f + " +" + f + " -" + f).format(result["p50"], result["p84"] - result["p50"],
                                                 result["p50"] - result["p16"])
    if kind == "upper":
        return ("< " + f + " (95%)").format(result["p95"])
    if kind == "lower":
        return ("> " + f + " (5%)").format(result["p05"])
    if kind == "prior_shaped":
        return "not measured: the interval is the prior's ({:.0f}% of its width)".format(100 * result["width_ratio"])
    return "not measured: the posterior fills the prior"


def sed_parameters(fit_instructions):
    """{parameter name: (lo, hi, log)} of the fitted parameters of a bagpipes ``fit_instructions``
    dict: every [lo, hi] entry, with ``<name>_prior: log_10`` making it flat in log10."""
    out = {}
    for comp, block in fit_instructions.items():
        if not isinstance(block, dict):
            continue
        for key, value in block.items():
            if isinstance(value, (list, tuple)) and len(value) == 2 and not isinstance(value[0], str):
                out["{}:{}".format(comp, key)] = (float(value[0]), float(value[1]),
                                                  str(block.get(key + "_prior", "uniform")) == "log_10")
    return out
