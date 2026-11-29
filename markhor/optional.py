"""Modules that are not part of every distribution of markhor.

The general package is the core pipeline: photometry, spectrum, line fit, SED fit, SFR, metallicity
and the summary figure. Some options need a module outside that core (forward-modelled photometry,
quasar subtraction, survey catalogues, the environment stage). The core imports such a module through
this one, so that when the module is absent the user gets one clear message naming the option, and only
when the option is actually used.

Kept importable under Python 3.7.
"""

import importlib
import importlib.util


class NotInDistribution(ImportError):
    """An option was requested whose module is not in this distribution of markhor."""


def available(module):
    """True when ``module`` (e.g. ``"markhor.imgfwd"``) exists in this installation."""
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def require(module, feature):
    """Import and return ``module``. When it is absent, raise NotInDistribution naming ``feature``
    (the config option or command that needs it). Errors raised while importing a module that is
    present are not caught."""
    if not available(module):
        raise NotInDistribution("{} needs {}, which is not part of this distribution of markhor".format(
            feature, module))
    return importlib.import_module(module)


def maybe(module):
    """``module`` imported, or None when it is absent. Errors raised while importing a module that is
    present are not caught."""
    return importlib.import_module(module) if available(module) else None
