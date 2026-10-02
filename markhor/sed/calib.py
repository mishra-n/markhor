"""bagpipes' spectrophotometric calibration polynomial, evaluated outside bagpipes.

bagpipes (fitting/fitted_model.py) fits ``model / calib`` to the data, where
``calib = chebval(x, coefs)`` and x maps the fitted spectrum's wavelengths
[w0, w1] (the first and last pixel *after* masking, in the frame handed to bagpipes) onto
[-1, 1]:

    x = 2 (lam - (w0 + (w1 - w0)/2)) / (w1 - w0)

That frame is bagpipes' model frame, ``lines.vac_to_model(lam_vac, z)`` (``frame``
"air_rest"; markhor.sed.fit). Fits from before it hand bagpipes vacuum wavelengths and have
no ``frame``. Callers always pass vacuum wavelengths; calib_factor moves them.

So data ~ model / calib, i.e. the flux-calibrated spectrum is ``data * calib``: an
emission-line flux measured on the uncalibrated MUSE spectrum is calibrated by
multiplying it by calib(lam_line).

sed_products writes calib_samples.npz with:
    coefs   (n_samples, order + 1)  Chebyshev coefficients, one row per posterior sample
    domain  (2,)                    [w0, w1], Angstrom in ``frame``
    medium  str                     "vacuum": the wavelengths calib_factor takes
    frame   str                     "air_rest" (absent: the domain is vacuum)
    z       float                   the fit's redshift (with ``frame``)
Kept importable under Python 3.7.
"""

import numpy as np
from numpy.polynomial.chebyshev import chebval

from markhor import lines


def to_unit_interval(wave, domain):
    w0, w1 = float(domain[0]), float(domain[1])
    return 2.0 * (np.asarray(wave, dtype=float) - (w0 + (w1 - w0) / 2.0)) / (w1 - w0)


def calib_factor(coefs, domain, wave_vac, frame=None, z=None):
    """calib(lambda) for every sample: shape (n_samples, n_wave).

    ``wave_vac`` is vacuum Angstrom; with ``frame`` "air_rest" it is moved to bagpipes'
    model frame at ``z`` (the frame of ``domain``) first. Without ``frame``, ``wave_vac`` is
    taken to be in the domain's frame as it is.
    """
    coefs = np.atleast_2d(np.asarray(coefs, dtype=float))
    wave = np.atleast_1d(np.asarray(wave_vac, dtype=float))
    if frame == "air_rest":
        wave = np.atleast_1d(lines.vac_to_model(wave, z))
    elif frame is not None:
        raise ValueError("unknown calib frame {!r}".format(frame))
    x = to_unit_interval(wave, domain)
    # chebval with a 2-D coefficient array evaluates column-wise: c[k, j] is the k-th
    # coefficient of polynomial j, so pass coefs.T and get (n_samples, n_wave).
    return chebval(x, coefs.T, tensor=True)


def load_calib(path):
    """(coefs, domain, frame): pass ``**frame`` to calib_factor with vacuum wavelengths."""
    with np.load(str(path), allow_pickle=False) as d:
        coefs = np.array(d["coefs"], dtype=float)
        domain = np.array(d["domain"], dtype=float)
        medium = str(d["medium"]) if "medium" in d.files else "vacuum"
        frame = {}
        if "frame" in d.files:
            frame = {"frame": str(d["frame"]), "z": float(d["z"])}
    if medium != "vacuum":
        raise ValueError("calib samples must be defined in vacuum wavelengths")
    return coefs, domain, frame


def domain_vac(domain, frame):
    """The calibration domain in observed vacuum Angstrom."""
    if frame.get("frame") == "air_rest":
        return np.asarray(lines.model_to_vac(np.asarray(domain, dtype=float), frame["z"]), dtype=float)
    return np.asarray(domain, dtype=float)
