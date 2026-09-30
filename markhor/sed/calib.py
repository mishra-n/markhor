"""bagpipes' spectrophotometric calibration polynomial, evaluated outside bagpipes.

bagpipes (fitting/fitted_model.py) fits ``model / calib`` to the data, where
``calib = chebval(x, coefs)`` and x maps the fitted spectrum's wavelengths
[w0, w1] (the first and last pixel *after* masking, vacuum Angstrom) onto [-1, 1]:

    x = 2 (lam - (w0 + (w1 - w0)/2)) / (w1 - w0)

So data ~ model / calib, i.e. the flux-calibrated spectrum is ``data * calib``: an
emission-line flux measured on the uncalibrated MUSE spectrum is calibrated by
multiplying it by calib(lam_line).

sed_products writes calib_samples.npz with:
    coefs   (n_samples, order + 1)  Chebyshev coefficients, one row per posterior sample
    domain  (2,)                    [w0, w1], vacuum Angstrom
    medium  str                     "vacuum"
Kept importable under Python 3.7.
"""

import numpy as np
from numpy.polynomial.chebyshev import chebval


def to_unit_interval(wave, domain):
    w0, w1 = float(domain[0]), float(domain[1])
    return 2.0 * (np.asarray(wave, dtype=float) - (w0 + (w1 - w0) / 2.0)) / (w1 - w0)


def calib_factor(coefs, domain, wave_vac):
    """calib(lambda) for every sample: shape (n_samples, n_wave).

    ``wave_vac`` must be vacuum Angstrom (the medium bagpipes fitted in).
    """
    coefs = np.atleast_2d(np.asarray(coefs, dtype=float))
    x = to_unit_interval(np.atleast_1d(wave_vac), domain)
    # chebval with a 2-D coefficient array evaluates column-wise: c[k, j] is the k-th
    # coefficient of polynomial j, so pass coefs.T and get (n_samples, n_wave).
    return chebval(x, coefs.T, tensor=True)


def load_calib(path):
    with np.load(str(path), allow_pickle=False) as d:
        coefs = np.array(d["coefs"], dtype=float)
        domain = np.array(d["domain"], dtype=float)
        medium = str(d["medium"]) if "medium" in d.files else "vacuum"
    if medium != "vacuum":
        raise ValueError("calib samples must be defined in vacuum wavelengths")
    return coefs, domain
