"""Filter curves and AB synthetic photometry.

Curves are read, never written. Conventions:

* AB magnitudes use photon-counting band averages,
  <f_nu> = int f_nu T dlam/lam / int T dlam/lam.
* The pivot wavelength lam_p = sqrt(int T lam dlam / int T dlam/lam) converts between
  f_nu and f_lambda for a band (this is what bagpipes' photometry uses).

Kept importable under Python 3.7.
"""

from pathlib import Path

import numpy as np

C_ANG_PER_S = 2.99792458e18

try:  # numpy >= 2 renamed trapz
    _trapz = np.trapezoid
except AttributeError:  # pragma: no cover
    _trapz = np.trapz


class Filter(object):
    def __init__(self, wave, trans, name=None, path=None):
        wave = np.asarray(wave, dtype=float)
        trans = np.asarray(trans, dtype=float)
        order = np.argsort(wave)
        self.wave = wave[order]
        self.trans = np.clip(trans[order], 0.0, None)
        self.name = name
        self.path = None if path is None else str(path)

    # ---- characteristic wavelengths ----------------------------------------
    @property
    def pivot(self):
        w, t = self._positive()
        return float(np.sqrt(_trapz(t * w, w) / _trapz(t / w, w)))

    @property
    def lam_eff(self):
        """Throughput-weighted mean wavelength, int T lam dlam / int T dlam."""
        w, t = self._positive()
        return float(_trapz(t * w, w) / _trapz(t, w))

    @property
    def width(self):
        """Equivalent width int T dlam / max T (Angstrom)."""
        w, t = self._positive()
        return float(_trapz(t, w) / t.max())

    @property
    def wave_range(self):
        w, t = self._positive()
        return float(w.min()), float(w.max())

    def _positive(self):
        keep = self.trans > 0
        return self.wave[keep], self.trans[keep]

    def at(self, wave):
        """Throughput interpolated onto ``wave`` (0 outside the curve)."""
        return np.interp(wave, self.wave, self.trans, left=0.0, right=0.0)

    # ---- synthetic photometry -------------------------------------------
    def mean_fnu(self, wave, fnu):
        """Photon-counting band-averaged f_nu of a spectrum given as f_nu(lambda)."""
        wave = np.asarray(wave, dtype=float)
        t = self.at(wave)
        den = _trapz(t / wave, wave)
        if den <= 0:
            return np.nan
        return float(_trapz(np.asarray(fnu, dtype=float) * t / wave, wave) / den)

    def mean_flambda_as_fnu(self, wave, flambda):
        """Band-averaged f_nu [erg/s/cm2/Hz] of an f_lambda [erg/s/cm2/A] spectrum."""
        wave = np.asarray(wave, dtype=float)
        fnu = np.asarray(flambda, dtype=float) * wave ** 2 / C_ANG_PER_S
        return self.mean_fnu(wave, fnu)

    def ab_mag(self, wave, flambda):
        """AB magnitude of an f_lambda [erg/s/cm2/A] spectrum; nan if non-positive or
        if the spectrum does not cover the band."""
        wave = np.asarray(wave, dtype=float)
        lo, hi = self.wave_range
        if wave.min() > lo or wave.max() < hi:
            return np.nan
        fnu = self.mean_flambda_as_fnu(wave, flambda)
        if not np.isfinite(fnu) or fnu <= 0:
            return np.nan
        return float(-2.5 * np.log10(fnu) - 48.60)

    def __repr__(self):
        return "Filter({}, pivot={:.1f} A)".format(self.name or self.path, self.pivot)


def load_filter(path, name=None):
    """Read a two-column (Angstrom, throughput) ASCII curve; '#' lines are comments."""
    path = Path(path)
    data = np.loadtxt(str(path), comments="#")
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError("{}: expected two columns (wavelength, throughput)".format(path))
    return Filter(data[:, 0], data[:, 1], name=name or path.stem, path=path)


def band_filters(cfg, keys=None):
    """{band key: Filter} for the target's bands (all, or ``keys`` in that order)."""
    keys = cfg.band_keys if keys is None else list(keys)
    return {k: load_filter(cfg.band(k).filter_curve, name=k) for k in keys}


def ab_mag_to_flambda(mag, mag_err, pivot):
    """AB mag (+ error) -> f_lambda (+ error) at the pivot wavelength [erg/s/cm2/A].

    Same conversion as the pre-markhor bagpipes driver (mags_to_flambda_ab).
    """
    mag = np.asarray(mag, dtype=float)
    mag_err = np.asarray(mag_err, dtype=float)
    pivot = np.asarray(pivot, dtype=float)
    f_nu = 10 ** (-0.4 * (mag + 48.6))
    f_nu_err = f_nu * np.log(10.0) * 0.4 * mag_err
    f_lam = f_nu * C_ANG_PER_S / pivot ** 2
    f_lam_err = f_nu_err * C_ANG_PER_S / pivot ** 2
    return f_lam, f_lam_err


def flambda_to_ab_mag(flambda, pivot):
    flambda = np.asarray(flambda, dtype=float)
    f_nu = flambda * np.asarray(pivot, dtype=float) ** 2 / C_ANG_PER_S
    with np.errstate(divide="ignore", invalid="ignore"):
        return -2.5 * np.log10(f_nu) - 48.6
