"""The single cosmology every stage uses, chosen by the target's `cosmology` key.

Kept importable under Python 3.7.
"""

import re

import astropy.units as u

_CACHE = {}


def get_cosmology(spec="FlatLambdaCDM(H0=70, Om0=0.3)"):
    """Return an astropy cosmology from a config string.

    Accepts ``FlatLambdaCDM(H0=.., Om0=..)`` or the name of an astropy realization
    (e.g. ``Planck18``).
    """
    spec = str(spec).strip()
    if spec in _CACHE:
        return _CACHE[spec]
    m = re.match(r"FlatLambdaCDM\(\s*H0\s*=\s*([0-9.]+)\s*,\s*Om0\s*=\s*([0-9.]+)\s*\)$", spec)
    if m:
        from astropy.cosmology import FlatLambdaCDM
        cosmo = FlatLambdaCDM(H0=float(m.group(1)), Om0=float(m.group(2)))
    else:
        import astropy.cosmology as ac
        if not hasattr(ac, spec):
            raise ValueError("unknown cosmology '{}'".format(spec))
        cosmo = getattr(ac, spec)
    _CACHE[spec] = cosmo
    return cosmo


def kpc_per_arcsec(cosmo, z):
    return cosmo.kpc_proper_per_arcmin(z).to(u.kpc / u.arcsec).value


def arcsec_per_kpc(cosmo, z):
    return 1.0 / kpc_per_arcsec(cosmo, z)


def luminosity_distance_cm(cosmo, z):
    return cosmo.luminosity_distance(z).to(u.cm).value


def flux_to_luminosity(cosmo, z, flux_cgs):
    """erg/s/cm^2 -> erg/s."""
    import numpy as np
    d = luminosity_distance_cm(cosmo, z)
    return 4.0 * np.pi * d ** 2 * np.asarray(flux_cgs, dtype=float)
