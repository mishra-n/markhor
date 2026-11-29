"""markhor.skymedium: the cube's wavelength medium from the sky lines in its variance."""

import numpy as np
import pytest
from astropy.io import fits

from markhor import lines as L
from markhor import skymedium as sm

DATES = ["2019-10-19T01:19:06.445", "2019-10-19T01:41:13.863", "2019-10-19T02:02:46.698"]


def _primary(rvcorr=None):
    h = fits.Header()
    h["RA"], h["DEC"] = 323.971631, -53.28175
    h["DATE-OBS"] = DATES[0]
    if rvcorr is not None:
        h["HIERARCH ESO PRO REC2 PARAM26 NAME"] = "rvcorr"
        h["HIERARCH ESO PRO REC2 PARAM26 VALUE"] = rvcorr
        for i, d in enumerate(DATES, 1):
            h["HIERARCH ESO DRS MUSE OFFSET{} DATE-OBS".format(i)] = d
    return h


def _cube(path, medium, v=0.0, ctype="AWAV"):
    nw, ny, nx = 1600, 12, 12
    wave = 5400.18 + 1.25 * np.arange(nw)
    stat = np.full((nw, ny, nx), 0.01, dtype=np.float32)
    f = 1.0 + v / L.C_KMS
    for s in sm.SKY_AIR:
        lam = (float(L.air_to_vac(s)) if medium == "vacuum" else s) * f
        stat += (0.5 * np.exp(-0.5 * ((wave - lam) / 1.0) ** 2)).astype(np.float32)[:, None, None]
    h = fits.Header()
    h["CTYPE3"], h["CRVAL3"], h["CD3_3"], h["CRPIX3"], h["CUNIT3"] = ctype, 5400.18, 1.25, 1.0, "Angstrom"
    return h, stat


def _write(path, primary, h, stat):
    fits.HDUList([fits.PrimaryHDU(header=primary), fits.ImageHDU(np.ones_like(stat), header=h, name="DATA"),
                  fits.ImageHDU(stat, header=h, name="STAT")]).writeto(str(path))


@pytest.mark.parametrize("medium", ["vacuum", "air"])
def test_measure_with_barycentric_correction(tmp_path, medium):
    v = sm.frame_velocity(_primary("bary"))[0]
    h, stat = _cube(tmp_path, medium, v=v)
    _write(tmp_path / "c.fits", _primary("bary"), h, stat)
    res = sm.measure(tmp_path / "c.fits")
    assert res["medium"] == medium and res["header_medium"] == "air" and res["n_lines"] == 5
    good, other = (res["resid_vac"], res["resid_air"]) if medium == "vacuum" else (res["resid_air"], res["resid_vac"])
    assert abs(good) < 0.1 and abs(other) > 1.0
    assert ("which is wrong" in sm.describe(res)) == (medium == "vacuum")


def test_no_sky_lines_is_inconclusive(tmp_path):
    h, stat = _cube(tmp_path, "vacuum")
    _write(tmp_path / "c.fits", _primary(), h, np.full_like(stat, 0.01))
    with pytest.raises(sm.MediumError):
        sm.measure(tmp_path / "c.fits")
