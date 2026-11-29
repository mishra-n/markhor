"""slit.format: table -- any 1-D spectrum as a FITS table or a text file (markhor.slitspec)."""

import numpy as np
import pytest
from astropy.io import fits

from markhor import slitspec as SS


def spectrum(n=3000, seed=3):
    rng = np.random.RandomState(seed)
    wave = 5000.0 + 1.2 * np.arange(n)
    flux = 5.0 + 0.001 * (wave - 5000.0) + rng.normal(0.0, 0.2, n)
    return wave, flux, np.full(n, 0.2)


def write_fits(path, columns):
    cols = [fits.Column(name=k, format="D", array=np.asarray(v, dtype=float)) for k, v in columns.items()]
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols)]).writeto(str(path))
    return path


def test_fits_table_columns_in_any_case(tmp_path):
    wave, flux, err = spectrum()
    p = write_fits(tmp_path / "s.fits", {"Wave": wave, "FLUX": flux, "err": err, "MASK": np.ones(wave.size)})
    spec = SS.read({"file": str(p), "format": "table"})
    assert np.allclose(spec["wave"], wave) and np.allclose(spec["flux"], flux) and np.allclose(spec["err"], err)
    assert spec["tool_good"].all() and spec["sky"] is None


def test_loglam_and_inverse_variance(tmp_path):
    wave, flux, err = spectrum()
    ivar = 1.0 / err ** 2
    ivar[:10] = 0.0                                   # no weight
    p = write_fits(tmp_path / "s.fits", {"loglam": np.log10(wave), "flux": flux, "ivar": ivar})
    spec = SS.read_table(p)
    assert np.allclose(spec["wave"], wave)
    assert np.all(spec["err"][:10] == 0.0) and np.allclose(spec["err"][10:], err[10:])


@pytest.mark.parametrize("sep", [" ", ","])
def test_text_table(tmp_path, sep):
    wave, flux, err = spectrum(n=400)
    lines = ["# a 1-D spectrum", sep.join(["wavelength", "flux", "error"])]
    lines += [sep.join("{:.6f}".format(v) for v in row) for row in zip(wave, flux, err)]
    p = tmp_path / "s.txt"
    p.write_text("\n".join(lines) + "\n")
    spec = SS.read_table(p)
    assert np.allclose(spec["wave"], wave) and np.allclose(spec["flux"], flux, atol=1e-5)


def test_table_errors(tmp_path):
    wave, flux, err = spectrum(n=50)
    p = write_fits(tmp_path / "a.fits", {"wave": wave, "flux": flux})
    with pytest.raises(SS.SlitError, match="needs a wavelength column"):
        SS.read_table(p)
    p = write_fits(tmp_path / "b.fits", {"wave": wave[::-1], "flux": flux, "err": err})
    with pytest.raises(SS.SlitError, match="must increase"):
        SS.read_table(p)
    q = tmp_path / "c.txt"
    q.write_text("1 2 3\n4 5 6\n")
    with pytest.raises(SS.SlitError):
        SS.read_table(q)


def test_another_instrument_needs_only_its_lsf(tmp_path):
    wave, flux, err = spectrum()
    spec = {"wave": wave, "flux": flux, "err": err, "model": None, "raw": None, "rawerr": None, "sky": None,
            "tool_good": None, "header": {}}
    slit = {"format": "table", "instrument": None, "medium": "vacuum", "flux": "absolute", "lsf_fwhm": 2.5,
            "lsf_floor": 1.0}
    res = SS.prepare(spec, slit, 0.2, 10.0, -5.0)
    keys = dict((k, v) for k, v, _ in res["keys"])
    assert keys["LSFSRC"] == "config" and keys["LSF"] == "fwhm_poly:2.5000,0.00000"
    assert keys["TRUSTLO"] == pytest.approx(wave[0]) and keys["TRUSTHI"] == pytest.approx(wave[-1])
    assert res["use"].sum() > 0.95 * wave.size
    with pytest.raises(SS.SlitError, match="unknown slit.instrument"):
        SS.prepare(spec, dict(slit, lsf_fwhm=None), 0.2, 10.0, -5.0)


def test_a_table_is_moved_to_the_heliocentric_frame_only_when_its_header_names_the_site():
    """A table from any instrument is not assumed to come from one observatory: with a date but no
    site in the header it is taken as given (a survey spectrum is already heliocentric)."""
    wave, flux, err = spectrum()
    base = {"wave": wave, "flux": flux, "err": err, "model": None, "raw": None, "rawerr": None, "sky": None,
            "tool_good": None}
    slit = {"format": "table", "instrument": None, "medium": "vacuum", "flux": "absolute", "lsf_fwhm": 2.5,
            "lsf_floor": 1.0, "heliocentric": "auto"}
    date = {"DATE-OBS": "2020-03-01", "UT-TIME": "03:00:00"}
    keys = dict((k, v) for k, v, _ in SS.prepare(dict(base, header=dict(date)), slit, 0.2, 10.0, -5.0)["keys"])
    assert keys["HELIOCOR"] is False and keys["HELIOVEL"] == 0.0
    site = dict(date, SITELONG=-111.6, SITELAT=31.96, SITEALT=2100.0)
    keys = dict((k, v) for k, v, _ in SS.prepare(dict(base, header=site), slit, 0.2, 10.0, -5.0)["keys"])
    assert keys["HELIOCOR"] is True and 1.0 < abs(keys["HELIOVEL"]) < 31.0
    keys = dict((k, v) for k, v, _ in SS.prepare(dict(base, header=site), dict(slit, heliocentric="none"),
                                                  0.2, 10.0, -5.0)["keys"])
    assert keys["HELIOCOR"] is False
    # the named formats keep their fallback site: a date is enough
    named = {"instrument": "LDSS3", "medium": "vacuum", "flux": "relative", "heliocentric": "auto"}
    wave2, flux2, err2 = spectrum(n=4200)
    spec = dict(base, wave=wave2, flux=flux2, err=err2, header=dict(date))
    keys = dict((k, v) for k, v, _ in SS.prepare(spec, named, 0.2, 10.0, -5.0)["keys"])
    assert keys["HELIOCOR"] is True


def test_known_instruments_are_unchanged():
    wave, flux, err = spectrum(n=4200)
    spec = {"wave": wave, "flux": flux, "err": err, "model": None, "raw": None, "rawerr": None, "sky": None,
            "tool_good": None, "header": {}}
    res = SS.prepare(spec, {"instrument": "LDSS3", "medium": "vacuum", "flux": "relative"}, 0.2, 10.0, -5.0)
    keys = dict((k, v) for k, v, _ in res["keys"])
    assert (keys["TRUSTLO"], keys["TRUSTHI"]) == SS.INSTRUMENTS["LDSS3"]["trusted"]
    assert keys["LSFSRC"] == "nominal" and keys["LSFMEAS"] == "fwhm_poly:10.0000,0.00000"
