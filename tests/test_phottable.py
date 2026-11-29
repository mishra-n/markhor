"""photometry_source: table -- ready fluxes instead of images (markhor.phottable)."""

import math

import numpy as np
import pytest
import yaml

from markhor import phottable as PT
from markhor import registry
from markhor.config import ConfigError, Settings, load_config
from markhor.context import Context
from markhor.layout import Layout


def write_curve(path, lo, hi):
    wave = np.linspace(lo - 200.0, hi + 200.0, 200)
    trans = ((wave > lo) & (wave < hi)).astype(float)
    np.savetxt(str(path), np.column_stack([wave, trans]))
    return path


def write_table(path, text):
    path.write_text(text)
    return path


def write_target(tmp_path, table="phot.csv", bands=None, **sections):
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    write_curve(data / "g.txt", 4000.0, 5400.0)
    write_curve(data / "r.txt", 5600.0, 7000.0)
    cfg = {
        "target": {"name": "TAB", "ra": 10.0, "dec": -5.0, "z": 0.2},
        "paths": {"data_dir": str(data)},
        "photometry_source": "table",
        "phot_table": {"file": table},
        "spectrum_source": "none",
        "bagpipes": {"use_spectrum": False, "photometry": "flux"},
        "bands": bands if bands is not None else [{"key": "g", "filter_curve": "g.txt", "a_lambda": 0.10},
                                                  {"key": "r", "filter_curve": "r.txt"}],
    }
    for key, value in sections.items():
        if isinstance(value, dict):
            cfg.setdefault(key, {}).update(value)
        else:
            cfg[key] = value
    path = tmp_path / "TAB.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path, data


def make_ctx(tmp_path, target, stage):
    settings = Settings({"envs": {}, "output_root": str(tmp_path / "runs"), "read_only_roots": []},
                        tmp_path / "settings.yaml")
    cfg = load_config(target)
    return Context(cfg, settings, Layout(cfg, settings), stage)


# ---------------------------------------------------------------------------
# the table
# ---------------------------------------------------------------------------

def test_read_table_fluxes_magnitudes_and_comments(tmp_path):
    p = write_table(tmp_path / "t.csv",
                    "# a comment\nBand, fnu_ujy, fnu_ujy_err, mag_ab, mag_ab_err, a_lambda, note\n"
                    "g, 2.0, 0.1, , , 0.05, first\n"
                    "r, , , 23.9, 0.1, ,\n")
    rows = PT.read_table(p)
    assert [r["band"] for r in rows] == ["g", "r"]
    assert rows[0]["fnu_ujy"] == 2.0 and rows[0]["a_lambda"] == 0.05 and rows[0]["note"] == "first"
    assert rows[1]["fnu_ujy"] is None and rows[1]["mag_ab"] == 23.9 and rows[1]["a_lambda"] is None


@pytest.mark.parametrize("text, message", [
    ("", "no header"),
    ("fnu_ujy,fnu_ujy_err\n1,0.1\n", "no 'band' column"),
    ("band,fnu_ujy\ng,1\n", "needs fnu_ujy and fnu_ujy_err"),
    ("band,fnu_ujy,fnu_ujy_err\ng,1,0.1\ng,2,0.1\n", "more than one row"),
    ("band,fnu_ujy,fnu_ujy_err\ng,abc,0.1\n", "not a number"),
])
def test_read_table_errors(tmp_path, text, message):
    p = write_table(tmp_path / "t.csv", text)
    with pytest.raises(PT.PhotTableError, match=message):
        PT.read_table(p)


def test_flux_and_magnitude_agree():
    row = {"band": "g", "fnu_ujy": None, "fnu_ujy_err": None, "mag_ab": 23.9, "mag_ab_err": 0.1, "a_lambda": None}
    f, fe, m, me, source = PT.flux_and_mag(row)
    assert source == "mag" and f == pytest.approx(1.0) and fe == pytest.approx(0.1 * math.log(10) / 2.5)
    back = PT.flux_and_mag(dict(row, fnu_ujy=f, fnu_ujy_err=fe))
    assert back[4] == "flux" and back[2] == pytest.approx(23.9) and back[3] == pytest.approx(0.1)
    # a non-detection keeps its flux and has no magnitude
    f, fe, m, me, _ = PT.flux_and_mag(dict(row, fnu_ujy=-0.2, fnu_ujy_err=0.3))
    assert f == -0.2 and math.isnan(m) and math.isnan(me)
    with pytest.raises(PT.PhotTableError, match="must be > 0"):
        PT.flux_and_mag(dict(row, fnu_ujy=1.0, fnu_ujy_err=0.0))


# ---------------------------------------------------------------------------
# config and registry
# ---------------------------------------------------------------------------

def test_table_target_needs_no_image_segmap_or_cube(tmp_path):
    target, _ = write_target(tmp_path)
    cfg = load_config(target)
    assert registry.photometry_source(cfg) == "table"
    assert [b.image for b in cfg.bands_list] == [None, None]
    assert cfg.band("g").filter_curve.endswith("g.txt")
    assert not registry.applicable("astrometry", cfg)
    assert registry.na_reason("astrometry", cfg) == "photometry_source table"
    assert registry.applicable("photometry", cfg) and registry.applicable("figure", cfg)


def test_table_keys_are_hashed_only_by_a_table_target(tmp_path):
    target, data = write_target(tmp_path)
    cfg = load_config(target)
    for name in registry.STAGES:
        keys = registry.config_keys(name, cfg)
        assert ("phot_table" in keys) == (name in registry.PHOTOMETRY_SOURCE_STAGES), name
    inputs = registry.external_inputs("photometry", cfg, Settings({"output_root": str(tmp_path)}, None))
    assert inputs == [str(data / "phot.csv")]


@pytest.mark.parametrize("sections, message", [
    ({"phot_table": {"file": None}}, "needs phot_table.file"),
    ({"spectrum_source": "muse", "muse": {"cube": "cube.fits"}}, "goes with spectrum_source"),
    ({"photometry_source": "catalogue"}, "must be 'images' or 'table'"),
    ({"photometry": {"peg": {"reference": "g"}}}, "peg.reference: null"),
])
def test_table_target_validation(tmp_path, sections, message):
    target, _ = write_target(tmp_path, **sections)
    with pytest.raises(ConfigError, match=message):
        load_config(target)


def test_a_table_band_still_needs_its_filter_curve(tmp_path):
    target, _ = write_target(tmp_path, bands=[{"key": "g"}])
    with pytest.raises(ConfigError, match="missing 'filter_curve'"):
        load_config(target)


# ---------------------------------------------------------------------------
# the stage
# ---------------------------------------------------------------------------

def test_photometry_stage_writes_the_image_schema(tmp_path):
    import pandas as pd
    from markhor.stages import photometry as S
    target, data = write_target(tmp_path)
    write_table(data / "phot.csv", "band,fnu_ujy,fnu_ujy_err,a_lambda,note\n"
                                   "g,2.0,0.1,,blue\nr,4.0,0.2,0.04,\ni,9.0,0.3,0.0,\n")
    ctx = make_ctx(tmp_path, target, "photometry")
    summary = S.run(ctx)
    assert summary["method"] == "table" and summary["dereddened"] is False
    t = pd.read_csv(str(ctx.product("table")))
    assert list(t.columns) == S.COLUMNS and list(t["band"]) == ["g", "r"]       # i is not a band of the target
    g, r = t.iloc[0], t.iloc[1]
    assert g["a_lambda"] == pytest.approx(0.10) and g["a_lambda_source"] == "config"
    assert r["a_lambda"] == pytest.approx(0.04) and r["a_lambda_source"] == "table"
    assert g["fnu_dered_ujy"] == pytest.approx(2.0 * 10 ** 0.04)
    assert g["mag_ab"] == pytest.approx(23.9 - 2.5 * math.log10(2.0))
    assert g["mag_ab_dered"] == pytest.approx(g["mag_ab"] - 0.10)
    assert g["method"] == "table" and "blue" in g["note"]
    assert np.isnan(g["npix"]) and np.isnan(g["seg_fnu_ujy"])


def test_a_dereddened_table_gets_no_extinction(tmp_path):
    import pandas as pd
    from markhor.stages import photometry as S
    target, data = write_target(tmp_path, phot_table={"dereddened": True})
    write_table(data / "phot.csv", "band,mag_ab,mag_ab_err\ng,23.0,0.05\nr,22.0,0.05\n")
    ctx = make_ctx(tmp_path, target, "photometry")
    S.run(ctx)
    t = pd.read_csv(str(ctx.product("table")))
    assert list(t["a_lambda"]) == [0.0, 0.0]
    assert np.allclose(t["fnu_dered_ujy"], t["fnu_ujy"])


def test_missing_band_and_missing_extinction_are_errors(tmp_path):
    from markhor.stages import photometry as S
    target, data = write_target(tmp_path)
    write_table(data / "phot.csv", "band,fnu_ujy,fnu_ujy_err\ng,2.0,0.1\n")
    with pytest.raises(PT.PhotTableError, match="no row for band"):
        S.run(make_ctx(tmp_path, target, "photometry"))
    write_table(data / "phot.csv", "band,fnu_ujy,fnu_ujy_err\ng,2.0,0.1\nr,4.0,0.2\n")
    with pytest.raises(PT.PhotTableError, match="no Galactic extinction"):
        S.run(make_ctx(tmp_path, target, "photometry"))


def test_phot_correct_reads_the_table_rows(tmp_path):
    """Photometry only (spectrum_source none): the table goes through phot_correct unchanged."""
    import pandas as pd
    from markhor.stages import phot_correct as PC
    from markhor.stages import photometry as S
    target, data = write_target(tmp_path)
    write_table(data / "phot.csv", "band,fnu_ujy,fnu_ujy_err,a_lambda\ng,2.0,0.1,0.1\nr,4.0,0.2,0.05\n")
    S.run(make_ctx(tmp_path, target, "photometry"))
    ctx = make_ctx(tmp_path, target, "phot_correct")
    PC.run(ctx)
    t = pd.read_csv(str(ctx.product("table")))
    assert list(t["band"]) == ["g", "r"]
    assert t["fnu_final_ujy"].iloc[0] == pytest.approx(2.0 * 10 ** 0.04)
