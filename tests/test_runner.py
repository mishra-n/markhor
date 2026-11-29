"""The runner and the command line: what a dry run reports, n/a stages, configuration errors."""

import numpy as np
import yaml

from markhor import cli, runner
from markhor.config import Settings, load_config
from markhor.layout import Layout


def write_target(tmp_path, **sections):
    """A photometry-only table target (astrometry, spectrum and the line stages are n/a)."""
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    for key, lo, hi in (("g", 4000.0, 5400.0), ("r", 5600.0, 7000.0)):
        wave = np.linspace(lo - 200.0, hi + 200.0, 200)
        np.savetxt(str(data / (key + ".txt")), np.column_stack([wave, ((wave > lo) & (wave < hi)).astype(float)]))
    (data / "phot.csv").write_text("band,fnu_ujy,fnu_ujy_err,a_lambda\ng,1.0,0.1,0.1\nr,2.0,0.1,0.05\n")
    cfg = {
        "target": {"name": "RUN", "ra": 10.0, "dec": -5.0, "z": 0.2},
        "paths": {"data_dir": str(data)},
        "photometry_source": "table",
        "phot_table": {"file": "phot.csv"},
        "spectrum_source": "none",
        "bagpipes": {"use_spectrum": False, "photometry": "flux"},
        "bands": [{"key": "g", "filter_curve": "g.txt"}, {"key": "r", "filter_curve": "r.txt"}],
    }
    cfg.update(sections)
    path = tmp_path / "RUN.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path, data


def use_settings(tmp_path, monkeypatch):
    s = tmp_path / "settings.yaml"
    s.write_text("output_root: {}\n".format(tmp_path / "runs"))
    monkeypatch.setenv("MARKHOR_SETTINGS", str(s))
    return s


def test_relative_data_dir_is_read_from_the_target_files_folder(tmp_path, monkeypatch):
    """The stages run in their own folders, so a data_dir relative to the caller's working
    directory would not be found there."""
    target, data = write_target(tmp_path, paths={"data_dir": "data"})
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    cfg = load_config(target)
    assert cfg.paths.data_dir == str(data.resolve())
    assert cfg.phot_table.file == str(data.resolve() / "phot.csv")
    assert cfg.bands_list[0].filter_curve == str(data.resolve() / "g.txt")
    # an absolute data_dir is kept as written
    target, data = write_target(tmp_path)
    assert load_config(target).paths.data_dir == str(data)


def test_dry_run_follows_a_rerun_downstream(tmp_path, monkeypatch, capsys):
    """Nothing runs in a dry run, so the stages after a stale one still look fresh; the report must
    say that they rerun too."""
    target, _ = write_target(tmp_path)
    use_settings(tmp_path, monkeypatch)

    def state(name, cfg, settings, layout):
        stale = name == "photometry"
        return {}, not stale, "config changed" if stale else "fresh", False

    monkeypatch.setattr(runner, "stage_state", state)
    assert runner.run(str(target), dry_run=True) == 0
    out = capsys.readouterr().out
    assert "astrometry    n/a" in out and "linefit       n/a" in out
    assert "photometry    would run" in out and "(config changed)" in out
    assert "phot_correct  would run" in out and "(input changes: photometry reruns)" in out
    assert "sed_fit       would run" in out and "(input changes: phot_correct reruns)" in out
    assert "sed_products  would run" in out and "figure        would run" in out
    assert "fresh, skipped" not in out

    # with nothing stale, nothing is reported as running
    monkeypatch.setattr(runner, "stage_state", lambda *a: ({}, True, "fresh", False))
    assert runner.run(str(target), dry_run=True) == 0
    assert "would run" not in capsys.readouterr().out


def test_not_applicable_manifest_is_written_once(tmp_path, monkeypatch):
    target, _ = write_target(tmp_path)
    cfg = load_config(target)
    settings = Settings({"envs": {}, "output_root": str(tmp_path / "runs"), "read_only_roots": []},
                        tmp_path / "settings.yaml")
    layout = Layout(cfg, settings)
    runner._record_not_applicable("astrometry", cfg, layout)
    first = layout.manifest("astrometry").read_text()
    assert '"n/a"' in first
    monkeypatch.setattr(runner, "now", lambda: "LATER")
    runner._record_not_applicable("astrometry", cfg, layout)
    assert layout.manifest("astrometry").read_text() == first           # same reason: left alone
    monkeypatch.setattr(runner, "na_reason", lambda name, cfg: "another reason")
    runner._record_not_applicable("astrometry", cfg, layout)
    assert "another reason" in layout.manifest("astrometry").read_text()


def test_config_error_is_a_message_not_a_traceback(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text("target: {name: x, ra: 1.0, dec: 2.0, z: 0.1}\nnot_a_key: 1\n")
    assert cli.main(["show", str(bad)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("markhor: ") and "not_a_key" in err and "Traceback" not in err
