"""markhor batch: many target files at once (the generic part of markhor.batch)."""

import io

import numpy as np
import pytest
import yaml

from markhor import batch as B
from markhor import cli
from markhor.config import Settings


def write_target(directory, name, target_name=None):
    directory.mkdir(parents=True, exist_ok=True)
    wave = np.linspace(4000.0, 6000.0, 50)
    np.savetxt(str(directory / "g.txt"), np.column_stack([wave, np.ones(50)]))
    (directory / "phot.csv").write_text("band,fnu_ujy,fnu_ujy_err,a_lambda\ng,1.0,0.1,0.0\n")
    cfg = {"target": {"name": target_name or name, "ra": 1.0, "dec": 2.0, "z": 0.1},
           "paths": {"data_dir": str(directory)},
           "photometry_source": "table", "phot_table": {"file": "phot.csv"}, "spectrum_source": "none",
           "bagpipes": {"use_spectrum": False, "photometry": "flux"},
           "bands": [{"key": "g", "filter_curve": "g.txt"}]}
    path = directory / (name + ".yaml")
    path.write_text(yaml.safe_dump(cfg))
    return path


def settings(tmp_path):
    return Settings({"envs": {}, "output_root": str(tmp_path / "runs"), "read_only_roots": []},
                    tmp_path / "settings.yaml")


def test_target_files_from_files_and_directories(tmp_path):
    a = write_target(tmp_path / "t", "a")
    b = write_target(tmp_path / "t" / "sub", "b")
    assert B.target_files([tmp_path / "t"]) == [a.resolve(), b.resolve()]
    assert B.target_files([a, tmp_path / "t"]) == [a.resolve(), b.resolve()]      # each file once
    with pytest.raises(ValueError, match="no such target"):
        B.target_files([tmp_path / "missing.yaml"])
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no \\*.yaml"):
        B.target_files([tmp_path / "empty"])


def test_jobs_are_labelled_by_target_name_and_duplicates_refused(tmp_path):
    a = write_target(tmp_path / "t", "a")
    b = write_target(tmp_path / "t", "b", target_name="a")
    bad = tmp_path / "t" / "bad.yaml"
    bad.write_text("target: {name: x}\n")
    jobs = B.build_jobs_from_targets([a, b, bad], settings(tmp_path), tmp_path, stamp="S", dry_run=True)
    assert [j.name for j in jobs] == ["a", "a", "bad"]
    assert jobs[0].error is None and jobs[0].cmd[-1] == "--dry-run" and str(a) in jobs[0].cmd
    assert jobs[0].log_path == tmp_path / "runs" / "a" / "run_S.log"
    assert "is also that of" in jobs[1].error
    assert jobs[2].error.startswith("config error")
    assert all(j.title == "markhor batch run" for j in jobs)
    assert B.status_table(jobs).split()[0] == "target"
    assert B.summary_table(jobs).splitlines()[1].split()[0] == "target"


def test_dry_run_reports_what_would_run(tmp_path, monkeypatch):
    a = write_target(tmp_path / "t", "a")
    s = tmp_path / "settings.yaml"
    s.write_text("output_root: {}\n".format(tmp_path / "runs"))
    monkeypatch.setenv("MARKHOR_SETTINGS", str(s))
    out = io.StringIO()
    jobs = B.build_jobs_from_targets([a], settings(tmp_path), tmp_path, dry_run=True)
    jobs[0].env["MARKHOR_SETTINGS"] = str(s)
    rc = B.run_jobs(jobs, 1, interval=0, out=out, dry_run=True)
    text = out.getvalue()
    assert rc == 0, text
    assert "markhor batch run: 1 target(s), 1 at a time (dry run)" in text
    assert "would run: photometry" in text
    assert "astrometry" not in jobs[0].ran                       # n/a for a table target


def test_batch_command_is_on_the_command_line(tmp_path, capsys, monkeypatch):
    a = write_target(tmp_path / "t", "a")
    s = tmp_path / "settings.yaml"
    s.write_text("output_root: {}\n".format(tmp_path / "runs"))
    monkeypatch.setenv("MARKHOR_SETTINGS", str(s))
    monkeypatch.setattr("markhor.config.SETTINGS_PATH", s)
    assert cli.main(["batch", "status", str(a)]) == 0
    out = capsys.readouterr().out
    assert "target" in out and "photometry" in out
    row = [line for line in out.splitlines() if line.strip().startswith("a ")][0]
    assert "n/a" in row and "-" in row                           # astrometry n/a, nothing run yet
    assert cli.main(["batch", "run", str(tmp_path / "nowhere")]) == 2
