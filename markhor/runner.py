"""Run the stage DAG for a target, each stage in its own interpreter, skipping fresh ones."""

import subprocess
import sys
import time
from pathlib import Path

from markhor.config import load_config, load_settings
from markhor.layout import Layout
from markhor.manifest import code_hash, freshness, read_manifest
from markhor.registry import STAGES, downstream_closure, get_stage, upstream_closure
from markhor.stage import stage_code_files, stage_inputs


def _select(stages=None, from_stage=None, until=None, with_deps=False):
    names = list(STAGES)
    if stages:
        for s in stages:
            get_stage(s)
        names = upstream_closure(stages) if with_deps else [n for n in STAGES if n in stages]
    if from_stage:
        keep = set(downstream_closure([from_stage]))
        names = [n for n in names if n in keep]
    if until:
        keep = set(upstream_closure([until]))
        names = [n for n in names if n in keep]
    return names


def stage_state(name, cfg, settings, layout):
    spec = get_stage(name)
    manifest = read_manifest(layout.manifest(name, create_dir=False))
    fresh, reason = freshness(manifest, cfg.section_hash(spec.config_keys),
                              stage_inputs(name, cfg, settings, layout))
    code_changed = (manifest is not None
                    and manifest.get("code_hash") != code_hash(stage_code_files(name)))
    return manifest, fresh, reason, code_changed


def run(target, stages=None, force=False, from_stage=None, until=None, with_deps=False,
        dry_run=False, keep_going=False):
    settings = load_settings()
    cfg = load_config(target)
    layout = Layout(cfg, settings)
    names = _select(stages, from_stage, until, with_deps)
    print("markhor: target {} -> {}".format(cfg.name, layout.root))

    failed = []
    for name in names:
        spec = get_stage(name)
        if failed and not keep_going:
            print("  {:<13} skipped (an earlier stage failed)".format(name))
            continue
        if any(d in failed for d in spec.deps):
            print("  {:<13} skipped (dependency failed)".format(name))
            continue
        _, fresh, reason, code_changed = stage_state(name, cfg, settings, layout)
        if fresh and not force:
            note = " (stage code changed since; use --force to rerun)" if code_changed else ""
            print("  {:<13} fresh, skipped{}".format(name, note))
            continue
        why = "forced" if force else reason
        print("  {:<13} running [{} env] ({})".format(name, spec.env, why))
        if dry_run:
            continue
        rc = _launch(name, cfg, settings, layout)
        if rc != 0:
            failed.append(name)
            print("  {:<13} FAILED (exit {}) -- see {}".format(name, rc, layout.log(name)))
    return 1 if failed else 0


def _launch(name, cfg, settings, layout):
    spec = get_stage(name)
    python = settings.python_for(spec.env)
    cmd = [python, "-u", "-m", "markhor.stage", name, str(cfg.source)]
    log_path = layout.log(name)
    t0 = time.time()
    with open(str(log_path), "w", buffering=1) as log:     # line-buffered: follow with tail -f
        log.write("$ {}\n".format(" ".join(cmd)))
        log.flush()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                env=settings.subprocess_env(python=python),
                                cwd=str(layout.stage_dir(name)),
                                universal_newlines=True, bufsize=1)
        for line in proc.stdout:
            log.write(line)
            sys.stdout.write("    " + line)
        rc = proc.wait()
    print("  {:<13} done in {:.0f} s (exit {})".format(name, time.time() - t0, rc))
    return rc


def status(target):
    settings = load_settings()
    cfg = load_config(target)
    layout = Layout(cfg, settings)
    print("markhor: target {} ({})".format(cfg.name, layout.root))
    print("  {:<13} {:<8} {:<20} {:>8}  {}".format("stage", "status", "finished", "seconds", "freshness"))
    for name in STAGES:
        manifest, fresh, reason, code_changed = stage_state(name, cfg, settings, layout)
        st = "-" if manifest is None else manifest.get("status", "?")
        fin = "" if manifest is None else manifest.get("finished", "")
        sec = "" if manifest is None else str(manifest.get("seconds", ""))
        note = reason + ("; stage code changed" if code_changed else "")
        print("  {:<13} {:<8} {:<20} {:>8}  {}".format(name, st, fin, sec, note))
        if manifest and manifest.get("status") == "failed":
            print("      error: {}".format(manifest.get("error")))
        if name == "phot_correct" and manifest and manifest.get("status") == "ok":
            pc = (manifest.get("summary") or {}).get("peg_check") or {}
            if pc:
                print("      peg check: {}".format(pc.get("verdict", pc)))
    return 0
