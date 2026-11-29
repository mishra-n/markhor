"""Run the stage DAG for a target, each stage in its own interpreter, skipping fresh ones.

A run holds an exclusive lock on <output_root>/<target>/.lock (``TargetLock``), so a manual
``markhor run`` and a ``markhor sample run`` of the same target cannot write the same stage
directories at once: the second one stops at once with a message naming the holder.
"""

import errno
import fcntl
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from markhor.config import load_config, load_settings
from markhor.layout import Layout, guard_write
from markhor.manifest import code_hash, freshness, now, read_manifest
from markhor.registry import (STAGES, applicable, config_keys, downstream_closure, get_stage,
                              na_reason, upstream_closure)
from markhor.stage import stage_code_files, stage_inputs

LOCK_NAME = ".lock"
EXIT_LOCKED = 3          # `markhor run` exit code when another run holds the target's lock
NOT_APPLICABLE = "n/a"   # status of a stage with nothing to do for the target (registry.applicable)


class TargetLocked(RuntimeError):
    pass


def _describe_holder(text):
    try:
        h = json.loads(text)
    except ValueError:
        return text.strip() or "holder unknown"
    return "pid {} on {}, started {} ({})".format(
        h.get("pid", "?"), h.get("host", "?"), h.get("started", "?"), " ".join(h.get("argv") or []))


class TargetLock(object):
    """Exclusive, non-blocking ``fcntl.flock`` on <output_root>/<target>/.lock.

    The kernel drops the lock when the holding process exits, however it exits, so a crashed
    run never leaves a stale lock behind. While held, the file records the holder's pid, host,
    start time and command line for the message a second run prints.
    """

    def __init__(self, layout):
        self.name = layout.name
        self.path = guard_write(Path(layout.root) / LOCK_NAME, layout)
        self._fh = None

    def acquire(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(str(self.path), "a+")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (IOError, OSError) as exc:
            if exc.errno not in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
                fh.close()
                raise
            fh.seek(0)
            holder = _describe_holder(fh.read())
            fh.close()
            raise TargetLocked(
                "target {} is locked by another markhor run: {}. Lock file: {}. Wait for that run "
                "to finish, or stop it; the lock is released when its process exits.".format(
                    self.name, holder, self.path))
        fh.seek(0)
        fh.truncate()
        fh.write(json.dumps({"pid": os.getpid(), "host": socket.gethostname(), "started": now(),
                             "argv": [sys.executable] + sys.argv}) + "\n")
        fh.flush()
        self._fh = fh
        return self

    def release(self):
        fh, self._fh = self._fh, None
        if fh is None:
            return
        try:
            fh.seek(0)
            fh.truncate()
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            fh.close()

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *exc):
        self.release()
        return False


def lock_holder(layout):
    """Description of the process holding the target's lock, or None if it is free."""
    path = Path(layout.root) / LOCK_NAME
    if not path.is_file():
        return None
    with open(str(path)) as fh:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
        except (IOError, OSError) as exc:
            if exc.errno not in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
                raise
            return _describe_holder(fh.read())
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    return None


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
    manifest = read_manifest(layout.manifest(name, create_dir=False))
    if not applicable(name, cfg):
        return manifest, True, NOT_APPLICABLE, False
    fresh, reason = freshness(manifest, cfg.section_hash(config_keys(name, cfg)),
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
    if dry_run:                      # writes nothing, so it neither needs nor takes the lock
        holder = lock_holder(layout)
        if holder:
            print("  note: a markhor run of this target is in progress ({})".format(holder))
        return _run_stages(names, cfg, settings, layout, force, dry_run, keep_going)
    try:
        lock = TargetLock(layout).acquire()
    except TargetLocked as exc:
        print("markhor: {}".format(exc), file=sys.stderr)
        return EXIT_LOCKED
    try:
        return _run_stages(names, cfg, settings, layout, force, dry_run, keep_going)
    finally:
        lock.release()


def _run_stages(names, cfg, settings, layout, force, dry_run, keep_going):
    failed, blocked = [], set()
    would_run = set()                # dry run: stages reported as running (their products would change)
    for name in names:
        spec = get_stage(name)
        if failed and not keep_going:
            print("  {:<13} skipped (an earlier stage failed)".format(name))
            continue
        if any(d in failed or d in blocked for d in spec.deps):
            # blocked: under --keep-going a stage whose dependency failed or was itself skipped
            # must not run on that dependency's stale products, nor must anything after it
            blocked.add(name)
            print("  {:<13} skipped (dependency failed)".format(name))
            continue
        if not applicable(name, cfg):
            print("  {:<13} n/a ({})".format(name, na_reason(name, cfg)))
            if not dry_run:
                _record_not_applicable(name, cfg, layout)
            continue
        _, fresh, reason, code_changed = stage_state(name, cfg, settings, layout)
        if dry_run and fresh and not force:
            # nothing has run, so this stage still looks fresh; in a real run its inputs change as
            # soon as a stage it depends on reruns
            rerun = [d for d in spec.deps if d in would_run]
            if rerun:
                fresh, reason = False, "input changes: {} reruns".format(", ".join(rerun))
        if fresh and not force:
            note = " (stage code changed since; use --force to rerun)" if code_changed else ""
            print("  {:<13} fresh, skipped{}".format(name, note))
            continue
        why = "forced" if force else reason
        print("  {:<13} {} [{} env] ({})".format(name, "would run" if dry_run else "running", spec.env, why))
        if dry_run:
            would_run.add(name)
            continue
        rc = _launch(name, cfg, settings, layout)
        if rc != 0:
            failed.append(name)
            print("  {:<13} FAILED (exit {}) -- see {}".format(name, rc, layout.log(name)))
    return 1 if failed else 0


def _record_not_applicable(name, cfg, layout):
    """An n/a manifest for a stage with nothing to do for this target, and no products: any left
    from an earlier configuration (e.g. a spectrum since withdrawn) would be read downstream."""
    from markhor.layout import PRODUCTS
    from markhor.manifest import write_manifest
    removed = False
    for key in sorted(PRODUCTS[name]):
        p = layout.product(name, key, create_dir=False)
        if p.is_file():
            guard_write(p, layout).unlink()
            removed = True
    old = read_manifest(layout.manifest(name))
    if (not removed and old and old.get("status") == NOT_APPLICABLE
            and old.get("reason") == na_reason(name, cfg)
            and str(old.get("config_file")) == str(cfg.source)):
        return                       # already recorded: a rerun leaves the manifest and its time alone
    write_manifest(layout.manifest(name), {
        "stage": name, "target": cfg.name, "config_file": cfg.source, "status": NOT_APPLICABLE,
        "reason": na_reason(name, cfg), "started": now(),
        "finished": now(), "seconds": 0.0, "outputs": []})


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
    holder = lock_holder(layout)
    if holder:
        print("  running now: {}".format(holder))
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
            if pc and cfg.photometry.peg.reference is not None:
                print("      peg check: {}".format(pc.get("verdict", pc)))
    return 0
