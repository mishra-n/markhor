"""``markhor sample run``: ``markhor run`` for many targets at once.

Every target runs as its own ``python -m markhor run <target.yaml> ...`` child in a thread
pool of ``--jobs`` workers (default: settings.yaml batch.jobs). Each child

- gets OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=1, so N parallel bagpipes fits do not
  oversubscribe the cores, and its own MPLCONFIGDIR (<output_root>/<name>/.mplconfig);
- writes everything it prints to <output_root>/<name>/run_<timestamp>.log;
- runs in its own session, so an interrupt stops its stage subprocesses too.

The runner's per-target lock (markhor.runner.TargetLock) makes a batch run and a manual run of
the same target exclude each other. Progress is read from the runner's own output lines
("  <stage> running [...]", "  <stage> FAILED ..."), printed as events, and summarised in a
table every ``interval`` seconds and at the end. The exit code is non-zero if any target failed.
"""

import datetime
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")

# markhor.runner output (two leading spaces; stage output is indented by four)
RUNNING_RE = re.compile(r"^  (\S+)\s+running \[")
DONE_RE = re.compile(r"^  (\S+)\s+done in (\d+) s \(exit (-?\d+)\)")
FAILED_RE = re.compile(r"^  (\S+)\s+FAILED \(exit (-?\d+)\)")
FRESH_RE = re.compile(r"^  (\S+)\s+fresh, skipped")
LOCKED_RE = re.compile(r"is locked by another markhor run")

EXIT_INTERRUPTED = 130


def _hms(seconds):
    if seconds is None:
        return ""
    seconds = int(round(seconds))
    return "{}:{:02d}:{:02d}".format(seconds // 3600, (seconds % 3600) // 60, seconds % 60)


def child_command(python, target, stages=None, with_deps=False, from_stage=None, until=None,
                  force=False, dry_run=False, keep_going=False):
    """The ``python -u -m markhor run`` command line for one target."""
    cmd = [str(python), "-u", "-m", "markhor", "run", str(target)]
    if stages:
        cmd += ["--stages"] + list(stages)
    if with_deps:
        cmd.append("--with-deps")
    if from_stage:
        cmd += ["--from", from_stage]
    if until:
        cmd += ["--until", until]
    for flag, on in (("--force", force), ("--dry-run", dry_run), ("--keep-going", keep_going)):
        if on:
            cmd.append(flag)
    return cmd


def child_env(settings, python, run_dir):
    """Environment of one child: settings.subprocess_env + one thread per library + MPLCONFIGDIR."""
    env = settings.subprocess_env(python=python)
    for var in THREAD_VARS:
        env[var] = "1"
    mpl = Path(run_dir) / ".mplconfig"
    mpl.mkdir(parents=True, exist_ok=True)
    env["MPLCONFIGDIR"] = str(mpl)
    env["PYTHONUNBUFFERED"] = "1"
    return env


class Job(object):
    """One target of a batch; its fields are updated by the worker thread as lines arrive."""

    def __init__(self, system, name, cmd, env, cwd, log_path, error=None):
        self.system = system
        self.name = name
        self.cmd = list(cmd or [])
        self.env = env
        self.cwd = cwd
        self.log_path = Path(log_path) if log_path else None
        self.error = error              # set before launch: the job fails without running
        self.state = "queued"           # queued | running | ok | failed | cancelled
        self.stage = None               # stage currently running
        self.ran = []                   # stages that ran (or would run, with --dry-run)
        self.fresh = []                 # stages skipped as fresh
        self.failed_stages = []
        self.rc = None
        self.pid = None
        self.proc = None
        self.t0 = None
        self.t1 = None
        self.tail = deque(maxlen=8)

    @property
    def elapsed(self):
        if self.t0 is None:
            return None
        return (self.t1 or time.time()) - self.t0

    @property
    def reason(self):
        """One line on why a failed job failed."""
        if self.error:
            return self.error
        if self.failed_stages:
            return "stage {} failed".format(", ".join(self.failed_stages))
        for line in reversed(self.tail):
            if line.strip():
                return line.strip()
        return "exit {}".format(self.rc)


class Printer(object):
    def __init__(self, out=None):
        self.out = out or sys.stdout
        self.lock = threading.Lock()

    def write(self, text):
        with self.lock:
            self.out.write(text if text.endswith("\n") else text + "\n")
            self.out.flush()

    def event(self, job, text):
        self.write("  {}  {:<20} {}".format(datetime.datetime.now().strftime("%H:%M:%S"), job.system, text))


def _parse(job, line, printer):
    m = RUNNING_RE.match(line)
    if m:
        job.stage = m.group(1)
        job.ran.append(job.stage)
        if "--dry-run" not in job.cmd:           # a dry run only lists them (summary)
            printer.event(job, "{} running".format(job.stage))
        return
    m = DONE_RE.match(line)
    if m:
        if m.group(3) == "0":
            printer.event(job, "{} done ({} s)".format(m.group(1), m.group(2)))
        job.stage = None
        return
    m = FAILED_RE.match(line)
    if m:
        job.failed_stages.append(m.group(1))
        printer.event(job, "{} FAILED (exit {}) -- log {}".format(m.group(1), m.group(2), job.log_path))
        return
    m = FRESH_RE.match(line)
    if m:
        job.fresh.append(m.group(1))


def run_job(job, printer, cancel):
    """Run one job to completion (worker thread)."""
    if cancel.is_set():
        job.state = "cancelled"
        return job
    job.t0 = time.time()
    if job.error:
        job.state, job.t1, job.rc = "failed", time.time(), None
        printer.event(job, "FAILED before start: {}".format(job.error))
        return job
    job.log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(job.log_path), "w", buffering=1) as log:
        log.write("# markhor sample run: {} ({})\n# started {}\n# cwd {}\n$ {}\n".format(
            job.system, job.name, datetime.datetime.now().isoformat(timespec="seconds"),
            job.cwd, " ".join(job.cmd)))
        try:
            proc = subprocess.Popen(job.cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    env=job.env, cwd=job.cwd, universal_newlines=True, bufsize=1,
                                    encoding="utf-8", errors="replace", start_new_session=True)
        except OSError as exc:
            job.error = "cannot start: {}".format(exc)
            job.state, job.t1 = "failed", time.time()
            log.write("# {}\n".format(job.error))
            printer.event(job, "FAILED: {}".format(job.error))
            return job
        job.proc, job.pid, job.state = proc, proc.pid, "running"
        if cancel.is_set():                  # interrupted while this one was starting
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except OSError:
                pass
        printer.event(job, "started (pid {}); log {}".format(proc.pid, job.log_path))
        for line in proc.stdout:
            log.write(line)
            job.tail.append(line.rstrip("\n"))
            _parse(job, line, printer)
        job.rc = proc.wait()
        job.t1 = time.time()
        log.write("# finished {} (exit {}, {})\n".format(
            datetime.datetime.now().isoformat(timespec="seconds"), job.rc, _hms(job.elapsed)))
    job.stage = None
    if cancel.is_set() and job.rc != 0:
        job.state = "cancelled"
    else:
        job.state = "ok" if job.rc == 0 else "failed"
    if job.state == "ok":
        printer.event(job, "finished ok ({})".format(_hms(job.elapsed)))
    else:
        printer.event(job, "{} (exit {}): {}".format(job.state.upper(), job.rc, job.reason))
    return job


def status_table(jobs):
    lines = ["  {:<20} {:<10} {:<14} {:>8}  {}".format("system", "state", "stage", "elapsed", "log")]
    for j in jobs:
        stage = j.stage or (j.failed_stages[0] if j.failed_stages else "")
        lines.append("  {:<20} {:<10} {:<14} {:>8}  {}".format(
            j.system, j.state, stage, _hms(j.elapsed), j.log_path or ""))
    return "\n".join(lines)


def summary_table(jobs, dry_run=False):
    ok = sum(1 for j in jobs if j.state == "ok")
    bad = [j for j in jobs if j.state != "ok"]
    head = "markhor sample run: {} ok, {} failed{}".format(
        ok, sum(1 for j in bad if j.state == "failed"),
        ", {} cancelled".format(sum(1 for j in bad if j.state == "cancelled"))
        if any(j.state == "cancelled" for j in bad) else "")
    lines = [head, "  {:<20} {:<9} {:<14} {:>8}  {}".format("system", "result", "failed stage", "elapsed", "log")]
    for j in jobs:
        failed = ",".join(j.failed_stages) if j.failed_stages else ("-" if j.state != "ok" else "")
        lines.append("  {:<20} {:<9} {:<14} {:>8}  {}".format(
            j.system, j.state if j.state != "failed" else "FAILED", failed, _hms(j.elapsed),
            j.log_path or ""))
        if j.state == "ok" and dry_run:
            lines.append("      would run: {}".format(", ".join(j.ran) or "nothing (all fresh)"))
        elif j.state == "ok" and (j.ran or j.fresh):
            lines.append("      ran: {}{}".format(", ".join(j.ran) or "-",
                                                    "; fresh: {}".format(len(j.fresh)) if j.fresh else ""))
        elif j.state != "ok":
            lines.append("      {}".format(j.reason))
    return "\n".join(lines)


def _terminate(jobs, grace=10.0):
    procs = [j.proc for j in jobs if j.proc is not None and j.proc.poll() is None]
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for p in procs:
            try:
                os.killpg(p.pid, sig)
            except OSError:
                pass
        t_end = time.time() + grace
        while time.time() < t_end and any(p.poll() is None for p in procs):
            time.sleep(0.2)
        if all(p.poll() is not None for p in procs):
            return


def run_jobs(jobs, n_jobs, interval=300.0, out=None, dry_run=False):
    """Run ``jobs`` with ``n_jobs`` workers; returns the exit code (0: all ok)."""
    printer = Printer(out)
    cancel = threading.Event()
    n_jobs = max(1, int(n_jobs))
    printer.write("markhor sample run: {} target(s), {} at a time{}".format(
        len(jobs), n_jobs, " (dry run)" if dry_run else ""))
    interrupted = False
    t_last = time.time()
    with ThreadPoolExecutor(max_workers=n_jobs) as pool:
        futures = [pool.submit(run_job, j, printer, cancel) for j in jobs]
        pending = set(futures)
        try:
            while pending:
                done, pending = wait(pending, timeout=1.0, return_when=FIRST_COMPLETED)
                for f in done:
                    f.result()                     # re-raise a worker bug here
                if interval and time.time() - t_last >= interval and pending:
                    t_last = time.time()
                    printer.write("  -- {} --\n{}".format(
                        datetime.datetime.now().strftime("%H:%M:%S"), status_table(jobs)))
        except KeyboardInterrupt:
            interrupted = True
            cancel.set()
            printer.write("markhor sample run: interrupted -- stopping the running targets")
            _terminate(jobs)
            wait(futures)
    for j in jobs:
        if j.state == "queued":
            j.state = "cancelled"
    printer.write(summary_table(jobs, dry_run=dry_run))
    if interrupted:
        return EXIT_INTERRUPTED
    return 0 if all(j.state == "ok" for j in jobs) else 1


def build_jobs(rows, settings, root, python=None, stamp=None, **run_kwargs):
    """One Job per sample row (runnable rows only are expected)."""
    from markhor.config import ConfigError, load_config
    from markhor.layout import guard_write
    from markhor.cloudy import target_name

    python = python or settings.python_for("fitting")
    stamp = stamp or datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    jobs = []
    for row in rows:
        target = row.target_path(root)
        name, error = target_name(row, root), None
        if not target.is_file():
            error = "{} is missing -- write it with: python -m markhor sample init --only {}".format(
                target, row.system)
        else:
            try:
                name = load_config(target).name
            except (ConfigError, OSError, ValueError) as exc:
                error = "config error: {}".format(str(exc).replace("\n", " "))
        cmd = env = log_path = None
        if error is None:
            run_dir = guard_write(Path(settings.output_root) / name, settings)
            log_path = guard_write(run_dir / "run_{}.log".format(stamp), settings)
            cmd = child_command(python, target, **run_kwargs)
            env = child_env(settings, python, run_dir)
        jobs.append(Job(row.system, name, cmd, env, str(root), log_path, error=error))
    return jobs
