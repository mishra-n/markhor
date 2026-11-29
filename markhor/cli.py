"""Command line: ``markhor {run,status,stages,show,batch,demo} ...`` (or ``python -m markhor ...``)."""

import argparse
import importlib
import json
import sys

from markhor import optional
from markhor.registry import STAGES

# Command groups that live in their own modules. Each module defines
# add_arguments(parser) and main(args) -> exit code.
PLUGINS = [
    ("batch", "markhor.batch", "many targets at once: batch run / batch status on target files or directories"),
    ("demo", "markhor.demo", "write a synthetic galaxy with known answers (data, target files, truth.json)"),
    ("field", "markhor.fieldbuild", "per-field configs built from the survey data (field build/show)"),
    ("sample", "markhor.sample", "galaxy samples: list/status/init/run/table/validate"),
    ("fluxcal", "markhor.fluxcal", "MUSE flux calibration against point-source photometry (all MUSE fields)"),
]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="markhor", description="galaxy pipeline: photometry, emission lines, SED fit, SFR, metallicity")
    sub = ap.add_subparsers(dest="cmd")

    r = sub.add_parser("run", help="run stages (fresh ones are skipped)")
    r.add_argument("target", help="targets/<name>.yaml")
    r.add_argument("--stages", nargs="+", metavar="STAGE", help="only these stages")
    r.add_argument("--with-deps", action="store_true", help="also run what --stages depends on")
    r.add_argument("--from", dest="from_stage", metavar="STAGE", help="this stage and everything downstream")
    r.add_argument("--until", metavar="STAGE", help="this stage and everything upstream")
    r.add_argument("--force", action="store_true", help="rerun even if fresh")
    r.add_argument("--dry-run", action="store_true", help="only report what would run")
    r.add_argument("--keep-going", action="store_true", help="continue past failed stages")

    s = sub.add_parser("status", help="stage status and freshness")
    s.add_argument("target")

    sub.add_parser("stages", help="list the stage DAG")

    sh = sub.add_parser("show", help="print the resolved configuration")
    sh.add_argument("target")

    if optional.available("markhor.init"):
        i = sub.add_parser("init", help="write a config skeleton for a new target from the survey catalogue")
        i.add_argument("--name", required=True)
        i.add_argument("--data-dir", required=True)
        grp = i.add_mutually_exclusive_group(required=True)
        grp.add_argument("--id-muse", type=int, help="the catalogue's ID_MUSE (with --field)")
        grp.add_argument("--radec", nargs=2, type=float, metavar=("RA", "DEC"))
        i.add_argument("--field", help="field name as in the catalogue's FIELD column")
        i.add_argument("--out", help="output path (default targets/<name>.yaml)")

    for name, module, help_text in PLUGINS:
        if not optional.available(module):
            continue                  # the command is not part of this distribution
        p = sub.add_parser(name, help=help_text)
        try:
            mod = importlib.import_module(module)
        except ImportError as exc:
            p.set_defaults(_plugin_error="{} is not available: {}".format(module, exc))
            continue
        mod.add_arguments(p)
        p.set_defaults(_plugin_main=mod.main)

    args = ap.parse_args(argv)
    if getattr(args, "_plugin_error", None):
        print(args._plugin_error, file=sys.stderr)
        return 2
    from markhor.config import ConfigError
    try:
        return _dispatch(ap, args)
    except ConfigError as exc:
        # the message names the file and the key: a traceback adds nothing for the user
        print("markhor: {}".format(exc), file=sys.stderr)
        return 2


def _dispatch(ap, args):
    if getattr(args, "_plugin_main", None):
        return args._plugin_main(args)
    if args.cmd == "run":
        from markhor.runner import run
        return run(args.target, stages=args.stages, force=args.force, from_stage=args.from_stage,
                   until=args.until, with_deps=args.with_deps, dry_run=args.dry_run,
                   keep_going=args.keep_going)
    if args.cmd == "status":
        from markhor.runner import status
        return status(args.target)
    if args.cmd == "stages":
        for s in STAGES.values():
            print("{:<13} [{}] deps={} -- {}".format(s.name, s.env, ",".join(s.deps) or "-", s.summary))
        return 0
    if args.cmd == "show":
        from markhor.config import load_config
        print(json.dumps(load_config(args.target).raw, indent=2, default=str))
        return 0
    if args.cmd == "init":
        from markhor.init import init_target
        return init_target(args)
    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
