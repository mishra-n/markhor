"""Command line: ``python -m markhor {run,status,stages,show,init} ...``."""

import argparse
import json
import sys

from markhor.registry import STAGES


def main(argv=None):
    ap = argparse.ArgumentParser(prog="markhor", description="MUSE dwarf-galaxy pipeline")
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

    i = sub.add_parser("init", help="write a config skeleton for a new target from CUBS_allspec")
    i.add_argument("--name", required=True)
    i.add_argument("--data-dir", required=True)
    grp = i.add_mutually_exclusive_group(required=True)
    grp.add_argument("--id-muse", type=int, help="CUBS_allspec ID_MUSE (with --field)")
    grp.add_argument("--radec", nargs=2, type=float, metavar=("RA", "DEC"))
    i.add_argument("--field", help="CUBS field name as in CUBS_allspec FIELD")
    i.add_argument("--out", help="output path (default targets/<name>.yaml)")

    args = ap.parse_args(argv)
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
