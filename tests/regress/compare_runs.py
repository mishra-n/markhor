"""Compare two markhor run directories product by product.

    python tests/regress/compare_runs.py BASE_RUN_DIR NEW_RUN_DIR [--rtol 0]
        [--stages spectrum linefit ...]

Every product in BASE is compared with the same file in NEW:
  *.csv   shared columns (numeric: allclose; text: equal); new columns are ignored
  *.npz   shared keys (numeric arrays: allclose; others: equal); new keys are ignored
  *.json  shared keys recursively (numbers: allclose); new keys are ignored
  *.fits  every HDU's data (tables by shared column); headers are not compared
PDFs, logs and manifests are skipped. Exit code 1 if anything differs.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SKIP_SUFFIXES = {".pdf", ".log", ".png"}
SKIP_NAMES = {"manifest.json", "stage.log"}


def _close(a, b, rtol, atol):
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return False, "shape {} vs {}".format(a.shape, b.shape)
    if a.dtype.kind in "fciu" and b.dtype.kind in "fciu":
        ok = np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True)
        if ok:
            return True, ""
        diff = np.nanmax(np.abs(a.astype(float) - b.astype(float)))
        return False, "max |diff| {:.3g}".format(diff)
    # text/object columns: empty cells come back as NaN from pandas, so compare as strings
    def norm(x):
        return np.array(["" if (v is None or (isinstance(v, float) and np.isnan(v))) else str(v)
                         for v in np.ravel(x)])
    same = np.array_equal(norm(a), norm(b))
    return same, "" if same else "values differ"


def compare_csv(pa, pb, rtol, atol):
    import pandas as pd
    a, b = pd.read_csv(pa), pd.read_csv(pb)
    out = []
    if len(a) != len(b):
        return ["rows {} vs {}".format(len(a), len(b))]
    for col in a.columns:
        if col not in b.columns:
            out.append("column {} missing".format(col))
            continue
        ok, why = _close(a[col].values, b[col].values, rtol, atol)
        if not ok:
            out.append("{}: {}".format(col, why))
    return out


def compare_npz(pa, pb, rtol, atol):
    out = []
    with np.load(str(pa), allow_pickle=False) as a, np.load(str(pb), allow_pickle=False) as b:
        for key in a.files:
            if key not in b.files:
                out.append("key {} missing".format(key))
                continue
            ok, why = _close(a[key], b[key], rtol, atol)
            if not ok:
                out.append("{}: {}".format(key, why))
    return out


def _walk_json(a, b, path, rtol, atol, out):
    if isinstance(a, dict):
        if not isinstance(b, dict):
            out.append("{}: type differs".format(path))
            return
        for k in a:
            if k not in b:
                out.append("{}.{} missing".format(path, k))
            else:
                _walk_json(a[k], b[k], "{}.{}".format(path, k), rtol, atol, out)
    elif isinstance(a, list):
        if not isinstance(b, list) or len(a) != len(b):
            out.append("{}: list differs".format(path))
            return
        for i, (x, y) in enumerate(zip(a, b)):
            _walk_json(x, y, "{}[{}]".format(path, i), rtol, atol, out)
    elif isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)):
        if not np.isclose(a, b, rtol=rtol, atol=atol, equal_nan=True):
            out.append("{}: {} vs {}".format(path, a, b))
    elif a != b:
        out.append("{}: {!r} vs {!r}".format(path, a, b))


def compare_json(pa, pb, rtol, atol):
    with open(str(pa)) as fa, open(str(pb)) as fb:
        a, b = json.load(fa), json.load(fb)
    out = []
    _walk_json(a, b, "", rtol, atol, out)
    return out


def compare_fits(pa, pb, rtol, atol):
    from astropy.io import fits
    out = []
    with fits.open(str(pa)) as ha, fits.open(str(pb)) as hb:
        for i, h in enumerate(ha):
            if h.data is None:
                continue
            if i >= len(hb) or hb[i].data is None:
                out.append("HDU {} missing".format(i))
                continue
            if hasattr(h.data, "columns"):
                for col in h.data.columns.names:
                    if col not in hb[i].data.columns.names:
                        out.append("HDU {} column {} missing".format(i, col))
                        continue
                    ok, why = _close(h.data[col], hb[i].data[col], rtol, atol)
                    if not ok:
                        out.append("HDU {} {}: {}".format(i, col, why))
            else:
                ok, why = _close(h.data, hb[i].data, rtol, atol)
                if not ok:
                    out.append("HDU {}: {}".format(i, why))
    return out


COMPARERS = {".csv": compare_csv, ".npz": compare_npz, ".json": compare_json,
             ".fits": compare_fits}


def compare_runs(base, new, stages=None, rtol=0.0, atol=0.0):
    """{relative path: [differences]} for every comparable product of ``base``."""
    base, new = Path(base), Path(new)
    report = {}
    for pa in sorted(base.rglob("*")):
        if not pa.is_file() or pa.suffix in SKIP_SUFFIXES or pa.name in SKIP_NAMES:
            continue
        rel = pa.relative_to(base)
        if stages and rel.parts[0] not in stages:
            continue
        if "pipes" in rel.parts:           # bagpipes working tree (posterior h5 compared via products)
            continue
        fn = COMPARERS.get(pa.suffix)
        if fn is None:
            continue
        pb = new / rel
        if not pb.exists():
            report[str(rel)] = ["missing in NEW"]
            continue
        try:
            diffs = fn(pa, pb, rtol, atol)
        except Exception as exc:          # report, keep going
            diffs = ["could not compare: {}".format(exc)]
        report[str(rel)] = diffs
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base")
    ap.add_argument("new")
    ap.add_argument("--stages", nargs="+")
    ap.add_argument("--rtol", type=float, default=0.0)
    ap.add_argument("--atol", type=float, default=0.0)
    args = ap.parse_args(argv)
    report = compare_runs(args.base, args.new, args.stages, args.rtol, args.atol)
    bad = 0
    for rel, diffs in report.items():
        if diffs:
            bad += 1
            print("DIFF  {}".format(rel))
            for d in diffs[:12]:
                print("      {}".format(d))
            if len(diffs) > 12:
                print("      ... {} more".format(len(diffs) - 12))
        else:
            print("same  {}".format(rel))
    print("{} product(s) compared, {} differ".format(len(report), bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
