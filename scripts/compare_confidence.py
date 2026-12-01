"""Compare confidence calibrators of the face model on Val (step 20h, 23 Nov).

Each calibrator file was fitted on Calib only. This scores the SAME Val predictions (CSV from evaluate.py)
with each one and prints, per Val set, what the tool would decide for every clip + audio pair (the same
right-file / wrong-file pairs as report.py):

  auto share   = right-file pairs synced automatically (coverage of the automatic path)
  auto right   = automatic decisions that are right (right file and within 1 frame) = precision
  wrong auto   = wrong-file pairs synced automatically (must stay 0 or near 0)
  wrong no-match = wrong-file pairs called "no match"

With --verdict BASE,NEW it applies the rule fixed on 22 Nov BEFORE the result: keep NEW only if its auto share on
the real-life Val is higher than BASE's AND its auto decisions are at least 95 % right on BOTH the GRID Val and
the real-life Val.

  python scripts/compare_confidence.py --conf now=eval/confidence_T.json agree=eval/confidence_T_agree.json \
      --val grid=eval/val_grid_T.csv wildval=eval/val_wildval_T.csv --verdict now,agree
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from autosync.eval.confidence import Calibrator, calibration_pairs, load_face_calibrator  # noqa: E402

TOL = 0.04 + 1e-6


def _named(items):
    out = {}
    for it in items:
        name, _, path = it.partition("=")
        if not path:
            sys.exit(f"expected name=path, got {it}")
        out[name] = path
    return out


def score(cal: Calibrator, rows):
    pairs = calibration_pairs(rows)
    st = cal.status(pairs)
    is_match = np.array([int(r["is_match"]) == 1 for r in pairs])
    right = np.array([int(r["is_match"]) == 1 and abs(float(r["m1_err_s"])) <= TOL for r in pairs])
    auto = st == "auto"
    return {"pairs": int(len(pairs)), "right_file_pairs": int(is_match.sum()),
            "auto_share": float(auto[is_match].mean()) if is_match.any() else float("nan"),
            "n_auto": int(auto.sum()),
            "auto_right": float(right[auto].mean()) if auto.any() else float("nan"),
            "wrong_auto": int((auto & ~is_match).sum()), "wrong_pairs": int((~is_match).sum()),
            "wrong_no_match": float((st[~is_match] == "no_match").mean()) if (~is_match).any() else float("nan"),
            "acc1f_right_file": float(right[is_match].mean()) if is_match.any() else float("nan")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", nargs="+", required=True, help="name=calibrator.json (fitted on Calib)")
    ap.add_argument("--val", nargs="+", required=True, help="name=val_predictions.csv (evaluate.py --split val)")
    ap.add_argument("--verdict", default="", help="BASE,NEW: apply the rule fixed before the result")
    ap.add_argument("--real", default="wildval", help="name of the real-life Val set in --val")
    ap.add_argument("--grid", default="grid", help="name of the GRID Val set in --val")
    ap.add_argument("--out", default="", help="optional JSON with every number")
    a = ap.parse_args()

    cals = {n: load_face_calibrator(json.loads(Path(p).read_text())) for n, p in _named(a.conf).items()}
    vals = {}
    for n, p in _named(a.val).items():
        with open(p) as f:
            rows = [r for r in csv.DictReader(f) if not r.get("control")]
        if any(r.get("split") not in (None, "", "val") for r in rows):
            sys.exit(f"{p}: only Val predictions may be used here (no Calib, no test)")
        vals[n] = rows

    res = {v: {c: score(cal, rows) for c, cal in cals.items()} for v, rows in vals.items()}
    print(f"{'Val set':12s} {'calibrator':12s} {'auto share':>11s} {'auto right':>11s} {'n auto':>7s} "
          f"{'wrong auto':>11s} {'wrong no-match':>15s}")
    for v in res:
        for c, x in res[v].items():
            print(f"{v:12s} {c:12s} {x['auto_share']:11.3f} {x['auto_right']:11.3f} {x['n_auto']:7d} "
                  f"{x['wrong_auto']:5d} of {x['wrong_pairs']:<4d} {x['wrong_no_match']:15.3f}")
        print()
    for c, cal in cals.items():
        for mode, one in (getattr(cal, "by_mode", None) or {"": cal}).items():
            print(f"{c}{' [' + mode + ']' if mode else ''}: features {one.features or 'original six'}, theta {one.theta:.3f}, "
                  f"theta_match {one.theta_match:.3f}, theta_nomatch {one.theta_nomatch}")

    verdict = None
    if a.verdict:
        base, new = a.verdict.split(",")
        r, g = res[a.real], res[a.grid]
        more = r[new]["auto_share"] > r[base]["auto_share"]
        prec_ok = all(np.isfinite(x[new]["auto_right"]) and x[new]["auto_right"] >= 0.95 for x in (r, g))
        few = [n for n, x in ((a.real, r), (a.grid, g)) if x[new]["n_auto"] < 20]
        keep = bool(more and prec_ok)
        verdict = {"keep": keep, "more_auto_on_real": bool(more), "precision_ok": bool(prec_ok), "few_auto": few}
        print(f"\nRULE (fixed 22 Nov): {new} must sync more real-life Val pairs automatically than {base} "
              f"({r[new]['auto_share']:.3f} vs {r[base]['auto_share']:.3f}: {'yes' if more else 'no'}) AND be >= 95 % "
              f"right when automatic on GRID ({g[new]['auto_right']:.3f}) and real-life ({r[new]['auto_right']:.3f}) "
              f"Val: {'yes' if prec_ok else 'no'}.")
        if few:
            print(f"(note: fewer than 20 automatic decisions on {', '.join(few)}: that precision is uncertain)")
        print("VERDICT:", f"KEEP {new}" if keep else f"keep {base} ({new} does not pass)")
    if a.out:
        Path(a.out).write_text(json.dumps({"results": res, "verdict": verdict}, indent=2))


if __name__ == "__main__":
    main()
