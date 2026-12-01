"""(22 Nov) Offset bias correction for the face model, fitted on Calib, stored in the calibrator file.

The face model's offset error on real-life Calib clips (known offsets, built from each clip's own sound) has a
small constant part: median -0.42 frames for m1_mixclean_seed0 (19v csv). Removing it raised real-life Val
"within 1 frame" from 0.715 to 0.740. This script measures that median on the chosen Calib rows and writes
`offset_bias_s` (the amount the tool ADDS to every face-model offset) into the confidence json. The tool reads
it (missing = 0, as before). The sound-to-sound path (GCC-PHAT) is not changed. Choose on Calib only; check on Val.

  python scripts/fit_offset_bias.py --calib eval/calib_rl_m1_mixclean_seed0.csv --pre-real wild_proc/preprocessed.csv \
      --conf eval/confidence_m1_mixclean_seed0.json --val eval/val_wildval_m1_mixclean_seed0.csv
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

FRAME_S = 0.04


def real_rows(path, ids, levels):
    return [r for r in csv.DictReader(open(path)) if r["is_match"] == "1" and r["m1_err_s"] != ""
            and r["clip"] in ids and r["level"] in levels]


def within1(err_s, shift=0.0):
    e = np.asarray(err_s, float) + shift
    return float(np.mean(np.abs(e) <= FRAME_S + 1e-6)) if len(e) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", required=True, nargs="+", help="evaluate.py csv(s) of the Calib split")
    ap.add_argument("--pre-real", required=True, nargs="+", help="preprocessed.csv of the real-life clips (their ids)")
    ap.add_argument("--conf", required=True, help="confidence json to add offset_bias_s to (in place)")
    ap.add_argument("--levels", default="C0,C1", help="which Calib levels to measure on (C2 has too many wrong candidates)")
    ap.add_argument("--val", nargs="*", default=[], help="Val csv(s) to CHECK the correction on (never used to choose)")
    a = ap.parse_args()
    ids = {r["source_id"] for p in a.pre_real for r in csv.DictReader(open(p))}
    levels = set(a.levels.split(","))
    rows = [r for p in a.calib for r in real_rows(p, ids, levels)]
    if len(rows) < 50:
        sys.exit(f"only {len(rows)} real-life Calib rows: too few to fit a bias (need >= 50)")
    err = np.array([float(r["m1_err_s"]) for r in rows])
    bias = -float(np.median(err))
    conf = json.loads(Path(a.conf).read_text())
    conf["offset_bias_s"] = round(bias, 4)
    conf["offset_bias_fit"] = {"rows": len(rows), "levels": sorted(levels), "median_err_frames": round(-bias / FRAME_S, 3),
                               "calib": [Path(p).name for p in a.calib]}
    print(f"real-life Calib ({len(rows)} rows, levels {sorted(levels)}): median error {-bias / FRAME_S:+.2f} frames "
          f"-> the tool adds {bias * 1000:+.1f} ms to every face-model offset")
    print(f"  Calib within 1 frame: {within1(err):.3f} -> {within1(err, bias):.3f}")
    for p in a.val:
        ve = np.array([float(r["m1_err_s"]) for r in csv.DictReader(open(p))
                       if r["is_match"] == "1" and r["m1_err_s"] != "" and r["clip"] in ids])
        print(f"  CHECK on {Path(p).name} ({len(ve)} rows, all levels): within 1 frame {within1(ve):.3f} -> {within1(ve, bias):.3f}")
    Path(a.conf).write_text(json.dumps(conf, indent=2))
    print("written to", a.conf)


if __name__ == "__main__":
    main()
