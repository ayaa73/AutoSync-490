"""Fit the confidence model and thresholds on Calib, for every method (plan v6, section 04).

Reads the Calib predictions from evaluate.py and writes one calibrator per method:
logistic regression -> P(right file and |e| <= tol frames; default 1 = 40 ms, --tol-frames 2 = 80 ms), theta for 95 % precision of automatic
decisions, theta_match for match = yes. Nothing here may be refitted on Val or test.

  python scripts/fit_confidence.py --calib .../eval/calib_m1_grid_seed0.csv --out .../eval/confidence.json
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from autosync.eval.confidence import calibration_pairs, fit_calibrator  # noqa: E402


def fit_all(rows, target_precision=0.95, features="", tol_frames=1, fitted_on="calib", per_mode=False, say=print):
    """Fit the face model's, SyncNet's and GCC-PHAT's calibrators on Calib rows (evaluate.py CSV rows).
    Returns the dict that is written to the confidence json."""
    pairs = calibration_pairs(rows)
    res = {}
    for method in ("m1", "syncnet_b", "gcc_phat"):
        rs = [r for r in pairs if method != "gcc_phat" or r["mode"] == "CAM"]
        if not rs:
            continue
        cal = fit_calibrator(rs, method, target_precision, fitted_on=fitted_on,
                             features=features if method == "m1" else "", tol_frames=tol_frames)
        res[method] = cal.__dict__
        say(f"{method:10s} theta = {cal.theta:.3f}  theta_match = {cal.theta_match:.3f}  ({len(rs)} Calib pairs)")
    if per_mode:
        res["m1_by_mode"] = {}
        for mode in ("CAM", "VID"):
            rs = [r for r in pairs if r["mode"] == mode]
            if len(rs) < 50:
                say(f"m1 [{mode}]   skipped: only {len(rs)} Calib pairs (that mode uses the pooled lines)")
                continue
            cal = fit_calibrator(rs, "m1", target_precision, fitted_on=f"{fitted_on} [{mode}]",
                                 features=features, tol_frames=tol_frames)
            res["m1_by_mode"][mode] = cal.__dict__
            say(f"m1 [{mode}]   theta = {cal.theta:.3f}  theta_match = {cal.theta_match:.3f}  "
                f"theta_nomatch = {cal.theta_nomatch:.3f}  ({len(rs)} Calib pairs)")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target-precision", type=float, default=0.95)
    ap.add_argument("--features", default="", choices=["", "m1_agree"],
                    help="(23 Nov, 20h) feature set of the face model's confidence: '' = the original six, "
                         "m1_agree = + agreement between the face model's and SyncNet-alone's offsets")
    ap.add_argument("--tol-frames", type=int, default=1,
                    help="(28 Nov) the window of error that counts as right: 1 = 40 ms (default, the old files), 2 = 80 ms")
    ap.add_argument("--per-mode", action="store_true",
                    help="(24 Nov, 20m) also fit one face-model calibrator per input mode (CAM / VID): m1_by_mode")
    a = ap.parse_args()
    rows = []
    for path in a.calib.split(","):          # several Calib CSVs can be joined with commas
        with open(path) as f:
            rows += [r for r in csv.DictReader(f) if not r.get("control")]
    res = fit_all(rows, a.target_precision, a.features, a.tol_frames, Path(a.calib).name, a.per_mode)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
