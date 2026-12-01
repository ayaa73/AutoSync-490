"""(28 Nov) The professor's two changes, measured before they are adopted: an 80 ms window of error and a lower
confidence threshold (instead of 0.831, "around 0.75").

What it does (CPU only, reads the CSVs the earlier steps left in MyDrive/autosync/eval; nothing is retrained):
  1. Acc@40 ms and Acc@80 ms of the final model on every Val set (with the timing fix of step 20f, as the tool runs).
  2. Refits the confidence lines on the Calib CSV with the 80 ms window (the confidence then means "P(right file and
     within 80 ms)") and sets theta by the SAME rule as before: the lowest confidence at which 95 % of the automatic
     answers on Calib are right, now right = within 80 ms.
  3. Prints, for Calib and every Val set, what each choice would do:
        A  now: confidence for 40 ms, theta as in the file
        B  same confidence, theta = --try-theta (the professor's 0.75)
        C  refitted for 80 ms, theta by the rule
        D  refitted for 80 ms, theta = --try-theta
        E  refitted for 80 ms on Calib WITH real-life clips (--calib-rl; step 19v could not find a theta at 40 ms)
     with the share of answers made automatically, how many of those are right within 40 ms and within 80 ms, and how
     many wrong audio files were accepted.
  4. With --wild-dir (the TikTok A rows of the final model): the same for A and B on those 11 clips, using the saved
     confidences (a refitted confidence needs the tool to run again, so C, D, E are not shown there).
  5. Writes the refitted file (--out-conf): the old file with m1 / syncnet_b / gcc_phat refitted for 80 ms,
     "window_ms": 80 and the timing fix kept. The old file is never changed.

Rule written BEFORE the numbers (28 Nov): theta_final = theta of variant C (the guarantee is unchanged, only the window
moved from 40 to 80 ms). 0.75 is shown next to it; --theta forces another value (e.g. 0.75 if the professor insists).

    python scripts/window_threshold_report.py --conf eval/confidence_m1_mixclean_seed0.json \\
        --calib eval/calib_m1_mixclean_seed0.csv --calib-rl eval/calib_rl_m1_mixclean_seed0.csv \\
        --val grid=eval/val_grid_m1_mixclean_seed0.csv wildval=eval/val_wildval_m1_mixclean_seed0.csv \\
        --wild-dir wild_out/m1_mixclean_seed0 --out-conf eval/confidence_m1_mixclean_seed0_w80.json
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from autosync import constants as C  # noqa: E402
from autosync.eval.confidence import Calibrator, calibration_pairs  # noqa: E402
from fit_confidence import fit_all  # noqa: E402

EPS = 1e-6
T40, T80 = 1 * C.FRAME_S + EPS, 2 * C.FRAME_S + EPS


def read_rows(path):
    with open(path) as f:
        return [r for r in csv.DictReader(f) if not r.get("control")]


def with_bias(rows, bias_s):
    """The tool adds offset_bias_s to every face-model offset, so its error is the CSV's error plus the bias."""
    out = []
    for r in rows:
        r = dict(r)
        if r.get("m1_err_s") not in (None, ""):
            r["m1_err_s"] = f"{float(r['m1_err_s']) + bias_s:.6f}"
        out.append(r)
    return out


def cell_acc(rows, key="m1_err_s"):
    """Mean over the (mode, level) cells of the share of right-file rows within 40 ms and within 80 ms."""
    cells = defaultdict(list)
    for r in rows:
        if int(r["is_match"]) == 1 and r.get(key) not in (None, ""):
            cells[(r["mode"], r["level"])].append(abs(float(r[key])))
    if not cells:
        return float("nan"), float("nan"), 0
    a40 = float(np.mean([np.mean(np.array(v) <= T40) for v in cells.values()]))
    a80 = float(np.mean([np.mean(np.array(v) <= T80) for v in cells.values()]))
    return a40, a80, sum(len(v) for v in cells.values())


def auto_stats(cal: Calibrator, pairs, theta, key="m1_err_s"):
    """Automatic = match probability >= theta_match and confidence >= theta (the tool's rule for the face model)."""
    conf, mp = cal.confidence(pairs), cal.match_probability(pairs)
    auto = (mp >= cal.theta_match) & (conf >= theta)
    ismatch = np.array([int(r["is_match"]) == 1 for r in pairs])
    err = np.array([abs(float(r[key])) if r.get(key) not in (None, "") else np.inf for r in pairs])
    n = int(auto.sum())
    right = lambda tol: float((ismatch & (err <= tol))[auto].mean()) if n else float("nan")
    return {"share": float(auto.mean()) if len(pairs) else float("nan"), "n_auto": n, "right40": right(T40),
            "right80": right(T80), "wrong_file_auto": int((~ismatch & auto).sum())}


def line(name, st):
    f = lambda x: "  -  " if x != x else f"{x:5.3f}"
    return (f"  {name:46s} {f(st['share'])}   {f(st['right40'])}   {f(st['right80'])}   {st['n_auto']:5d}   "
            f"{st['wrong_file_auto']:4d}")


HEADER = f"  {'variant':46s} {'auto':>5s}   {'ok40':>5s}   {'ok80':>5s}   {'n':>5s}   {'wrong':>4s}   (auto = share answered by itself; " \
         f"ok = share of those right within 40 / 80 ms; wrong = wrong audio files accepted)"


def _tracks(folder, r):
    """The saved face tracks of one TikTok A run (wild_out/<tag>/<clip>/<case>/report.json), or None."""
    rep = Path(folder) / r["video"] / r["case"] / "report.json"
    try:
        return json.loads(rep.read_text()).get("tracks") or []
    except (OSError, ValueError):
        return None


def auto_under(folder, r, theta, theta_match, old_theta):
    """Would this saved run be answered automatically with the face line `theta`? With the line the run was made with, the
    saved status is exact. With another line the decision is made again from the saved tracks (step 3 of tool.decide: the best
    matching track is automatic when its confidence >= theta); the camera-sound answer is kept as it was. The rule 'two
    confident faces must agree' is not re-applied (a small approximation: it could only make the answer less automatic)."""
    if abs(theta - old_theta) < 1e-9:
        return r["status"] == "auto"
    if r["status"] == "auto" and str(r.get("method", "")).startswith("audio-to-audio"):
        return True
    tr = _tracks(folder, r)
    if tr is None:                                   # no report on disk: keep what was saved
        return r["status"] == "auto"
    match = [t for t in tr if float(t.get("match_p", 0)) >= theta_match]
    return bool(match) and max(float(t["confidence"]) for t in match) >= theta


def wild_block(folder, bias_s, old_theta, try_theta, theta_match=0.0):
    """TikTok A with the saved confidences: A (the line the runs were made with) and B (try theta), right within 40 and 80 ms."""
    from rebias_wild import rebias
    rows, _ = rebias(Path(folder), bias_s)
    sh = [r for r in rows if r["case"] != "mismatch" and r["found_tau"] != ""]
    mm = [r for r in rows if r["case"] == "mismatch"]
    out = {"clips": len({r["video"] for r in rows}), "shifted": len(sh), "mismatch": len(mm)}
    for key, tag in (("err", "vs truth"), ("err_rel", "relative")):
        v = [abs(float(r[key])) for r in sh if r[key] != ""]
        out[f"within40_{tag}"] = float(np.mean(np.array(v) <= 1 + 1e-6)) if v else None
        out[f"within80_{tag}"] = float(np.mean(np.array(v) <= 2 + 1e-6)) if v else None
    for name, th in (("A", old_theta), ("B", try_theta)):
        au = [r for r in sh if auto_under(folder, r, th, theta_match, old_theta)]
        am = [r for r in mm if auto_under(folder, r, th, theta_match, old_theta)]
        e = [abs(float(r["err"])) for r in au if r["err"] != ""]
        out[name] = {"theta": th, "auto_share": len(au) / len(sh) if sh else None, "n_auto": len(au),
                     "right40": float(np.mean(np.array(e) <= 1 + 1e-6)) if e else None,
                     "right80": float(np.mean(np.array(e) <= 2 + 1e-6)) if e else None,
                     "wrong_sound_auto": len(am)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", required=True, help="the final model's confidence json (it is not changed)")
    ap.add_argument("--calib", required=True, help="Calib CSV the old file was fitted on (GRID + clean movies)")
    ap.add_argument("--calib-rl", help="optional: Calib CSV that also holds real-life clips (calib_rl_<tag>.csv, step 20f)")
    ap.add_argument("--val", nargs="+", default=[], help="name=csv for each Val set (grid, wildval, avaclean2)")
    ap.add_argument("--wild-dir", help="wild_out/<tag> of the final model (TikTok A rows)")
    ap.add_argument("--try-theta", type=float, default=0.75, help="the professor's suggestion (default 0.75)")
    ap.add_argument("--theta", type=float, help="force this theta in the written file instead of the rule's")
    ap.add_argument("--tol-frames", type=int, default=2, help="the new window of error in 40 ms frames (default 2 = 80 ms)")
    ap.add_argument("--out-conf", required=True)
    ap.add_argument("--no-bias", action="store_true", help="do not add the timing fix (offset_bias_s) to the errors")
    a = ap.parse_args()

    old = json.loads(Path(a.conf).read_text())
    bias = 0.0 if a.no_bias else float(old.get("offset_bias_s", 0.0))
    cal_old = Calibrator(**old["m1"])
    print(f"old file {Path(a.conf).name}: theta {cal_old.theta:.3f} for {cal_old.tol_frames * C.FRAME_MS} ms; "
          f"timing fix {bias * 1000:+.1f} ms is {'added to' if bias else 'not in'} every face-model error\n")

    calib = with_bias(read_rows(a.calib), bias)
    vals = {n: with_bias(read_rows(p), bias) for n, p in (v.split("=", 1) for v in a.val)}

    print("== 1. Accuracy of the final model on each Val set (mean over the six mode x level cells) ==")
    print(f"  {'set':12s} {'clips*cells':>11s} {'Acc@40 ms raw':>14s} {'Acc@40 ms':>10s} {'Acc@80 ms':>10s}   "
          f"(raw = as in the earlier tables, without the timing fix; the other two with it)")
    for n, rs in vals.items():
        raw = cell_acc(read_rows(dict(v.split("=", 1) for v in a.val)[n]))[0]
        a40, a80, k = cell_acc(rs)
        print(f"  {n:12s} {k:11d} {raw:14.3f} {a40:10.3f} {a80:10.3f}")

    print(f"\n== 2. Refit of the confidence lines for {a.tol_frames * C.FRAME_MS} ms on {Path(a.calib).name} ==")
    new = fit_all(calib, features=old["m1"].get("features", ""), tol_frames=a.tol_frames, fitted_on=Path(a.calib).name)
    cal_c = Calibrator(**new["m1"])
    theta_c = cal_c.theta
    print(f"  rule: lowest confidence with 95 % of the automatic answers within {a.tol_frames * C.FRAME_MS} ms on Calib "
          f"-> theta = {theta_c:.3f}   (old file: {cal_old.theta:.3f}; the professor suggested {a.try_theta:g})")
    cal_e, theta_e = None, None
    if a.calib_rl:
        print(f"\n  same refit with real-life clips in Calib ({Path(a.calib_rl).name}):")
        new_rl = fit_all(with_bias(read_rows(a.calib_rl), bias), features=old["m1"].get("features", ""),
                         tol_frames=a.tol_frames, fitted_on=Path(a.calib_rl).name)
        cal_e = Calibrator(**new_rl["m1"])
        theta_e = cal_e.theta

    sets = {f"Calib ({Path(a.calib).name})": calib, **{f"Val {n}": rs for n, rs in vals.items()}}
    summary = {"old_theta": cal_old.theta, "theta_rule": theta_c, "try_theta": a.try_theta, "bias_s": bias, "sets": {}}
    th_label = f"{a.tol_frames * C.FRAME_MS} ms"
    for name, rs in sets.items():
        pairs = calibration_pairs(rs)
        print(f"\n== 3. {name}: {len(pairs)} pairs ==" + ("  (Calib was used to fit C and D: its numbers are optimistic; "
              "the Val sets are the honest ones)" if name.startswith("Calib") else ""))
        print(HEADER)
        variants = [(f"A now (40 ms, theta {cal_old.theta:.3f})", cal_old, cal_old.theta),
                    (f"B same confidence, theta {a.try_theta:g}", cal_old, a.try_theta),
                    (f"C refit {th_label}, theta {theta_c:.3f} (rule)", cal_c, theta_c),
                    (f"D refit {th_label}, theta {a.try_theta:g}", cal_c, a.try_theta)]
        if cal_e is not None:
            variants.append((f"E refit {th_label} + real-life Calib, theta {theta_e:.3f}", cal_e, theta_e))
        summary["sets"][name] = {}
        for vname, cal, th in variants:
            st = auto_stats(cal, pairs, th)
            summary["sets"][name][vname[0]] = st
            print(line(vname, st) if np.isfinite(th) else f"  {vname:46s} no theta reaches 95 % (never automatic)")

    if a.wild_dir:
        w = wild_block(a.wild_dir, bias, cal_old.theta, a.try_theta, cal_old.theta_match)
        summary["tiktok_a"] = w
        print(f"\n== 4. TikTok A ({w['clips']} clips, {w['shifted']} shifted cases, {w['mismatch']} wrong-sound cases), saved confidences ==")
        f = lambda x: "  -  " if x is None else f"{x:5.3f}"
        print(f"  all shifted cases: within 40 ms {f(w['within40_vs truth'])}, within 80 ms {f(w['within80_vs truth'])}  "
              f"(relative to each clip's own answer: {f(w['within40_relative'])} / {f(w['within80_relative'])})")
        print(f"  {'':30s} {'auto':>5s}   {'ok40':>5s}   {'ok80':>5s}   {'n':>3s}   wrong sound accepted")
        for k, lab in (("A", f"A now (theta {cal_old.theta:.3f})"), ("B", f"B theta {a.try_theta:g}")):
            x = w[k]
            print(f"  {lab:30s} {f(x['auto_share'])}   {f(x['right40'])}   {f(x['right80'])}   {x['n_auto']:3d}   {x['wrong_sound_auto']}")

    theta_final = float(a.theta) if a.theta is not None else theta_c
    out = {k: v for k, v in old.items() if k != "m1_by_mode"}
    out.update({k: v for k, v in new.items() if k != "m1_by_mode"})
    if np.isfinite(theta_final):
        out["m1"]["theta"] = theta_final
    out.update(window_ms=a.tol_frames * C.FRAME_MS, previous_file=Path(a.conf).name,
               note="28 Nov: confidence refitted for the 80 ms window of error (professor); old file unchanged")
    Path(a.out_conf).write_text(json.dumps(out, indent=2))
    summary["theta_final"] = theta_final
    Path(a.out_conf).with_suffix(".report.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"\nwrote {a.out_conf}: face-model theta {theta_final:.3f}"
          f"{'' if a.theta is None else ' (forced with --theta)'}, window {a.tol_frames * C.FRAME_MS} ms, "
          f"offset_bias_s {out.get('offset_bias_s', 0.0)}")


if __name__ == "__main__":
    main()
