"""Metric tables from evaluate.py predictions (plan v6, section 06).

Per mode (VID, CAM) and level (C0, C1, C2), for every method:
  offset error and sync accuracy on the right file (Acc@1f primary, Acc@2f, EBU R37, MAE, median, P90),
  top-1 and MRR among the M files of each group,
and M1 against SyncNet (b) on the same examples: McNemar test and a bootstrap interval of the
Acc@1f difference, resampling speakers (approximate with few speakers; the report must say so).
With --conf (fitted on Calib): ECE, reliability bins, precision and coverage of automatic
decisions at the Calib threshold, no-match rejection and false rejection.

  python scripts/report.py --pred .../eval/val_m1_grid_seed0.csv --conf .../eval/confidence.json \
      --out .../eval/val_m1_grid_seed0_report
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from autosync import constants as C  # noqa: E402
from autosync.eval import metrics as M  # noqa: E402
from autosync.eval.confidence import Calibrator, calibration_pairs  # noqa: E402

METHODS = {"m1": ("m1_err_s", "m1_match_p"), "syncnet_b": ("b_err_s", "b_conf"),
           "gcc_phat": ("g_err_s", "g_psr"), "chance": ("b0_err_s", None), "m1_coarse": ("m1_coarse_err_s", None),
           # diagnostic candidate rules (present in evaluate.py output from 30 Oct on)
           "m1t1": ("m1t1_err_s", "m1t1_match_p"), "m1eu": ("m1eu_err_s", "m1eu_match_p"),
           "hyb": ("hyb_err_s", "hyb_match_p"), "m1h": ("m1h_err_s", "m1h_match_p")}
OURS = ("m1", "m1h", "m1t1", "m1eu", "hyb")
TOL = C.TOL_PRIMARY_FRAMES * C.FRAME_S + 1e-6


def ranks(rows, score_key):
    """Top-1 / MRR: for each video, rank its own recorder among the group's files."""
    by = {}
    for r in rows:
        by.setdefault((r["group"], r["level"], r["mode"], r["clip"]), []).append(r)
    out = []
    for rs in by.values():
        s = np.array([float(r[score_key]) for r in rs])
        t = [k for k, r in enumerate(rs) if int(r["is_match"])]
        if t and len(rs) > 1:
            out.append(int(M.ranks_of_true(s[None], t)[0]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--conf")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    with open(a.pred) as f:
        rows = list(csv.DictReader(f))
    cals = {}
    if a.conf:
        # only the calibrators: the file also holds plain numbers (offset_bias_s, window_ms) and per-mode groups
        cals = {k: Calibrator(**v) for k, v in json.loads(Path(a.conf).read_text()).items()
                if isinstance(v, dict) and "method" in v}
        if rows[0]["split"] == "calib":
            print("note: scoring the Calib split with a confidence model fitted on it is optimistic")
        if "m1" in cals and cals["m1"].w_match:
            # with a Calib model, M1 ranks files by its calibrated P(right file)
            for r, pm in zip(rows, cals["m1"].match_probability(rows)):
                r["m1_cal_match"] = pm
            METHODS["m1"] = ("m1_err_s", "m1_cal_match")
    rep = {"source": Path(a.pred).name, "split": rows[0]["split"], "control": rows[0].get("control", ""),
           "group_size_M": sum(1 for r in rows if all(r[k] == rows[0][k] for k in ("group", "level", "mode", "clip"))),
           "cells": {}}
    rep["m1_rule"] = rows[0].get("rule") or "m1h (cosine top-5, head picks)"
    md = [f"# AutoSync metrics: {rep['source']}", "",
          f"Split: {rep['split']}. Files per matching group M = {rep['group_size_M']} (chance top-1 = 1/M). "
          f"M1 rule: {rep['m1_rule']}.", ""]
    for mode in C.MODES:
        for lvl in C.LEVELS:
            cell = [r for r in rows if r["mode"] == mode and r["level"] == lvl]
            if not cell:
                continue
            pos = [r for r in cell if int(r["is_match"])]
            res = {"n_clips": len(pos)}
            for m, (ek, sk) in METHODS.items():
                if not pos or pos[0].get(ek) in (None, ""):
                    continue
                res[m] = M.offset_metrics([float(r[ek]) for r in pos])
                if sk:
                    res[m].update(M.top1_mrr(ranks(cell, sk)))
            if "syncnet_b" in res:
                b1 = [abs(float(r["b_err_s"])) <= TOL for r in pos]
                spk = [r["speaker"] for r in pos]
                # resample speakers when there are several; with one speaker only clips can be resampled
                clusters, unit = (spk, "speakers") if len(set(spk)) > 1 else (None, "clips (1 speaker)")
                for m in OURS:
                    if m not in res:
                        continue
                    a1 = [abs(float(r[METHODS[m][0]])) <= TOL for r in pos]
                    res[f"{m}_vs_syncnet_b"] = {**M.mcnemar(a1, b1), "unit": unit,
                                                "acc1f_diff_ci": M.acc_diff_ci(a1, b1, clusters, a.n_boot)}
            for rk in ("cos_recall", "eu_recall"):
                if pos and pos[0].get(rk) not in (None, ""):
                    res[rk] = float(np.mean([int(r[rk]) for r in pos]))
            for m, cal in cals.items():
                if m == "gcc_phat" and mode != "CAM":
                    continue
                pairs = calibration_pairs(cell)
                conf = cal.confidence(pairs)
                ek = METHODS[m][0]
                tol_c = cal.tol_frames * C.FRAME_S + 1e-6      # (28 Nov) the window this calibrator's confidence refers to
                correct = np.array([int(r["is_match"]) == 1 and abs(float(r[ek])) <= tol_c for r in pairs])
                st = cal.status(pairs)
                is_match = np.array([int(r["is_match"]) == 1 for r in pairs])
                res.setdefault(m, {}).update({
                    "ece": M.ece(conf, correct),
                    "reliability": M.reliability_bins(conf, correct),
                    "auto": M.precision_coverage_at(conf, correct, cal.theta),
                    **M.rejection_rates(st != "no_match", is_match),
                    "status_counts": {s: int((st == s).sum()) for s in ("auto", "review", "no_match")}})
            rep["cells"][f"{mode}_{lvl}"] = res

    # compact markdown table
    md += ["| Mode | Level | Method | n | Acc@1f | Acc@2f | EBU R37 | MAE ms | Median ms | P90 ms | Top-1 | MRR |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, res in rep["cells"].items():
        mode, lvl = key.split("_")
        for m in METHODS:
            if m in res and "acc1f" in res[m]:
                x = res[m]
                md.append(f"| {mode} | {lvl} | {m} | {x['n']} | {x['acc1f']:.3f} | {x['acc2f']:.3f} | {x['ebu_r37']:.3f} | "
                          f"{x['mae_ms']:.0f} | {x['median_ms']:.0f} | {x['p90_ms']:.0f} | "
                          f"{x.get('top1', float('nan')):.3f} | {x.get('mrr', float('nan')):.3f} |")
    md += ["", "Ours vs SyncNet (b), Acc@1f on the same clips (bootstrap over speakers, or over clips when the "
           "split has one speaker; approximate either way):", "",
           "| Mode | Level | Method | Only ours right | Only SyncNet (b) right | McNemar p | Diff | 95% interval | Resampled |",
           "|---|---|---|---|---|---|---|---|---|"]
    for key, res in rep["cells"].items():
        for m in OURS:
            if f"{m}_vs_syncnet_b" in res:
                t = res[f"{m}_vs_syncnet_b"]
                ci = t["acc1f_diff_ci"]
                md.append(f"| {key.replace('_', ' | ')} | {m} | {t['a_only']} | {t['b_only']} | {t['p']:.3g} | "
                          f"{ci['point']:+.3f} | [{ci['lo']:+.3f}, {ci['hi']:+.3f}] | {t['unit']} |")
    if any("cos_recall" in res for res in rep["cells"].values()):
        md += ["", "Coarse search recall (share of right files where some candidate is within 15 frames of the truth):", "",
               "| Mode | Level | Cosine top-n (m1) | Distance top-n (m1eu) |", "|---|---|---|---|"]
        for key, res in rep["cells"].items():
            if "cos_recall" in res:
                md.append(f"| {key.replace('_', ' | ')} | {res['cos_recall']:.3f} | {res['eu_recall']:.3f} |")
    if cals:
        md += ["", "Confidence (models and thresholds from Calib; 50 % no-match pairs):", "",
               "| Mode | Level | Method | ECE | Auto precision | Coverage | No-match rejection | False rejection |",
               "|---|---|---|---|---|---|---|---|"]
        for key, res in rep["cells"].items():
            for m in cals:
                x = res.get(m, {})
                if "ece" in x:
                    md.append(f"| {key.replace('_', ' | ')} | {m} | {x['ece']:.3f} | {x['auto']['precision']:.3f} | "
                              f"{x['auto']['coverage']:.3f} | {x['no_match_rejection']:.3f} | {x['false_rejection']:.3f} |")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(rep, indent=2, default=float))
    out.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
