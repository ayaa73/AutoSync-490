"""Which part picks the right audio file? SyncNet-only vs head-only vs both (31 Oct review, change 3).

The "right file" model (w_match) is a logistic regression on Calib. Here the same model is fitted
three times on the same Calib pairs with different inputs, then scored on Val:
  A  SyncNet only      b_conf (SyncNet's own confidence), log_len
  B  head only         head match logit, head offset logit, margin, log_len, face coverage
  C  both              all of the above (= the w_match model in the report)
plus the raw scores with no fitting (SyncNet b_conf, head match probability). Same rows, same
fitting, same Val clips, so a difference between A and C is what the trained head adds.

Metrics per cell: Top-1 and MRR (rank the clip's own recorder among the M files of its group),
AUC (match vs no-match over all pairs), and paired McNemar tests of C vs A on Top-1.

  python scripts/match_ablation.py --calib .../eval/calib_m1_grid_seed0.csv --val .../eval/val_m1_grid_seed0_v3.csv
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
from autosync.eval.confidence import _logit, calibration_pairs, fit_logistic  # noqa: E402

FEATS = {
    "A_syncnet": ("b_conf", "log_len"),
    "B_head": ("logit_match", "logit_offset", "margin", "log_len", "face_cov"),
    "C_both": ("logit_match", "logit_offset", "margin", "log_len", "face_cov", "b_conf"),
}
RAW = {"raw_syncnet_b_conf": "b_conf", "raw_head_match_p": "logit_match"}


def features(r):
    return {"logit_match": float(_logit(float(r["m1_match_p"]))), "logit_offset": float(_logit(float(r["m1_offset_p"]))),
            "margin": float(r["m1_margin"]), "log_len": float(np.log(max(1e-3, float(r["video_s"])))),
            "face_cov": float(r.get("face_cov") or 1.0), "b_conf": float(r.get("b_conf") or 0.0)}


def auc(score, y):
    """Probability that a random match scores above a random no-match (ties count half)."""
    s, y = np.asarray(score, float), np.asarray(y, bool)
    if y.all() or (~y).all():
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    r = np.empty(len(s)); r[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):                                     # average ranks of ties
        k = s == v
        r[k] = r[k].mean()
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def top1_per_clip(rows, score):
    """{clip key: 1 if the clip's own recorder has the highest score in its group}."""
    by = {}
    for r, s in zip(rows, score):
        by.setdefault((r["group"], r["level"], r["mode"], r["clip"]), []).append((s, int(r["is_match"])))
    out = {}
    for k, xs in by.items():
        if len(xs) > 1 and any(m for _, m in xs):
            s = np.array([x for x, _ in xs]); t = [i for i, (_, m) in enumerate(xs) if m]
            out[k] = int(M.ranks_of_true(s[None], t)[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    with open(a.calib) as f:
        cal = [r for r in csv.DictReader(f) if not r.get("control")]
    with open(a.val) as f:
        val = [r for r in csv.DictReader(f) if not r.get("control")]
    if val[0]["split"] == "test" or cal[0]["split"] != "calib":
        sys.exit("fit on Calib, score on Val; the test split stays closed")
    pairs = calibration_pairs(cal)
    Fc = [features(r) for r in pairs]
    Fv = [features(r) for r in val]
    yc = np.array([int(r["is_match"]) for r in pairs], float)
    scores = {}
    for name, keys in FEATS.items():
        X = np.array([[f[k] for k in keys] for f in Fc])
        mu, sd, w = fit_logistic(X, yc)
        Xv = np.array([[f[k] for k in keys] for f in Fv])
        scores[name] = np.c_[np.ones(len(Xv)), (Xv - mu) / sd] @ w     # logit; ranking is the same
    for name, k in RAW.items():
        scores[name] = np.array([f[k] for f in Fv])
    cells = sorted({(r["mode"], r["level"]) for r in val})
    res = {}
    for mode, lvl in cells:
        idx = [i for i, r in enumerate(val) if r["mode"] == mode and r["level"] == lvl]
        rows = [val[i] for i in idx]
        y = [int(r["is_match"]) for r in rows]
        cell = {}
        for name, s in scores.items():
            t1 = top1_per_clip(rows, s[idx])
            cell[name] = {**M.top1_mrr(list(t1.values())), "auc": auc(s[idx], y), "_t1": t1}
        a1 = cell["A_syncnet"].pop("_t1"); c1 = cell["C_both"].pop("_t1"); b1 = cell["B_head"].pop("_t1")
        for v in cell.values():
            v.pop("_t1", None)
        keys = sorted(set(a1) & set(c1))
        cell["C_vs_A"] = M.mcnemar([c1[k] == 1 for k in keys], [a1[k] == 1 for k in keys])
        cell["B_vs_A"] = M.mcnemar([b1[k] == 1 for k in keys], [a1[k] == 1 for k in keys])
        res[f"{mode}_{lvl}"] = cell
    names = list(scores)
    print("Top-1 (AUC) on Val, models fitted on Calib pairs:\n")
    print("| Mode | Level | " + " | ".join(names) + " | C vs A: only C right / only A right, p |")
    print("|---|---|" + "---|" * len(names) + "---|")
    for key, cell in res.items():
        t = cell["C_vs_A"]
        print(f"| {key.replace('_', ' | ')} | " + " | ".join(f"{cell[n]['top1']:.3f} ({cell[n]['auc']:.3f})" for n in names)
              + f" | {t['a_only']} / {t['b_only']}, p = {t['p']:.3g} |")
    means = {n: float(np.mean([c[n]["top1"] for c in res.values()])) for n in names}
    print("| mean | | " + " | ".join(f"{means[n]:.3f}" for n in names) + " | |")
    if a.out:
        Path(a.out).write_text(json.dumps({"cells": res, "mean_top1": means, "features": FEATS}, indent=2, default=float))


if __name__ == "__main__":
    main()
