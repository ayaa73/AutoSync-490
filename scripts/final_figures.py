"""Final evaluation figures and statistics (24 Nov, after the professor's feedback). Run on the FROZEN system only.

For every prediction CSV (evaluate.py output, Val or - after the freeze - test):
  * Acc@1f per cell (mode x level) with a 95 % bootstrap confidence interval (resampling clips, 2000 rounds)
  * McNemar test, face model vs SyncNet alone, on the right-file rows (paired, exact binomial)
  * confusion matrix of the tool's decision (auto / review / no match) vs the truth (right file / wrong file)
  * ROC curve + AUC of the match probability (right file vs wrong file)
  * reliability plot: confidence vs how often the answer is really right (10 bins) + expected calibration error
and writes summary.json, summary.md and the PNGs into --out.

  python scripts/final_figures.py --pred grid=eval/val_grid_T.csv wildval=eval/val_wildval_T.csv \
      --conf eval/confidence_T.json --out eval/figures_T
"""
import argparse
import csv
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from autosync.eval.confidence import calibration_pairs, load_face_calibrator  # noqa: E402

TOL = 0.04 + 1e-6
CELLS = ["CAM_C0", "CAM_C1", "CAM_C2", "VID_C0", "VID_C1", "VID_C2"]
DECISIONS = ["auto", "review", "no_match"]


def bootstrap_ci(clip_ids, correct, n=2000, seed=0):
    """95 % percentile interval of the mean, resampling whole clips (rows of one clip move together)."""
    clips = sorted(set(clip_ids))
    idx = {c: i for i, c in enumerate(clips)}
    s, k = np.zeros(len(clips)), np.zeros(len(clips))
    for c, v in zip(clip_ids, correct):
        s[idx[c]] += v
        k[idx[c]] += 1
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(clips), size=(n, len(clips)))
    means = s[pick].sum(1) / np.maximum(k[pick].sum(1), 1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def mcnemar(a, b):
    """Exact two-sided McNemar p-value for paired right/wrong answers a, b."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    k = min(n01, n10)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return n01, n10, float(min(1.0, p))


def roc(scores, labels):
    order = np.argsort(-np.asarray(scores))
    y = np.asarray(labels, bool)[order]
    tp, fp = np.cumsum(y), np.cumsum(~y)
    tpr = np.concatenate([[0], tp / max(y.sum(), 1)])
    fpr = np.concatenate([[0], fp / max((~y).sum(), 1)])
    return fpr, tpr, float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))


def reliability(conf, right, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    out, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & ((conf < hi) | (hi == 1.0))
        if m.any():
            out.append((float(conf[m].mean()), float(right[m].mean()), int(m.sum())))
            ece += m.sum() / len(conf) * abs(conf[m].mean() - right[m].mean())
    return out, float(ece)


def analyse(rows, cal, bias_s=0.0):
    """(28 Nov) bias_s = the tool's timing fix (offset_bias_s of the confidence file) is added to every face-model error, as
    the tool does; the calibrator's own window (tol_frames: 1 = 40 ms before 28 Nov, 2 = 80 ms) defines "right" for the
    reliability plot and the ECE. Acc@1f, Acc@2f and Acc@5f are all given."""
    tol_cal = getattr(cal, "tol_frames", 1) * 0.04 + 1e-6
    if bias_s:
        rows = [dict(r, m1_err_s=f"{float(r['m1_err_s']) + bias_s:.6f}") if r.get("m1_err_s") not in (None, "") else r
                for r in rows]
    rights = [r for r in rows if int(r["is_match"]) == 1]
    res = {"cells": {}, "window_ms": float(tol_cal * 1000 // 1), "bias_s": bias_s}
    for cell in CELLS:
        mode, level = cell.split("_")
        rs = [r for r in rights if r["mode"] == mode and r["level"] == level]
        if not rs:
            continue
        m1 = np.array([abs(float(r["m1_err_s"])) <= TOL for r in rs])
        b = np.array([abs(float(r["b_err_s"])) <= TOL for r in rs]) if "b_err_s" in rs[0] else None
        lo, hi = bootstrap_ci([r["clip"] for r in rs], m1)
        m5 = np.array([abs(float(r["m1_err_s"])) <= 5 * 0.04 + 1e-6 for r in rs])
        m2 = np.array([abs(float(r["m1_err_s"])) <= 2 * 0.04 + 1e-6 for r in rs])
        lo2, hi2 = bootstrap_ci([r["clip"] for r in rs], m2)
        res["cells"][cell] = {"n": len(rs), "acc1f": float(m1.mean()), "ci95": [lo, hi], "acc5f": float(m5.mean()),
                              "acc2f": float(m2.mean()), "ci95_2f": [lo2, hi2]}
        if b is not None:
            res["cells"][cell]["syncnet_acc1f"] = float(b.mean())
            res["cells"][cell]["syncnet_acc2f"] = float(np.mean([abs(float(r["b_err_s"])) <= 2 * 0.04 + 1e-6 for r in rs]))
    m1 = np.array([abs(float(r["m1_err_s"])) <= TOL for r in rights])
    if rights and "b_err_s" in rights[0]:
        b = np.array([abs(float(r["b_err_s"])) <= TOL for r in rights])
        n01, n10, p = mcnemar(m1, b)
        res["mcnemar_vs_syncnet"] = {"model_only_right": n01, "syncnet_only_right": n10, "p": p}
    pairs = calibration_pairs(rows)
    is_match = np.array([int(r["is_match"]) == 1 for r in pairs])
    right = np.array([int(r["is_match"]) == 1 and abs(float(r["m1_err_s"])) <= tol_cal for r in pairs])
    st = cal.status(pairs)
    st = np.where(np.isin(st, ["auto", "no_match"]), st, "review")
    res["confusion"] = {truth: {d: int(((st == d) & (is_match == (truth == "right file"))).sum()) for d in DECISIONS}
                        for truth in ("right file", "wrong file")}
    mp = cal.match_probability(pairs)
    fpr, tpr, auc = roc(mp, is_match)
    res["match_auc"] = auc
    res["match_auc_by_level"] = {}                       # (24 Nov) where the "right audio?" decision is hard: C2
    for lvl in sorted({r["level"] for r in pairs}):
        idx = np.array([r["level"] == lvl for r in pairs])
        if is_match[idx].any() and (~is_match[idx]).any():
            res["match_auc_by_level"][lvl] = roc(mp[idx], is_match[idx])[2]
    conf = cal.confidence(pairs)
    rel, ece = reliability(conf, right)
    res["reliability"], res["ece"] = rel, ece
    return res, (fpr, tpr), rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", nargs="+", required=True, help="name=predictions.csv")
    ap.add_argument("--conf", required=True, help="the frozen calibrator file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--no-bias", action="store_true", help="do not add the tool's timing fix (offset_bias_s) to the errors")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    conf_json = json.loads(Path(a.conf).read_text())
    cal = load_face_calibrator(conf_json)
    bias_s = 0.0 if a.no_bias else float(conf_json.get("offset_bias_s", 0.0))
    print(f"window of error behind the confidence: {getattr(cal, 'tol_frames', 1) * 40} ms; timing fix added to the errors: {bias_s * 1000:+.1f} ms")
    summary, curves = {}, {}
    for item in a.pred:
        name, _, path = item.partition("=")
        with open(path) as f:
            rows = [r for r in csv.DictReader(f) if not r.get("control")]
        summary[name], curves[name], _ = analyse(rows, cal, bias_s)

    lines = ["# Final figures", "", "| set | cell | n | Acc@1f | 95 % CI | Acc@5f | SyncNet alone |", "|---|---|---|---|---|---|---|"]
    for name, r in summary.items():
        for cell, x in r["cells"].items():
            lines.append(f"| {name} | {cell} | {x['n']} | {x['acc1f']:.3f} | {x['ci95'][0]:.3f}-{x['ci95'][1]:.3f} | {x['acc5f']:.3f} | "
                         f"{x.get('syncnet_acc1f', float('nan')):.3f} |")
    lines += ["", "| set | cell | n | Acc@2f (80 ms) | 95 % CI | SyncNet alone |", "|---|---|---|---|---|---|"]
    for name, r in summary.items():
        for cell, x in r["cells"].items():
            lines.append(f"| {name} | {cell} | {x['n']} | {x['acc2f']:.3f} | {x['ci95_2f'][0]:.3f}-{x['ci95_2f'][1]:.3f} | "
                         f"{x.get('syncnet_acc2f', float('nan')):.3f} |")
    lines += ["", "| set | McNemar (model only right / SyncNet only right, p) | match AUC | AUC C0 / C1 / C2 | ECE | auto on right file | auto on wrong file | no match on wrong file |",
              "|---|---|---|---|---|---|---|---|"]
    for name, r in summary.items():
        m = r.get("mcnemar_vs_syncnet", {})
        c = r["confusion"]
        lines.append(f"| {name} | {m.get('model_only_right', '-')} / {m.get('syncnet_only_right', '-')}, p={m.get('p', float('nan')):.2g} | "
                     f"{r['match_auc']:.3f} | " + " / ".join(f"{r['match_auc_by_level'].get(l, float('nan')):.2f}" for l in ("C0", "C1", "C2")) +
                     f" | {r['ece']:.3f} | {c['right file']['auto']} of {sum(c['right file'].values())} | "
                     f"{c['wrong file']['auto']} of {sum(c['wrong file'].values())} | "
                     f"{c['wrong file']['no_match']} of {sum(c['wrong file'].values())} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n".join(lines))

    if not a.no_plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        for name, (fpr, tpr) in curves.items():
            ax.plot(fpr, tpr, label=f"{name} (AUC {summary[name]['match_auc']:.2f})")
        ax.plot([0, 1], [0, 1], ":", color="grey")
        ax.set(xlabel="false positive rate (wrong file called match)", ylabel="true positive rate", title="Match ROC")
        ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(out / "roc.png", dpi=150); plt.close(fig)
        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        for name, r in summary.items():
            c, acc, _ = zip(*r["reliability"]) if r["reliability"] else ([], [], [])
            ax.plot(c, acc, "o-", label=f"{name} (ECE {r['ece']:.3f})")
        ax.plot([0, 1], [0, 1], ":", color="grey")
        ax.set(xlabel="confidence", ylabel="share really right", title="Reliability")
        ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(out / "reliability.png", dpi=150); plt.close(fig)
        for name, r in summary.items():
            m = np.array([[r["confusion"][t][d] for d in DECISIONS] for t in ("right file", "wrong file")])
            fig, ax = plt.subplots(figsize=(4.5, 2.8))
            ax.imshow(m, cmap="Blues")
            for i in range(2):
                for j in range(3):
                    ax.text(j, i, str(m[i, j]), ha="center", va="center", color="black")
            ax.set_xticks(range(3), DECISIONS); ax.set_yticks(range(2), ["right file", "wrong file"])
            ax.set_title(f"Decisions: {name}")
            fig.tight_layout(); fig.savefig(out / f"confusion_{name}.png", dpi=150); plt.close(fig)
    print(f"written: {out}")


if __name__ == "__main__":
    main()
