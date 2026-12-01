"""Paired comparison of two heads on the SAME Val rows (25 Nov, for the freeze choice and the report's A/B test).

evaluate.py draws the same groups, offsets and damages for every model (fixed seeds), so row i of one model's CSV is the
same test case as row i of the other's. For each Val set this reports, per cell (mode x level) and overall (mean of the
six cell means, as everywhere else): Acc@1f of A, Acc@1f of B, the difference B - A with a 95 % bootstrap confidence
interval that resamples CLIPS (rows of one clip are not independent), and an exact McNemar test on the pooled rows
(only a rough guide, because those rows are not independent either).
Non-inferiority: B is called "not worse than A by more than --margin" when the lower end of the CI of the overall
difference is >= -margin (default 1 point).

  python scripts/compare_models.py --names final small \
      --pair grid=eval/val_grid_A.csv,eval/val_grid_B.csv --pair wildval=eval/val_wildval_A.csv,eval/val_wildval_B.csv
"""
import argparse
import csv
import json
from math import comb
from pathlib import Path

import numpy as np

TOL = 0.04 + 1e-6
CELLS = [f"{m}_{l}" for m in ("CAM", "VID") for l in ("C0", "C1", "C2")]


def load(path):
    """{(cell, clip): 1.0 if the offset is within one frame else 0.0} for the right-file rows."""
    out = {}
    for r in csv.DictReader(open(path)):
        if r.get("control") or int(r["is_match"]) != 1:
            continue
        out[(f"{r['mode']}_{r['level']}", r["clip"])] = float(abs(float(r["m1_err_s"])) <= TOL)
    return out


def mcnemar_exact(n01, n10):
    """Two-sided exact binomial p for the discordant pairs (n01: A wrong & B right, n10: A right & B wrong)."""
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(a, b, rounds=2000, seed=0):
    keys = sorted(set(a) & set(b))
    clips = sorted({c for _, c in keys})
    ci = {c: i for i, c in enumerate(clips)}
    cells = [c for c in CELLS if any(k[0] == c for k in keys)]
    xi = {c: i for i, c in enumerate(cells)}
    A = np.full((len(clips), len(cells)), np.nan)
    B = np.full_like(A, np.nan)
    for (cell, clip) in keys:
        A[ci[clip], xi[cell]], B[ci[clip], xi[cell]] = a[(cell, clip)], b[(cell, clip)]
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(clips), size=(rounds, len(clips)))
    res = {"n_clips": len(clips), "n_rows": len(keys), "cells": {}}
    boots = []
    for j, cell in enumerate(cells):
        d = B[:, j] - A[:, j]
        ok = ~np.isnan(d)
        dm = [np.nanmean(np.where(ok[p], d[p], np.nan)) if ok[p].any() else np.nan for p in pick]
        boots.append(dm)
        res["cells"][cell] = {"a": float(np.nanmean(A[:, j])), "b": float(np.nanmean(B[:, j])),
                              "diff": float(np.nanmean(d)), "ci95": [float(np.nanpercentile(dm, 2.5)), float(np.nanpercentile(dm, 97.5))]}
    mean_boot = np.nanmean(np.array(boots), axis=0)
    diff = float(np.mean([v["diff"] for v in res["cells"].values()]))
    res["overall"] = {"a": float(np.mean([v["a"] for v in res["cells"].values()])),
                      "b": float(np.mean([v["b"] for v in res["cells"].values()])), "diff": diff,
                      "ci95": [float(np.percentile(mean_boot, 2.5)), float(np.percentile(mean_boot, 97.5))]}
    va, vb = np.array([a[k] for k in keys]), np.array([b[k] for k in keys])
    n01, n10 = int(((va == 0) & (vb == 1)).sum()), int(((va == 1) & (vb == 0)).sum())
    res["mcnemar"] = {"a_wrong_b_right": n01, "a_right_b_wrong": n10, "p_exact": mcnemar_exact(n01, n10)}
    return res


def speaker_of(clip):
    """'grid_s13_bbaf2n' -> 's13' (only GRID clips carry a speaker in their id)."""
    parts = clip.split("_")
    return parts[1] if len(parts) > 2 and parts[0] == "grid" else None


def by_speaker(la, lb):
    """{speaker: paired(...)} on the clips of each GRID speaker (needs >= 2 speakers to be useful)."""
    spk = sorted({speaker_of(c) for _, c in la if speaker_of(c)})
    out = {}
    for sp in spk:
        a = {k: v for k, v in la.items() if speaker_of(k[1]) == sp}
        b = {k: v for k, v in lb.items() if speaker_of(k[1]) == sp}
        if a and b:
            out[sp] = paired(a, b)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs=2, required=True, metavar=("A", "B"))
    ap.add_argument("--pair", action="append", required=True, help="set=A.csv,B.csv (repeat for each Val set)")
    ap.add_argument("--margin", type=float, default=0.01, help="non-inferiority margin in Acc@1f (0.01 = 1 point)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    na, nb = a.names
    allres, lines = {}, []
    lines.append(f"| Val set | {na} | {nb} | {nb} - {na} (95 % CI) | not worse than {a.margin * 100:g} point? | McNemar p (rough) |")
    lines.append("|---|---|---|---|---|---|")
    for item in a.pair:
        name, files = item.split("=", 1)
        fa, fb = files.split(",")
        la, lb = load(fa), load(fb)
        r = paired(la, lb)
        r["clips_a"], r["clips_b"] = len({c for _, c in la}), len({c for _, c in lb})
        r["by_speaker"] = by_speaker(la, lb) if len({speaker_of(c) for _, c in la} - {None}) >= 2 else {}
        allres[name] = r
        o = r["overall"]
        ok = o["ci95"][0] >= -a.margin
        r["non_inferior"] = bool(ok)
        if r["clips_a"] != r["clips_b"] or r["n_clips"] != r["clips_a"]:
            print(f"WARNING {name}: {na} has {r['clips_a']} clips, {nb} has {r['clips_b']}, only {r['n_clips']} are in both; "
                  "only those are compared (the table's own Acc@1f numbers can differ from the Val reports).")
        lines.append(f"| {name} ({r['n_clips']} clips) | {o['a']:.3f} | {o['b']:.3f} | {o['diff'] * 100:+.1f} points "
                     f"({o['ci95'][0] * 100:+.1f} to {o['ci95'][1] * 100:+.1f}) | {'YES' if ok else 'NO'} | {r['mcnemar']['p_exact']:.2f} |")
    lines += ["", "Per cell (difference in points, 95 % CI):", "", "| Val set | " + " | ".join(CELLS) + " |", "|---|" + "---|" * len(CELLS)]
    for name, r in allres.items():
        lines.append(f"| {name} | " + " | ".join(
            f"{r['cells'][c]['diff'] * 100:+.1f} ({r['cells'][c]['ci95'][0] * 100:+.1f}..{r['cells'][c]['ci95'][1] * 100:+.1f})"
            if c in r["cells"] else "-" for c in CELLS) + " |")
    for name, r in allres.items():
        if r.get("by_speaker"):
            lines += ["", f"Per speaker in {name} ({nb} - {na} in points, 95 % CI resampling that speaker's clips; one speaker = a rough guide only):", "",
                      f"| speaker | clips | {na} | {nb} | difference |", "|---|---|---|---|---|"]
            for sp, x in r["by_speaker"].items():
                o = x["overall"]
                lines.append(f"| {sp} | {x['n_clips']} | {o['a']:.3f} | {o['b']:.3f} | {o['diff'] * 100:+.1f} ({o['ci95'][0] * 100:+.1f} to {o['ci95'][1] * 100:+.1f}) |")
    md = "\n".join(lines) + "\n"
    print(md)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).with_suffix(".json").write_text(json.dumps(allres, indent=2))
        Path(a.out).with_suffix(".md").write_text(md)


if __name__ == "__main__":
    main()
