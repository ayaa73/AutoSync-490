"""Try candidate-selection rules offline on an evaluate.py CSV (Val only; Test stays closed).

Every row stores all coarse candidates of both searches with the head's outputs
([delta0, cosine score, mean distance, match logit, offset class, offset prob]), so a new
rule needs no SyncNet pass. The fused rule picks the candidate with the highest
    match logit - w * (distance - smallest candidate distance) / spread of candidate distances
then the head's offset class refines it. w = 0 is "head decides", large w is "SyncNet's
distance decides". "fused+b" keeps SyncNet (b)'s sub-frame offset when the chosen place agrees
with it within 2 frames. w is chosen on this split; confirm it on Calib before using it.

  python scripts/tune_rules.py --pred .../eval/val_m1_grid_seed0_v2.csv --out .../eval/val_rules.json
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from autosync import constants as C  # noqa: E402
from autosync.inference.rules import fused_select  # noqa: E402

TOL = C.TOL_PRIMARY_FRAMES * C.FRAME_S + 1e-6
W_GRID = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 1e6)


def fused_tau(cands, w, b_tau=None):
    return fused_select(cands, w, b_tau)["tau_s"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    with open(a.pred) as f:
        pos = [r for r in csv.DictReader(f) if r["is_match"] == "1"]
    if not pos or not pos[0].get("cands"):
        sys.exit("this CSV has no candidate column; rerun evaluate.py with the 30 Oct code")
    if pos[0]["split"] == "test":
        sys.exit("rules are chosen on Val/Calib, never on Test")
    cells = sorted({(r["mode"], r["level"]) for r in pos})
    for r in pos:
        r["_c"] = json.loads(r["cands"])
    res, res_b = {}, {}
    for w in W_GRID:
        for out, use_b in ((res, False), (res_b, True)):
            hits = {k: [] for k in cells}
            for r in pos:
                t = fused_tau(r["_c"], w, float(r["b_tau_s"]) if use_b else None)
                hits[(r["mode"], r["level"])].append(abs(t - float(r["tau_s"])) <= TOL)
            out[w] = {f"{m}_{l}": float(np.mean(h)) for (m, l), h in hits.items()}
            out[w]["mean"] = float(np.mean([out[w][f"{m}_{l}"] for m, l in cells]))
    fixed = {}
    names = [("syncnet_b", "b_err_s"), ("m1", "m1_err_s"), ("m1h", "m1h_err_s"), ("hyb", "hyb_err_s"),
             ("m1eu", "m1eu_err_s")]
    for name, key in [(n, k) for n, k in names if pos[0].get(k) not in (None, "")]:
        fixed[name] = {f"{m}_{l}": float(np.mean([abs(float(r[key])) <= TOL for r in pos
                                                  if (r["mode"], r["level"]) == (m, l)])) for m, l in cells}
        fixed[name]["mean"] = float(np.mean([fixed[name][f"{m}_{l}"] for m, l in cells]))
    best = max(W_GRID, key=lambda w: res[w]["mean"])
    best_b = max(W_GRID, key=lambda w: res_b[w]["mean"])
    cols = [f"{m}_{l}" for m, l in cells] + ["mean"]
    print("| Rule | " + " | ".join(cols) + " |")
    print("|---" * (len(cols) + 1) + "|")
    for name, x in fixed.items():
        print(f"| {name} | " + " | ".join(f"{x[c]:.3f}" for c in cols) + " |")
    for out, name, bw in ((res, "fused", best), (res_b, "fused+b", best_b)):
        for w in W_GRID:
            tag = f"{name} w=" + ("inf" if w >= 1e6 else f"{w:g}") + (" (best)" if w == bw else "")
            print(f"| {tag} | " + " | ".join(f"{out[w][c]:.3f}" for c in cols) + " |")
    if a.out:
        Path(a.out).write_text(json.dumps({"split": pos[0]["split"], "fixed": fixed,
                                           "fused": {str(w): v for w, v in res.items()}, "best_w": best,
                                           "fused_b": {str(w): v for w, v in res_b.items()}, "best_w_b": best_b},
                                          indent=2))


if __name__ == "__main__":
    main()
