"""Does a second pretrained lip-sync expert help? (16 Nov; offline, no GPU)

Reads evaluate.py CSVs made with --w2l (Wav2Lip's lip-sync expert next to SyncNet) and compares, per cell
(mode x level), Acc@1f of
  syncnet_b   SyncNet's own rule
  wav2lip     the second expert's own rule (best mean cosine similarity)
  m1          AutoSync M1 as it is (fused rule, SyncNet only)
  m1+w2       the fused rule where the second expert also votes, weight w2 (inference.rules.fused2_select)
w2 (and whether the vote is read at the coarse place or at the head-refined offset) is CHOSEN on --choose
(Val) and only CHECKED on --check (Calib), so the reported gain is not tuned on the data it is measured on.

  python scripts/tune_expert2.py --choose val_grid_w2.csv val_avaclean2_w2.csv --check calib_w2.csv --out expert2.json
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from autosync import constants as C  # noqa: E402
from autosync.inference.rules import fused2_select  # noqa: E402

TOL = C.TOL_PRIMARY_FRAMES * C.FRAME_S + 1e-6
W2_GRID = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
CELLS = [f"{m}_{l}" for m in C.MODES for l in C.LEVELS]       # CAM_C0 .. VID_C2


def load(paths):
    pos = []
    for p in paths:
        with open(p) as f:
            for r in csv.DictReader(f):
                if r["is_match"] != "1":
                    continue
                if r["split"] == "test":
                    sys.exit("the second expert's weight is chosen on Val/Calib, never on Test")
                if not r.get("cands2"):
                    sys.exit(f"{p} has no cands2 column: run evaluate.py with --w2l")
                r["_c2"], r["_src"] = json.loads(r["cands2"]), Path(p).stem
                pos.append(r)
    return pos


def table(pos, w2, at, w=C.FUSE_W):
    """{cell: Acc@1f} for each method; m1+w2 with the given weight."""
    out = {}
    for name in ("syncnet_b", "wav2lip", "m1", "m1+w2"):
        hit = {c: [] for c in CELLS}
        for r in pos:
            if name == "m1+w2":
                t = fused2_select(r["_c2"], w, w2, float(r["b_tau_s"]), at=at)["tau_s"]
                e = t - float(r["tau_s"])
            else:
                e = float(r[{"syncnet_b": "b_err_s", "wav2lip": "w2_err_s", "m1": "m1_err_s"}[name]])
            hit[f"{r['mode']}_{r['level']}"].append(abs(e) <= TOL)
        out[name] = {c: float(np.mean(h)) for c, h in hit.items() if h}
        out[name]["mean"] = float(np.mean(list(out[name].values())))
        out[name]["n"] = len(pos)
    return out


def show(title, t):
    cols = [c for c in CELLS if c in t["m1"]] + ["mean"]
    print(f"\n{title}\n| method | " + " | ".join(cols) + " |\n" + "|---" * (len(cols) + 1) + "|")
    for name, x in t.items():
        print(f"| {name} | " + " | ".join(f"{x[c]:.3f}" for c in cols) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--choose", nargs="+", required=True, help="Val CSVs (made with --w2l): w2 is chosen here")
    ap.add_argument("--check", nargs="*", default=[], help="Calib CSVs: the chosen w2 is only checked here")
    ap.add_argument("--out")
    a = ap.parse_args()
    pos = load(a.choose)
    print(f"{len(pos)} matching pairs to choose on ({', '.join(sorted({r['_src'] for r in pos}))})")
    scores = {(w2, at): table(pos, w2, at)["m1+w2"]["mean"] for w2 in W2_GRID for at in ("d0", "ref")}
    print("\nmean Acc@1f of m1+w2 on the choose set:")
    for at in ("d0", "ref"):
        print(f"  vote at {at:3s}: " + "  ".join(f"w2={w2:g}: {scores[(w2, at)]:.3f}" for w2 in W2_GRID))
    w2, at = max(scores, key=scores.get)
    res = {"w2": w2, "at": at, "fuse_w": C.FUSE_W}
    for src in sorted({r["_src"] for r in pos}):
        t = table([r for r in pos if r["_src"] == src], w2, at)
        show(f"CHOOSE set {src} (w2 = {w2:g}, vote at {at})", t)
        res[f"choose_{src}"] = t
    if a.check:
        chk = load(a.check)
        for src in sorted({r["_src"] for r in chk}):
            t = table([r for r in chk if r["_src"] == src], w2, at)
            show(f"CHECK set {src} (w2 fixed from the choose set)", t)
            res[f"check_{src}"] = t
        gain = np.mean([res[k]["m1+w2"]["mean"] - res[k]["m1"]["mean"] for k in res if k.startswith("check_")])
        print(f"\nmean gain of m1+w2 over m1 on the check set: {100 * gain:+.1f} points")
        res["check_gain_points"] = float(100 * gain)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))
        print("wrote", a.out)


if __name__ == "__main__":
    main()
