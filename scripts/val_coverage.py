"""Which Val clips did each head's Val file cover, and what is its Acc@1f on the clips ALL of them share? (25 Nov)

Why: the heads were scored in different Colab sessions. If one Val file covers fewer clips than another (for example 200
of the 300 GRID Val clips), the Val reports are not on the same clips and a difference between two heads can come from the
clips, not from the head. This prints, for every Val set and every head: the number of clips, (GRID) the speakers, the
mean Acc@1f on its own clips, and the mean Acc@1f on the clips that every listed head has (the fair comparison).
Acc@1f = offset error within one frame (0.04 s) on the right-file rows, mean over the six mode x level cells.

  python scripts/val_coverage.py --eval-dir eval --tags m1_mixclean_seed0 m1_mixclean_small_seed0
"""
import argparse
import csv
import re
from pathlib import Path

TOL = 0.04 + 1e-6
CELLS = [f"{m}_{l}" for m in ("CAM", "VID") for l in ("C0", "C1", "C2")]


def load(path):
    out = {}
    for r in csv.DictReader(open(path)):
        if r.get("control") or int(r["is_match"]) != 1:
            continue
        out[(f"{r['mode']}_{r['level']}", r["clip"])] = float(abs(float(r["m1_err_s"])) <= TOL)
    return out


def mean_cells(d, clips=None):
    vals = []
    for c in CELLS:
        x = [v for (cell, clip), v in d.items() if cell == c and (clips is None or clip in clips)]
        if x:
            vals.append(sum(x) / len(x))
    return sum(vals) / len(vals) if vals else float("nan")


def speakers(clips):
    found = {}
    for c in clips:
        m = re.match(r"grid_(s\d+)_", c)
        if m:
            found[m.group(1)] = found.get(m.group(1), 0) + 1
    return ", ".join(f"{k}:{v}" for k, v in sorted(found.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--sets", nargs="+", default=["grid", "wildval", "avaclean2"])
    a = ap.parse_args()
    for name in a.sets:
        data = {t: load(Path(a.eval_dir) / f"val_{name}_{t}.csv") for t in a.tags
                if (Path(a.eval_dir) / f"val_{name}_{t}.csv").exists()}
        if not data:
            continue
        clip_sets = {t: {c for _, c in d} for t, d in data.items()}
        common = set.intersection(*clip_sets.values())
        print(f"\n=== {name}: {len(common)} clips are in every file ===")
        print(f"{'model':28s} {'clips':>6s} {'Acc@1f own clips':>17s} {'Acc@1f common clips':>20s}")
        for t, d in data.items():
            print(f"{t:28s} {len(clip_sets[t]):6d} {mean_cells(d):17.3f} {mean_cells(d, common):20.3f}")
            if name == "grid":
                print(f"{'':28s} speakers (clips): {speakers(clip_sets[t])}")
        if len({len(v) for v in clip_sets.values()}) > 1:
            print("-> NOT THE SAME CLIPS: compare the right-hand column, not the left one.")
        else:
            print("-> same number of clips in every file.")


if __name__ == "__main__":
    main()
