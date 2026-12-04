"""Rebuild the locked-test headline table (Acc@2f = within 80 ms) from the per-clip files.

Run:  python scripts/rebuild_locked_table.py
Reads results/per_clip/T1_grid.csv.gz and T_crema.csv.gz (and T_shofo.csv.gz if present).
Only right-file pairs (is_match == 1) are scored. AutoSync = m1_err_s plus the +16.7 ms
timing fix; SyncNet alone = b_err_s. Expected (results/LOCKED_TEST_RESULTS_28Nov.md):
GRID .755 vs .729, CREMA-D .795 vs .779, Shofo .795 vs .791 (tolerance: +/- .001).
"""
import os
import pandas as pd

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "per_clip")
FIX, WINDOW = 0.0167, 0.0801
EXPECTED = {"T1_grid": (.755, .729), "T_crema": (.795, .779), "T_shofo": (.795, .791)}
CELLS = [("CAM", "C0"), ("CAM", "C1"), ("CAM", "C2"), ("VID", "C0"), ("VID", "C1"), ("VID", "C2")]

for name, (want_a, want_b) in EXPECTED.items():
    path = os.path.join(HERE, name + ".csv.gz")
    if not os.path.exists(path):
        print(f"{name}: file not in repo, skipped")
        continue
    d = pd.read_csv(path, usecols=["level", "mode", "is_match", "m1_err_s", "b_err_s"])
    d = d[d.is_match == 1]
    a, b = [], []
    for mode, level in CELLS:
        c = d[(d["mode"] == mode) & (d["level"] == level)]
        a.append(((c.m1_err_s + FIX).abs() <= WINDOW).mean())
        b.append((c.b_err_s.abs() <= WINDOW).mean())
    ma, mb = sum(a) / 6, sum(b) / 6
    ok = abs(ma - want_a) <= .001 and abs(mb - want_b) <= .001
    print(f"{name}: AutoSync cells {[round(float(x), 3) for x in a]} mean {ma:.3f} (reported {want_a}) | "
          f"SyncNet alone mean {mb:.3f} (reported {want_b}) -> {'MATCH' if ok else 'DIFFERENT'}")
