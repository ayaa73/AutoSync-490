"""Rewrite an evaluate.py CSV so M1 (the m1_* columns) uses the fused rule, without a SyncNet pass.

Works on files made by evaluate.py from 30 Oct on (they store every candidate). The previous m1_*
values are kept as m1h_* (the first rule) when the file has no m1h columns yet. Used for the Val file
made before the fused rule became the default; new runs of evaluate.py write the fused rule directly.

  python scripts/apply_rule.py --pred .../eval/val_m1_grid_seed0_v2.csv --out .../eval/val_m1_grid_seed0_v3.csv
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from autosync import constants as C  # noqa: E402
from autosync.inference.rules import fused_select  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import FIELDS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fuse-w", type=float, default=C.FUSE_W)
    a = ap.parse_args()
    with open(a.pred) as f:
        rows = list(csv.DictReader(f))
    if not rows or not rows[0].get("cands"):
        sys.exit("this CSV has no candidate column; rerun evaluate.py with the 30 Oct code")
    for r in rows:
        if not r.get("m1h_tau_s"):
            r.update(m1h_tau_s=r["m1_tau_s"], m1h_err_s=r["m1_err_s"], m1h_match_p=r["m1_match_p"])
        p = fused_select(json.loads(r["cands"]), a.fuse_w, float(r["b_tau_s"]))
        r.update(m1_tau_s=p["tau_s"], m1_match_p=p["match_p"], m1_offset_p=p["offset_p"], m1_margin=p["margin"],
                 rule=f"fused_w{a.fuse_w:g}")
        if r["is_match"] == "1":
            r["m1_err_s"] = p["tau_s"] - float(r["tau_s"])
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out}: {len(rows)} rows, M1 = fused rule (w = {a.fuse_w:g})")


if __name__ == "__main__":
    main()
