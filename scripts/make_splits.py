"""Lever 5: make the frozen split manifests (plan v6, section 03; day 4).

Writes data/manifests/{grid,crema,ava}_splits.csv (one row per split unit),
data/manifests/sources.csv (one row per source clip), and hashes.json, then runs the
leakage check. Run once with the fixed seed, commit the outputs, never regenerate.

  python scripts/make_splits.py --grid-root /content/data/raw/grid \
      --grid-genders configs/grid_genders.csv --crema-root /content/data/raw/crema-d \
      [--ava-train-labels .../ava_activespeaker_train_v1.0 --ava-val-labels .../ava_activespeaker_val_v1.0] \
      --out data/manifests --seed 0
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from autosync.data import sources, splits as S  # noqa: E402


def read_genders(path):
    if not path:
        return None
    with open(path) as f:
        g = {r["speaker"].strip(): r["gender"].strip().upper() for r in csv.DictReader(f)}
    return g if all(g.values()) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid-root")
    ap.add_argument("--grid-genders", help="CSV speaker,gender (fill from the GRID documentation)")
    ap.add_argument("--crema-root")
    ap.add_argument("--ava-train-labels")
    ap.add_argument("--ava-val-labels")
    ap.add_argument("--out", default="data/manifests")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, hashes, unit_split = [], {}, {}

    genders = read_genders(a.grid_genders)
    gs = S.grid_splits(a.seed, genders)
    print("GRID split units:", {k: sorted(s for s, v in gs.items() if v == k) for k in S.GRID_COUNTS},
          "(gender-balanced)" if genders else "(no gender file: plain seeded shuffle)")
    unit_split["grid"] = gs
    if a.grid_root:
        g = sources.scan_grid(a.grid_root)
        missing = sorted({r["speaker"] for r in g} - set(gs))
        if missing:
            sys.exit(f"GRID speakers not in the split list: {missing}")
        for r in g:
            r["split"] = gs[r["speaker"]]
        rows += g
        print(f"GRID clips found: {len(g)} from {len({r['speaker'] for r in g})} speakers")

    if a.crema_root:
        c = sources.scan_crema(a.crema_root)
        unit_split["crema"] = S.crema_splits(sorted({r["speaker"] for r in c}))
        rows += c
        print(f"CREMA-D clips found: {len(c)} from {len(unit_split['crema'])} actors (all test)")

    if a.ava_train_labels and a.ava_val_labels:
        tr, va = sources.ava_film_ids(a.ava_train_labels), sources.ava_film_ids(a.ava_val_labels)
        unit_split["ava"] = S.ava_splits(tr, va, a.seed)
        print(f"AVA films: {len(tr)} train-split, {len(va)} val-split ->",
              {k: sum(v == k for v in unit_split['ava'].values()) for k in ('train', 'val', 'calib', 'test', 'unused')})

    for name, m in unit_split.items():
        p = out / f"{name}_splits.csv"
        with open(p, "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["unit", "split"])
            for k in sorted(m):
                w.writerow([k, m[k]])
        hashes[p.name] = S.sha256_file(p)
    if rows:
        S.check_no_leakage(rows)
        name = "sources.csv" if (a.grid_root or a.crema_root) else "sources_other.csv"
        hashes[name] = S.write_manifest(rows, out / name)
        print("leakage check passed on", len(rows), "rows")
    hp = out / "hashes.json"
    old = json.loads(hp.read_text()) if hp.exists() else {}
    if old.get("seed", a.seed) != a.seed:
        sys.exit("hashes.json was made with a different seed; splits must never be regenerated")
    hp.write_text(json.dumps({**old, "seed": a.seed, **hashes}, indent=2))
    print(json.dumps(hashes, indent=2))


if __name__ == "__main__":
    main()
