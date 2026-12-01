"""Contact sheet: the middle frame of N random crops in one image, to check by eye that the
crops show a centred face (plan v6, AVA checkpoint). Works for any preprocessed.csv.

  python scripts/contact_sheet.py --pre /content/data/ava_proc/preprocessed.csv --out /content/ava_sheet.jpg
"""
import argparse
import csv
import random

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import cv2
    with open(a.pre) as f:
        rows = [r for r in csv.DictReader(f) if r.get("status") == "ok"]
    rows = random.Random(a.seed).sample(rows, min(a.n, len(rows)))
    tiles = []
    for r in rows:
        cap = cv2.VideoCapture(r["crop_path"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(r.get("n_frames") or 0) // 2)
        ok, fr = cap.read()
        cap.release()
        tile = cv2.resize(fr, (112, 112)) if ok else np.zeros((112, 112, 3), np.uint8)
        cv2.putText(tile, r["source_id"][-12:], (2, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        tiles.append(tile)
    if not tiles:
        raise SystemExit("no ok rows in " + a.pre)
    while len(tiles) % a.cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + a.cols]) for i in range(0, len(tiles), a.cols)])
    cv2.imwrite(a.out, grid)
    print(f"wrote {a.out} ({len(rows)} clips)")


if __name__ == "__main__":
    main()
