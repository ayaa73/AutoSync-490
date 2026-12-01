"""(19 Nov) 19y same-face check: flags non-train videos whose face matches a train face; writes the test exclude list."""
import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np


def load():
    p = Path(__file__).resolve().parents[1] / "scripts" / "same_face_check.py"
    spec = importlib.util.spec_from_file_location("same_face_check", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_flags_same_person_and_writes_exclude(tmp_path, monkeypatch):
    m = load()
    pre = tmp_path / "pre.csv"
    with open(pre, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source_id", "group", "split", "status", "crop_path"])
        for vid, split in [("A", "train"), ("B", "train"), ("A2", "test"), ("C", "test"), ("D", "calib")]:
            w.writerow([f"wild_{vid}_t0_0", vid, split, "ok", f"{vid}.avi"])
    person = {"A": 0, "A2": 0, "B": 1, "C": 2, "D": 1}                    # A2 is A's person again, D is B's
    basis = np.eye(8, dtype=np.float32)
    monkeypatch.setattr(m, "get_models", lambda d: (None, None))
    monkeypatch.setattr(m, "video_feature", lambda paths, det, rec: basis[person[Path(paths[0]).stem]])
    ex = tmp_path / "ex.txt"
    monkeypatch.setattr(sys, "argv", ["x", "--pre", str(pre), "--models", str(tmp_path), "--out", str(tmp_path / "sf"),
                                      "--exclude-out", str(ex)])
    m.main()
    rows = {r["video"]: r for r in csv.DictReader(open(tmp_path / "sf.csv"))}
    assert rows["A2"]["same_person"] == "1" and rows["A2"]["best_train_video"] == "A"
    assert rows["C"]["same_person"] == "0"
    assert rows["D"]["same_person"] == "1" and rows["D"]["split"] == "calib"
    assert [ln for ln in ex.read_text().splitlines() if not ln.startswith("#")] == ["A2"]    # only TEST ids
