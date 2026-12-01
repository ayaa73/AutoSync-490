import csv
import importlib.util
from pathlib import Path

from autosync.data.rows import read_pre

spec = importlib.util.spec_from_file_location("clip_sync", Path(__file__).resolve().parents[1] / "scripts" / "clip_sync.py")
CS = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CS)


def test_is_clean():
    assert CS.is_clean("0", "5.1", 3.0) and CS.is_clean("-1", "3.0", 3.0)
    assert not CS.is_clean("2", "8.0", 3.0)        # clear but off-sync: wrong face or local delay
    assert not CS.is_clean("0", "1.2", 3.0)        # no clear answer
    assert not CS.is_clean("", "", 3.0)            # unreadable


def test_exclude_file_drops_films_and_clips(tmp_path):
    base = tmp_path / "films.txt"
    base.write_text("filmA  # delayed\n")
    checked = [{"source_id": "ava_b1", "delta": "0", "conf": "6"}, {"source_id": "ava_b2", "delta": "4", "conf": "6"},
               {"source_id": "ava_b3", "delta": "0", "conf": "1"}]
    out = tmp_path / "clean.txt"
    assert CS.write_exclude(out, base, checked, 3.0) == (1, 2)
    pre = tmp_path / "pre.csv"
    with open(pre, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["source_id", "group", "status"])
        w.writeheader()
        for sid, g in [("ava_a1", "filmA"), ("ava_b1", "filmB"), ("ava_b2", "filmB"), ("ava_b3", "filmB")]:
            w.writerow({"source_id": sid, "group": g, "status": "ok"})
    assert [r["source_id"] for r in read_pre([pre], str(out))] == ["ava_b1"]
    assert CS.summary([{**c, "split": "val"} for c in checked], 3.0) == {"val": {"clips": 3, "clear": 2, "clean": 1}}
