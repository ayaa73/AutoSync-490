"""25 Nov: paired comparison of two heads."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import compare_models as CM  # noqa: E402


def _csv(path, right, n_clips=40, cells=(("CAM", "C0"), ("VID", "C2"))):
    rows = []
    for mode, lvl in cells:
        for i in range(n_clips):
            rows.append({"mode": mode, "level": lvl, "clip": f"c{i}", "is_match": 1, "control": "",
                         "m1_err_s": 0.0 if right(mode, lvl, i) else 0.4})
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_identical_models_have_zero_difference_and_are_not_worse(tmp_path):
    _csv(tmp_path / "a.csv", lambda m, l, i: i % 2 == 0)
    _csv(tmp_path / "b.csv", lambda m, l, i: i % 2 == 0)
    r = CM.paired(CM.load(tmp_path / "a.csv"), CM.load(tmp_path / "b.csv"))
    assert r["overall"]["diff"] == 0 and r["overall"]["ci95"] == [0.0, 0.0]
    assert r["mcnemar"]["p_exact"] == 1.0 and r["n_clips"] == 40


def test_a_clearly_worse_model_is_found_and_gets_a_small_p(tmp_path):
    _csv(tmp_path / "a.csv", lambda m, l, i: True)
    _csv(tmp_path / "b.csv", lambda m, l, i: i >= 10)          # B misses clips 0-9 in both cells
    r = CM.paired(CM.load(tmp_path / "a.csv"), CM.load(tmp_path / "b.csv"))
    assert abs(r["overall"]["diff"] + 0.25) < 1e-9 and r["overall"]["ci95"][1] < 0
    assert r["mcnemar"]["a_right_b_wrong"] == 20 and r["mcnemar"]["p_exact"] < 1e-4


def test_mcnemar_exact_values():
    assert CM.mcnemar_exact(0, 0) == 1.0 and CM.mcnemar_exact(5, 5) == 1.0
    assert abs(CM.mcnemar_exact(0, 8) - 2 / 256) < 1e-12


def test_script_prints_the_non_inferiority_verdict(tmp_path):
    _csv(tmp_path / "a.csv", lambda m, l, i: i % 2 == 0)
    _csv(tmp_path / "b.csv", lambda m, l, i: i % 2 == 0 or i == 1)         # B is better on one clip
    _csv(tmp_path / "c.csv", lambda m, l, i: i % 4 == 0)                   # C is much worse
    base = [sys.executable, str(ROOT / "scripts/compare_models.py"), "--names", "A", "B", "--out", str(tmp_path / "o")]
    r = subprocess.run(base + ["--pair", f"s1={tmp_path / 'a.csv'},{tmp_path / 'b.csv'}"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "| YES |" in r.stdout
    r = subprocess.run(base + ["--pair", f"s2={tmp_path / 'a.csv'},{tmp_path / 'c.csv'}"], capture_output=True, text=True)
    assert "| NO |" in r.stdout
    assert json.loads((tmp_path / "o.json").read_text())["s2"]["non_inferior"] is False


def test_val_coverage_reports_different_clip_sets(tmp_path):
    _csv(tmp_path / "val_grid_A.csv", lambda m, l, i: i % 2 == 0, n_clips=40)
    _csv(tmp_path / "val_grid_B.csv", lambda m, l, i: True, n_clips=30)
    r = subprocess.run([sys.executable, str(ROOT / "scripts/val_coverage.py"), "--eval-dir", str(tmp_path),
                        "--tags", "A", "B", "--sets", "grid"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "30 clips are in every file" in r.stdout and "NOT THE SAME CLIPS" in r.stdout
    assert "0.500" in r.stdout and "1.000" in r.stdout


def test_compare_models_warns_when_clip_sets_differ(tmp_path):
    _csv(tmp_path / "a.csv", lambda m, l, i: True, n_clips=40)
    _csv(tmp_path / "b.csv", lambda m, l, i: True, n_clips=30)
    r = subprocess.run([sys.executable, str(ROOT / "scripts/compare_models.py"), "--names", "A", "B", "--pair",
                        f"s={tmp_path / 'a.csv'},{tmp_path / 'b.csv'}"], capture_output=True, text=True)
    assert r.returncode == 0 and "WARNING s: A has 40 clips, B has 30, only 30 are in both" in r.stdout


def test_per_speaker_view_for_grid_clips(tmp_path):
    def mk(path, right):
        rows = []
        for sp, n in (("s1", 30), ("s2", 30)):
            for mode, lvl in (("CAM", "C0"), ("VID", "C2")):
                for i in range(n):
                    rows.append({"mode": mode, "level": lvl, "clip": f"grid_{sp}_c{i}", "is_match": 1, "control": "",
                                 "m1_err_s": 0.0 if right(sp, i) else 0.4})
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    mk(tmp_path / "a.csv", lambda sp, i: i % 2 == 0)
    mk(tmp_path / "b.csv", lambda sp, i: (i % 2 == 0) or (sp == "s2" and i % 4 == 1))      # B gains only on s2
    r = subprocess.run([sys.executable, str(ROOT / "scripts/compare_models.py"), "--names", "A", "B", "--pair",
                        f"grid={tmp_path / 'a.csv'},{tmp_path / 'b.csv'}", "--out", str(tmp_path / "o")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "Per speaker in grid" in r.stdout and "| s1 | 30 |" in r.stdout and "| s2 | 30 |" in r.stdout
    res = json.loads((tmp_path / "o.json").read_text())["grid"]["by_speaker"]
    assert abs(res["s1"]["overall"]["diff"]) < 1e-9 and res["s2"]["overall"]["diff"] > 0.2
