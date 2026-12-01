"""(22 Nov) fit_offset_bias.py: median real-life Calib error -> offset_bias_s in the calibrator json."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fit_offset_bias.py"


def _csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["clip", "is_match", "level", "m1_err_s"])
        w.writeheader()
        w.writerows(rows)


def test_bias_fitted_on_real_life_calib_only(tmp_path):
    rng = np.random.default_rng(0)
    pre = tmp_path / "pre.csv"
    with open(pre, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["source_id"]); [w.writerow([f"w{i}"]) for i in range(80)]
    rows = [{"clip": f"w{i}", "is_match": 1, "level": "C0", "m1_err_s": -0.017 + 0.005 * rng.standard_normal()} for i in range(80)]
    rows += [{"clip": f"g{i}", "is_match": 1, "level": "C0", "m1_err_s": 0.5} for i in range(80)]       # GRID: ignored
    rows += [{"clip": f"w{i}", "is_match": 1, "level": "C2", "m1_err_s": 3.0} for i in range(80)]      # C2: ignored
    rows += [{"clip": f"w{i}", "is_match": 0, "level": "C0", "m1_err_s": ""} for i in range(10)]       # no-match rows
    _csv(tmp_path / "calib.csv", rows)
    _csv(tmp_path / "val.csv", [{"clip": f"w{i}", "is_match": 1, "level": "C0", "m1_err_s": -0.03} for i in range(20)])
    conf = tmp_path / "conf.json"
    conf.write_text(json.dumps({"m1": {"theta": 0.8}}))
    p = subprocess.run([sys.executable, str(SCRIPT), "--calib", str(tmp_path / "calib.csv"), "--pre-real", str(pre),
                        "--conf", str(conf), "--val", str(tmp_path / "val.csv")], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    c = json.loads(conf.read_text())
    assert c["m1"] == {"theta": 0.8}                              # the calibrator itself is untouched
    assert abs(c["offset_bias_s"] - 0.017) < 0.003                # the tool ADDS this to face-model offsets
    assert c["offset_bias_fit"]["rows"] == 80
    assert "CHECK on val.csv" in p.stdout


def test_too_few_rows_refused(tmp_path):
    pre = tmp_path / "pre.csv"
    pre.write_text("source_id\nw0\n")
    _csv(tmp_path / "calib.csv", [{"clip": "w0", "is_match": 1, "level": "C0", "m1_err_s": -0.01}])
    conf = tmp_path / "conf.json"
    conf.write_text("{}")
    p = subprocess.run([sys.executable, str(SCRIPT), "--calib", str(tmp_path / "calib.csv"), "--pre-real", str(pre),
                        "--conf", str(conf)], capture_output=True, text=True)
    assert p.returncode != 0 and json.loads(conf.read_text()) == {}
