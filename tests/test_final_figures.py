"""24 Nov: final_figures.py (bootstrap CI, McNemar, confusion, ROC, reliability)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from test_confidence_agree import _rows, _write

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from final_figures import bootstrap_ci, mcnemar, roc  # noqa: E402


def test_stats_helpers():
    lo, hi = bootstrap_ci([f"c{i}" for i in range(200)], np.r_[np.ones(150), np.zeros(50)])
    assert lo < 0.75 < hi and hi - lo < 0.15
    assert mcnemar([1, 1, 1, 0], [1, 1, 1, 0])[2] == 1.0
    assert mcnemar([1] * 20, [0] * 20)[2] < 1e-4
    assert abs(roc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0])[2] - 1.0) < 1e-9


def test_script_runs(tmp_path):
    pytest.importorskip("matplotlib")                 # the figures need it; CI installs it, a bare environment skips
    _write(tmp_path / "calib.csv", _rows(1200, "calib", 1))
    _write(tmp_path / "val.csv", _rows(600, "val", 2))
    py = sys.executable
    subprocess.run([py, str(ROOT / "scripts/fit_confidence.py"), "--calib", str(tmp_path / "calib.csv"),
                    "--out", str(tmp_path / "c.json"), "--per-mode"], check=True, capture_output=True)
    subprocess.run([py, str(ROOT / "scripts/final_figures.py"), "--pred", f"val={tmp_path / 'val.csv'}",
                    "--conf", str(tmp_path / "c.json"), "--out", str(tmp_path / "fig")], check=True, capture_output=True)
    s = json.loads((tmp_path / "fig/summary.json").read_text())["val"]
    assert "VID_C0" in s["cells"] and 0 <= s["match_auc"] <= 1
    assert (tmp_path / "fig/roc.png").exists() and (tmp_path / "fig/confusion_val.png").exists()
