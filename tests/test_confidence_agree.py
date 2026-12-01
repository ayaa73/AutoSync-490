"""Step 20h (23 Nov): confidence with the agreement features (face model vs SyncNet alone)."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from autosync.eval.confidence import Calibrator, feature_matrix, fit_calibrator

ROOT = Path(__file__).resolve().parents[1]


def _rows(n=1200, split="calib", seed=0):
    """Synthetic predictions: the head's outputs say little, but when the face model and SyncNet alone
    agree on the offset the answer is right 98 % of the time (and 30 % when they disagree)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        clip = f"c{i // 2}"
        is_match = i % 2 == 0
        agree = rng.random() < (0.7 if is_match else 0.1)
        if is_match:
            right = rng.random() < (0.98 if agree else 0.3)
        else:
            right = False
        err = 0.0 if right else float(rng.choice([-1, 1]) * rng.uniform(0.1, 1.0))
        m1_tau = 1.0 + err
        b_tau = m1_tau + (0.0 if agree else float(rng.choice([-1, 1]) * rng.uniform(0.2, 2.0)))
        rows.append({"split": split, "group": "g", "level": "C0", "mode": "VID", "clip": clip, "audio_clip": clip,
                     "speaker": f"s{i % 7}", "same_speaker": "0", "is_match": str(int(is_match)), "video_s": "4",
                     "face_cov": "1", "m1_match_p": f"{rng.uniform(0.4, 0.9) if is_match else rng.uniform(0.1, 0.7):.4f}",
                     "m1_offset_p": f"{rng.uniform(0.2, 0.8):.4f}", "m1_margin": f"{rng.uniform(0, 0.5):.4f}",
                     "b_conf": f"{rng.uniform(0, 3):.4f}", "m1_tau_s": f"{m1_tau:.4f}", "m1_err_s": f"{err:.4f}",
                     "b_tau_s": f"{b_tau:.4f}", "b_err_s": f"{b_tau - 1.0:.4f}", "g_psr": "", "control": ""})
    return rows


def test_agree_features_shape_and_values():
    r = _rows(4)
    X = feature_matrix(r, "m1", "m1_agree")
    assert X.shape == (4, 8)
    assert set(np.unique(X[:, 6])) <= {0.0, 1.0}
    assert feature_matrix(r, "m1").shape == (4, 6)          # the original set is unchanged


def test_agree_features_need_both_offsets():
    r = _rows(2)
    del r[0]["b_tau_s"]
    with pytest.raises(KeyError):
        feature_matrix(r, "m1", "m1_agree")


def test_old_calibrator_files_still_load():
    cal = fit_calibrator(_rows(400), "m1")
    d = json.loads(json.dumps(cal.__dict__))
    d.pop("features")                                      # a file written before 23 Nov
    old = Calibrator(**d)
    assert old.features == "" and not old.needs_offsets
    assert np.allclose(old.confidence(_rows(10, seed=3)), cal.confidence(_rows(10, seed=3)))


def test_agreement_lets_more_pairs_through_at_the_same_precision():
    calib, val = _rows(1500, "calib", 1), _rows(1500, "val", 2)
    base = fit_calibrator(calib, "m1")
    new = fit_calibrator(calib, "m1", features="m1_agree")
    assert new.needs_offsets and new.features == "m1_agree"
    is_match = np.array([r["is_match"] == "1" for r in val])
    right = np.array([r["is_match"] == "1" and abs(float(r["m1_err_s"])) <= 0.0401 for r in val])
    a_new, a_base = new.status(val) == "auto", base.status(val) == "auto"
    assert a_new[is_match].mean() > a_base[is_match].mean()
    assert right[a_new].mean() >= 0.9


def _write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_fit_and_compare_scripts(tmp_path):
    _write(tmp_path / "calib.csv", _rows(1500, "calib", 1))
    _write(tmp_path / "grid.csv", _rows(800, "val", 2))
    _write(tmp_path / "wild.csv", _rows(800, "val", 3))
    py = sys.executable
    for feats, name in (("", "now"), ("m1_agree", "agree")):
        cmd = [py, str(ROOT / "scripts/fit_confidence.py"), "--calib", str(tmp_path / "calib.csv"),
               "--out", str(tmp_path / f"{name}.json")]
        subprocess.run(cmd + (["--features", feats] if feats else []), check=True, capture_output=True)
    assert json.loads((tmp_path / "agree.json").read_text())["m1"]["features"] == "m1_agree"
    out = subprocess.run([py, str(ROOT / "scripts/compare_confidence.py"),
                          "--conf", f"now={tmp_path / 'now.json'}", f"agree={tmp_path / 'agree.json'}",
                          "--val", f"grid={tmp_path / 'grid.csv'}", f"wildval={tmp_path / 'wild.csv'}",
                          "--verdict", "now,agree", "--out", str(tmp_path / "cmp.json")],
                         check=True, capture_output=True, text=True).stdout
    assert "VERDICT" in out
    v = json.loads((tmp_path / "cmp.json").read_text())["verdict"]
    assert v["more_auto_on_real"]


def test_compare_refuses_calib_rows(tmp_path):
    _write(tmp_path / "calib.csv", _rows(400, "calib", 1))
    subprocess.run([sys.executable, str(ROOT / "scripts/fit_confidence.py"), "--calib", str(tmp_path / "calib.csv"),
                    "--out", str(tmp_path / "c.json")], check=True, capture_output=True)
    p = subprocess.run([sys.executable, str(ROOT / "scripts/compare_confidence.py"), "--conf", f"c={tmp_path / 'c.json'}",
                        "--val", f"grid={tmp_path / 'calib.csv'}"], capture_output=True, text=True)
    assert p.returncode != 0 and "only Val" in (p.stderr + p.stdout)


def test_per_mode_calibrators(tmp_path):
    """(24 Nov, 20m) --per-mode writes one face-model calibrator per input mode; compare uses them."""
    from autosync.eval.confidence import ModeCalibrator, load_face_calibrator
    rows = _rows(1600, "calib", 1)
    for i, r in enumerate(rows):
        r["mode"] = "CAM" if (i // 2) % 2 else "VID"
    _write(tmp_path / "calib.csv", rows)
    val = _rows(800, "val", 2)
    for i, r in enumerate(val):
        r["mode"] = "CAM" if (i // 2) % 2 else "VID"
    _write(tmp_path / "grid.csv", val)
    _write(tmp_path / "wild.csv", val)
    py = sys.executable
    subprocess.run([py, str(ROOT / "scripts/fit_confidence.py"), "--calib", str(tmp_path / "calib.csv"),
                    "--out", str(tmp_path / "pm.json"), "--per-mode"], check=True, capture_output=True)
    d = json.loads((tmp_path / "pm.json").read_text())
    assert set(d["m1_by_mode"]) == {"CAM", "VID"} and "m1" in d
    cal = load_face_calibrator(d)
    assert isinstance(cal, ModeCalibrator) and len(cal.status(val)) == len(val)
    assert isinstance(load_face_calibrator(d, "VID"), Calibrator)
    out = subprocess.run([py, str(ROOT / "scripts/compare_confidence.py"), "--conf", f"pm={tmp_path / 'pm.json'}",
                          "--val", f"grid={tmp_path / 'grid.csv'}", f"wildval={tmp_path / 'wild.csv'}"],
                         check=True, capture_output=True, text=True).stdout
    assert "pm [CAM]" in out and "pm [VID]" in out
