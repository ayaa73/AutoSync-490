"""28 Nov: scripts/why_low_confidence.py (is the lower TikTok confidence caused by grey padding in the face crop?)."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf

from autosync.eval.confidence import calibration_pairs, fit_calibrator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import why_low_confidence as W  # noqa: E402
import test_window_threshold as TW  # noqa: E402


def test_spearman_known_values():
    assert abs(W.spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1.0) < 1e-9
    assert abs(W.spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1.0) < 1e-9
    assert np.isnan(W.spearman([1, 1, 1], [1, 2, 3]))
    assert abs(W.spearman([1, 2, 2, 3], [1, 2, 2, 3]) - 1.0) < 1e-9          # ties


def test_verdict_needs_all_three_conditions():
    rng = np.random.default_rng(0)
    pad = np.r_[np.zeros(50), rng.uniform(0.1, 0.4, 30)]
    low = np.r_[rng.uniform(0.6, 0.9, 50), rng.uniform(0.2, 0.5, 30)]
    v = W.verdict(pad, low)
    assert v["partition_step_needed"] and v["a_enough_clips"] and v["b_big_gap"] and v["c_correlated"]
    same = rng.uniform(0.3, 0.9, 80)                                    # padding has no effect on the confidence
    assert not W.verdict(pad, same)["partition_step_needed"]
    few = np.r_[np.zeros(78), [0.3, 0.3]]                               # only 2.5 % of the clips are padded
    assert not W.verdict(few, np.r_[np.full(78, 0.8), [0.1, 0.1]])["a_enough_clips"]


def _write(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def test_end_to_end_padded_clips_have_lower_confidence(tmp_path):
    rng = np.random.default_rng(5)
    n = 30
    pre, val = [], []
    for i in range(n):
        padded = i < 12
        crop, wav = tmp_path / f"c{i}.avi", tmp_path / f"c{i}.wav"
        vw = cv2.VideoWriter(str(crop), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 64))
        for _ in range(8):
            f = rng.integers(0, 255, (64, 64, 3)).astype(np.uint8)
            if padded:
                f[:20] = 110
            vw.write(f)
        vw.release()
        sf.write(str(wav), (rng.standard_normal(16000) * 0.02).astype(np.float32), 16000)
        pre.append({"source_id": f"w{i}", "speaker": f"w{i}", "group": "g", "split": "val", "crop_path": str(crop),
                    "audio_path": str(wav), "face_coverage": "1.0"})
        for level in ("C0", "C2"):
            r = TW._rows(1, "val", i, f"w{i}")[0]            # the right-file row of one clip
            r.update(clip=f"w{i}", level=level, m1_offset_p="0.15" if padded else "0.92", m1_match_p="0.8", m1_err_s="0.0")
            val.append(r)
    _write(tmp_path / "pre.csv", pre, list(pre[0]))
    _write(tmp_path / "val.csv", val, TW.FIELDS)
    cal = fit_calibrator(calibration_pairs(TW._rows(900, "calib", 0, "c")), "m1", tol_frames=2)
    (tmp_path / "conf.json").write_text(json.dumps({"m1": cal.__dict__, "offset_bias_s": 0.0}))
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "why_low_confidence.py"), "--conf", str(tmp_path / "conf.json"),
                        "--set", f"wildval={tmp_path / 'pre.csv'}={tmp_path / 'val.csv'}", "--out", str(tmp_path / "why.json")],
                       capture_output=True, text=True, cwd=ROOT)
    assert p.returncode == 0, p.stderr[-1500:]
    res = json.loads((tmp_path / "why.json").read_text())
    assert res["sets"]["wildval"]["clips"] == n
    assert res["by_padding"]["< 1 %"]["confidence"] > res["by_padding"][">= 5 %"]["confidence"] + 0.1
    assert res["spearman"]["padding"] < -0.5
    assert res["verdict"]["partition_step_needed"] is True
    assert "PARTITION STEP NEEDED: YES" in p.stdout


def test_black_bars_that_are_part_of_the_video_are_checked_too(tmp_path):
    """28 Nov, the professor's remark: black boxes on the sides of vertical videos. The first run measured only the tool's grey fill."""
    rng = np.random.default_rng(6)
    n = 30
    pre, val = [], []
    for i in range(n):
        barred = i < 12
        crop, wav = tmp_path / f"c{i}.avi", tmp_path / f"c{i}.wav"
        vw = cv2.VideoWriter(str(crop), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 64))
        for _ in range(8):
            f = rng.integers(40, 255, (64, 64, 3)).astype(np.uint8)
            if barred:
                f[:, :14] = 0
                f[:, -14:] = 0
            vw.write(f)
        vw.release()
        sf.write(str(wav), (rng.standard_normal(16000) * 0.02).astype(np.float32), 16000)
        pre.append({"source_id": f"w{i}", "speaker": f"w{i}", "group": "g", "split": "val", "crop_path": str(crop),
                    "audio_path": str(wav), "face_coverage": "1.0"})
        r = TW._rows(1, "val", i, f"w{i}")[0]
        r.update(clip=f"w{i}", level="C0", m1_offset_p="0.15" if barred else "0.92", m1_match_p="0.8", m1_err_s="0.0")
        val.append(r)
    _write(tmp_path / "pre.csv", pre, list(pre[0]))
    _write(tmp_path / "val.csv", val, TW.FIELDS)
    cal = fit_calibrator(calibration_pairs(TW._rows(900, "calib", 0, "c")), "m1", tol_frames=2)
    (tmp_path / "conf.json").write_text(json.dumps({"m1": cal.__dict__, "offset_bias_s": 0.0}))
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "why_low_confidence.py"), "--conf", str(tmp_path / "conf.json"),
                        "--set", f"wildval={tmp_path / 'pre.csv'}={tmp_path / 'val.csv'}", "--out", str(tmp_path / "why.json")],
                       capture_output=True, text=True, cwd=ROOT)
    assert p.returncode == 0, p.stderr[-1500:]
    res = json.loads((tmp_path / "why.json").read_text())
    assert res["verdict"]["partition_step_needed"] is False                  # no grey padding in these crops
    assert res["verdict_blackbars"]["partition_step_needed"] is True         # but 12 of 30 clips have black bars and a lower confidence
    assert res["partition_step_needed"] is True and "PARTITION STEP NEEDED: YES" in p.stdout
    assert res["by_blackbars"][">= 5 %"]["confidence"] < res["by_blackbars"]["< 1 %"]["confidence"] - 0.1
