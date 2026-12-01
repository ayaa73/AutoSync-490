"""25 Nov: automatic factors for the fairness audit."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
sf = pytest.importorskip("soundfile")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import clip_factors as CF  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_audio_factors_loud_vs_quiet_and_noisy_pauses():
    t = np.arange(16000) / 16000
    speech = 0.3 * np.sin(2 * np.pi * 200 * t)
    speech[8000:] = 0.0                                          # a pause in the second half
    clean = CF.audio_factors(speech.astype(np.float32))
    noisy = CF.audio_factors((speech + 0.05 * np.random.default_rng(0).standard_normal(16000)).astype(np.float32))
    assert noisy["noise_floor"] > clean["noise_floor"] + 20      # noise lifts the quietest frames
    assert CF.audio_factors((speech * 0.1).astype(np.float32))["loudness"] < clean["loudness"] - 15
    assert np.isnan(CF.audio_factors(np.zeros(5, np.float32))["loudness"])


def test_frame_factors_dark_vs_bright_and_blurry_vs_sharp():
    rng = np.random.default_rng(0)
    sharp = rng.integers(0, 255, (3, 64, 64, 3), dtype=np.uint8)
    blurry = np.stack([cv2.GaussianBlur(f, (15, 15), 5) for f in sharp])
    assert CF.frame_factors(blurry)["sharpness"] < CF.frame_factors(sharp)["sharpness"] / 10
    assert CF.frame_factors((sharp // 4).astype(np.uint8))["brightness"] < CF.frame_factors(sharp)["brightness"]


def test_terciles_and_constant_factor():
    b = CF.terciles({f"c{i}": float(i) for i in range(9)})
    assert [b[f"c{i}"] for i in (0, 4, 8)] == ["low", "mid", "high"]
    assert CF.terciles({f"c{i}": 1.0 for i in range(9)}) == {}   # no spread -> no groups
    assert CF.terciles({"a": 1.0, "b": 2.0}) == {}


def test_aggregate_means_per_key_and_ignores_nan():
    per = {"c1": {"brightness": 10.0}, "c2": {"brightness": 30.0}, "c3": {"brightness": float("nan")}}
    agg = CF.aggregate(per, {"c1": "v:t0", "c2": "v:t0", "c3": "w:t0"})
    assert agg["v:t0"]["brightness"] == 20.0 and "w:t0" not in agg


def _make_set(tmp, n=9):
    rows = []
    rng = np.random.default_rng(1)
    for i in range(n):
        crop, wav = tmp / f"c{i}.avi", tmp / f"c{i}.wav"
        vw = cv2.VideoWriter(str(crop), cv2.VideoWriter_fourcc(*"MJPG"), 25, (48, 48))
        for _ in range(10):
            vw.write((rng.integers(0, 255, (48, 48, 3)) * (i + 1) / n).astype(np.uint8))
        vw.release()
        sf.write(str(wav), (rng.standard_normal(16000 * 2) * 0.02 * (i + 1)).astype(np.float32), 16000)
        rows.append({"source_id": f"c{i}", "speaker": f"v{i // 3}:t0", "group": f"v{i // 3}", "split": "test",
                     "crop_path": str(crop), "audio_path": str(wav), "face_coverage": "1.0"})
    with open(tmp / "pre.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return tmp / "pre.csv"


def test_script_end_to_end_into_subgroup_report(tmp_path):
    pre = _make_set(tmp_path)
    r = subprocess.run([sys.executable, str(ROOT / "scripts/clip_factors.py"), "--pre", str(pre), "--split", "test",
                        "--out", str(tmp_path / "f.csv")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    rows = list(csv.DictReader(open(tmp_path / "f.csv")))
    assert len(rows) == 9 and {"brightness", "brightness_value", "loudness", "noise_floor"} <= set(rows[0])
    assert "coverage" not in rows[0]                             # constant 1.0: no groups
    assert [x["brightness"] for x in rows].count("low") == 3 and rows[0]["brightness"] == "low"
    # predictions: the 3 darkest clips are always wrong, the rest always right
    pred = [{"clip": f"c{i}", "is_match": 1, "control": "", "m1_err_s": 0.2 if i < 3 else 0.0} for i in range(9)]
    with open(tmp_path / "p.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pred[0]))
        w.writeheader()
        w.writerows(pred)
    r = subprocess.run([sys.executable, str(ROOT / "scripts/subgroup_report.py"), "--pred", str(tmp_path / "p.csv"),
                        "--key", "clip", "--factors", str(tmp_path / "f.csv"), "--min-n", "3", "--out", str(tmp_path / "sg")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    res = json.loads((tmp_path / "sg/subgroups.json").read_text())
    g = res["brightness"]["acc1f"]
    assert g["groups"]["low"]["value"] == 0.0 and g["groups"]["high"]["value"] == 1.0 and g["gap"]["best"] != "low"
    assert not any(k.endswith("_value") or k == "clip" for k in res)   # numbers and the key are not labels


def test_by_speaker_gives_one_row_per_video(tmp_path):
    pre = _make_set(tmp_path)
    r = subprocess.run([sys.executable, str(ROOT / "scripts/clip_factors.py"), "--pre", str(pre), "--by", "speaker",
                        "--out", str(tmp_path / "f.csv")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    rows = list(csv.DictReader(open(tmp_path / "f.csv")))
    assert [x["speaker"] for x in rows] == ["v0:t0", "v1:t0", "v2:t0"]


def test_padding_share_finds_grey_bands_and_ignores_a_textured_crop():
    rng = np.random.default_rng(3)
    img = rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)
    assert CF.padding_share(img) == 0.0
    padded = img.copy()
    padded[:40] = 110                      # 40 rows of fill above the face ...
    padded[:, :30] = 110                   # ... and 30 columns on the left
    padded[:, -5:] = (padded[:, -5:] * 0 + 112).astype(np.uint8)     # slightly off 110 (video compression), a thin band right
    want = 1 - (184 / 224) * ((224 - 30 - 5) / 224)
    assert abs(CF.padding_share(padded) - want) < 0.01
    flat = np.full((224, 224, 3), 110, np.uint8)
    assert CF.padding_share(flat) == 1.0
    # a normal photo with a mid-grey wall that has camera noise is not fill: it is not flat enough
    wall = (110 + rng.normal(0, 6, (224, 224, 3))).clip(0, 255).astype(np.uint8)
    assert CF.padding_share(wall) < 0.05


def test_frame_factors_include_padding():
    img = np.random.default_rng(4).integers(0, 255, (3, 64, 64, 3), dtype=np.uint8)
    img[:, :16] = 110
    assert 0.2 < CF.frame_factors(img)["padding"] < 0.3


def test_blackbar_share_finds_black_bands_and_ignores_a_textured_or_grey_crop():
    rng = np.random.default_rng(3)
    img = rng.integers(40, 255, (224, 224, 3)).astype(np.uint8)
    assert CF.blackbar_share(img) == 0.0
    barred = img.copy()
    barred[:, :50] = 0                                   # black boxes on the left and right, as on a vertical video in a wide frame
    barred[:, -50:] = 16
    want = 1.0 - (224 - 100) / 224
    assert abs(CF.blackbar_share(barred) - want) < 0.01
    grey = img.copy()
    grey[:60] = 110                                      # the tool's own grey fill is not a black bar (and the reverse)
    assert CF.blackbar_share(grey) == 0.0 and CF.padding_share(barred) == 0.0
    assert "blackbars" in CF.frame_factors(np.stack([barred] * 3))
