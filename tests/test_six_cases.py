"""(20 Nov) scripts/demo_six_cases.py: the inputs it builds and its pass/fail table, with a fake tool."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

FAKE = r'''
import argparse, json, subprocess
from pathlib import Path
ap = argparse.ArgumentParser()
for k in ("--video", "--audio", "--syncnet", "--ckpt", "--conf", "--out"):
    ap.add_argument(k)
a = ap.parse_args()
v, au = Path(a.video).name, Path(a.audio).name
def rep(status, off, method, tracks=1):
    return {"status": status, "offset_s": off, "confidence": 0.9, "method": method, "reason": "fake",
            "tracks": [{"track": i} for i in range(tracks)]}
G, F = "audio-to-audio (GCC-PHAT)", "face model (track 0)"
if v == "talk.mp4" and au.startswith("group"): r = rep("no_match", None, "face model")
elif v == "talk.mp4": r = rep("auto", 0.5, G)
elif v == "group.mp4": r = rep("auto", 0.2, G, 2)
elif v.startswith("no_face"): r = rep("review", None, "none", 0)
elif v.startswith("group_silent"): r = rep("review", 0.21, "face model (track 1)", 2)
elif "later" in au: r = rep("auto", 1.52, F)
elif "earlier" in au: r = rep("review", -0.1, F)
else: r = rep("auto", 0.48, F)
o = Path(a.out); o.mkdir(parents=True, exist_ok=True); (o / "report.json").write_text(json.dumps(r))
'''


def _media(tmp):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    for name, src in (("talk", "testsrc"), ("group", "testsrc2")):
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"{src}=size=64x64:rate=25:duration=3",
                        "-f", "lavfi", "-i", "sine=duration=3", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-shortest",
                        str(tmp / f"{name}.mp4")], check=True)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=300:duration=3",
                        str(tmp / f"{name}_audio.wav")], check=True)


def test_shifted_audio_lengths(tmp_path):
    _media(tmp_path)
    import demo_six_cases as D
    src = tmp_path / "talk_audio.wav"
    assert abs(D.duration(D.shifted_audio(src, tmp_path / "l.wav", 1.0)) - 4.0) < 0.05     # 1 s silence added
    assert abs(D.duration(D.shifted_audio(src, tmp_path / "e.wav", -0.6)) - 2.4) < 0.05    # first 0.6 s cut
    nf = D.no_face_video(tmp_path / "nf.mp4", 2.0)
    assert abs(D.duration(nf) - 2.0) < 0.1


def test_six_cases_table(tmp_path):
    _media(tmp_path)
    (tmp_path / "fake.py").write_text(FAKE)
    out = tmp_path / "out"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "demo_six_cases.py"),
                    "--talk", str(tmp_path / "talk.mp4"), "--talk-audio", str(tmp_path / "talk_audio.wav"),
                    "--group", str(tmp_path / "group.mp4"), "--group-audio", str(tmp_path / "group_audio.wav"),
                    "--syncnet", "x", "--ckpt", "x", "--conf", "x", "--out", str(out),
                    "--tool", str(tmp_path / "fake.py")], check=True, capture_output=True)
    rows = {r["case"]: r for r in json.loads((out / "six_cases.json").read_text())["rows"]}
    assert set(rows) == {"1", "2", "3", "4", "5a", "5b", "6"}
    assert rows["5a"]["reference_s"] == 1.5 and rows["5b"]["reference_s"] == -0.1
    assert all(r["passed"] for r in rows.values()), rows
    assert "Passed 7 of 7" in (out / "six_cases.md").read_text()


def test_judge_fails_wrong_answers():
    import demo_six_cases as D
    assert D.judge("3", {"status": "auto", "offset_s": 0.1, "method": "face"}, None)[0] is False
    assert D.judge("5", {"status": "auto", "offset_s": 1.6, "method": "face"}, 1.5)[0] is False     # 2.5 frames off
    assert D.judge("1", {"status": "auto", "offset_s": 0.5, "method": "face model (track 0)"}, None)[0] is False


FAKE_TIKTOK = r"""
import argparse, json
from pathlib import Path
ap = argparse.ArgumentParser()
for k in ("--video", "--audio", "--syncnet", "--ckpt", "--conf", "--out"):
    ap.add_argument(k)
a = ap.parse_args()
v, au = Path(a.video).name, Path(a.audio).name
def rep(status, off, method, tracks=1):
    return {"status": status, "offset_s": off, "confidence": 0.9, "method": method, "reason": "fake",
            "tracks": [{"track": i} for i in range(tracks)]}
G, F = "audio-to-audio (GCC-PHAT)", "face model (track 0)"
if v == "talk.mp4" and au.startswith("group"): r = rep("review", 0.3, F)
elif v == "talk.mp4": r = rep("auto", 0.8, G)
elif v.startswith("no_face"): r = rep("review", None, "none", 0)
elif v.startswith("group_silent"): r = rep("auto", 0.52, "face model (track 1)", 3)
elif "later" in au: r = rep("review", 1.79, F)
elif "earlier" in au: r = rep("auto", 0.21, F)
else: r = rep("review", 0.84, F)
o = Path(a.out); o.mkdir(parents=True, exist_ok=True); (o / "report.json").write_text(json.dumps(r))
"""


def test_tiktok_mode_exact_truth(tmp_path):
    """(21 Nov) only two videos with their own sound: the audio files are made from it, so the truth is exact."""
    _media(tmp_path)
    (tmp_path / "fake.py").write_text(FAKE_TIKTOK)
    out = tmp_path / "out"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "demo_six_cases.py"), "--talk", str(tmp_path / "talk.mp4"),
                    "--group", str(tmp_path / "group.mp4"), "--syncnet", "x", "--ckpt", "x", "--conf", "x",
                    "--out", str(out), "--tool", str(tmp_path / "fake.py")], check=True, capture_output=True)
    js = json.loads((out / "six_cases.json").read_text())
    rows = {r["case"]: r for r in js["rows"]}
    assert "TikTok mode" in js["mode"] and "4ref" not in js["reports"]
    assert rows["1"]["reference_s"] == 0.8 and rows["2"]["reference_s"] == 0.8 and rows["4"]["reference_s"] == 0.5
    assert rows["5a"]["reference_s"] == 1.8 and rows["5b"]["reference_s"] == 0.2
    assert {k: r["passed"] for k, r in rows.items()} == {"1": True, "2": True, "3": False, "4": True, "5a": True,
                                                         "5b": True, "6": True}
    assert "safe" in rows["3"]["note"]                    # review for a wrong audio: not passed, but safe
    assert any(p.name.startswith("talk_audio_second_mic_offset_+0.8s") for p in (out / "inputs").iterdir())


def test_second_mic_offset_is_what_gcc_finds(tmp_path):
    """The made 'second microphone' file really sits at the known offset (GCC-PHAT, the tool's own convention)."""
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    import soundfile as sf
    import demo_six_cases as D
    from autosync.baselines.gcc_phat import gcc_phat_tau
    v = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=25:duration=6",
                    "-f", "lavfi", "-i", "anoisesrc=c=brown:r=16000:a=0.3:d=6:seed=3", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(v)], check=True)
    cam = tmp_path / "cam.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(v), "-vn", "-ac", "1", "-ar", "16000", str(cam)], check=True)
    rec = D.second_mic(v, tmp_path / "rec.wav", 0.8)
    x, _ = sf.read(cam, dtype="float32")
    y, _ = sf.read(rec, dtype="float32")
    tau, _ = gcc_phat_tau(x, y)
    assert abs(tau - 0.8) < 0.01, tau
    assert abs(len(y) / 16000 - (len(x) / 16000 + 0.8)) < 0.05
