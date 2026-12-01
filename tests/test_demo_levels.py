"""(28 Nov) scripts/demo_levels.py: the 2 clean / 2 medium / 2 hard demo table, with a fake tool."""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

# The fake reads the known shift from the audio file name (..._shift+0.6s.wav) and answers like a tool would.
FAKE = r'''
import argparse, json, re
from pathlib import Path
ap = argparse.ArgumentParser()
for k in ("--video", "--audio", "--syncnet", "--ckpt", "--conf", "--out"):
    ap.add_argument(k)
ap.add_argument("--no-gcc", action="store_true")
a = ap.parse_args()
v, au = Path(a.video).name, Path(a.audio).name
FACE, SOUND = "face model (track 0)", "audio-to-audio (GCC-PHAT)"
def rep(status, off, method=FACE):
    return {"status": status, "offset_s": off, "confidence": 0.9, "method": method, "reason": "fake", "tracks": [{"track": 0}]}
m = re.search(r"shift([+-][0-9.]+)s", au)
tau = float(m.group(1)) if m else 0.0
SKEW = 0.04                                   # the clips' own lip-sync skew
k = re.match(r"clip_([AB])_(CAM|VID)_(C[012])\.mp4", v)
if v.endswith("_silent.mp4"): r = rep("auto", SKEW)                  # the reference run (clean picture, clean own sound)
elif k.groups() == ("A", "CAM", "C0"): r = rep("auto", tau, SOUND)                # sound-to-sound, exact
elif k.groups() == ("A", "CAM", "C1"): r = rep("auto", tau + 0.04, SOUND)         # 1 frame off, inside the window
elif k.groups() == ("A", "CAM", "C2"): r = rep("review", tau + SKEW + 0.40)       # a person is asked, guess off
elif k.groups() == ("B", "CAM", "C0"): r = rep("auto", tau + 0.20, SOUND)         # synced by itself, 5 frames off: FAIL
elif k.groups() == ("B", "CAM", "C1"): r = rep("no_match", None)                  # MISSED
elif k.groups() == ("B", "CAM", "C2"): r = rep("review", tau + SKEW)              # a person is asked, guess right
elif k.groups() == ("A", "VID", "C0"): r = rep("auto", tau + SKEW)                # face model, right (relative)
elif k.groups() == ("A", "VID", "C1"): r = rep("review", None)                    # no usable guess
else: r = rep("review", tau + SKEW + 0.40)
o = Path(a.out); o.mkdir(parents=True, exist_ok=True); (o / "report.json").write_text(json.dumps(r))
'''


def _clip(tmp, name, src):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"{src}=size=128x96:rate=25:duration=3",
                    "-f", "lavfi", "-i", "sine=frequency=300:duration=3", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-shortest", str(tmp / f"{name}.mp4")], check=True)


def test_judge_verdicts():
    import demo_levels as L
    assert L.judge(0.04, "auto", 0.5, 2)[0] == "PASS"
    assert L.judge(0.04, "auto", -2.0, 2)[0] == "PASS"            # exactly 80 ms is inside the window
    assert L.judge(0.04, "auto", 5.0, 2)[0] == "FAIL"             # synced by itself, wrong
    assert L.judge(0.5, "review", 0.5, 2) == ("SAFE", "a person is asked; the best guess was right")
    assert L.judge(0.5, "review", 9.0, 2)[1].endswith("off")
    assert L.judge(None, "review", None, 2)[0] == "SAFE"
    assert L.judge(None, "no_match", None, 2)[0] == "MISSED"
    assert L.judge(None, "error", None, 2)[0] == "FAIL"           # a crashed tool is never shown as a success


def test_video_damage_keeps_the_frame_size_and_the_sound_choice(tmp_path):
    import demo_levels as L
    import numpy as np
    import soundfile as sf
    _clip(tmp_path, "c", "testsrc")
    sf.write(str(tmp_path / "cam.wav"), (np.random.default_rng(0).standard_normal(3 * 16000) * 0.1).astype("float32"), 16000)
    sizes, soft = {}, {}
    for lv in L.LEVELS:
        dst = L.damaged_video(tmp_path / "c.mp4", tmp_path / f"c_{lv}.mp4", lv)
        p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                            "-of", "csv=p=0", str(dst)], capture_output=True, text=True, check=True)
        sizes[lv] = tuple(int(x) for x in p.stdout.strip().split(","))
        a = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
                            "-of", "csv=p=0", str(dst)], capture_output=True, text=True, check=True)
        assert a.stdout.strip() == ""                                   # no camera_wav given: no sound in the video
        soft[lv] = dst.stat().st_size
    assert sizes["C0"] == sizes["C1"] == sizes["C2"] == (128, 96)       # the picture is shrunk and enlarged back: the tracker still sees a big face
    assert soft["C2"] < soft["C0"]                                      # less detail, smaller file
    with_sound = L.damaged_video(tmp_path / "c.mp4", tmp_path / "c_cam.mp4", "C1", camera_wav=tmp_path / "cam.wav")
    a = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_name", "-of", "csv=p=0",
                        str(with_sound)], capture_output=True, text=True, check=True)
    assert a.stdout.strip() == "aac"                                    # CAM mode: the camera sound is the video's own sound


def test_audio_files_follow_the_mode(tmp_path):
    import numpy as np
    import soundfile as sf
    import demo_levels as L
    from autosync import constants as C
    from autosync.augment import audio as A
    x = np.random.default_rng(0).standard_normal(C.SR * 3).astype("float32") * 0.1
    sf.write(str(tmp_path / "own.wav"), x, C.SR)
    n0 = len(x)
    d_vid = L.make_audio(tmp_path / "own.wav", "C1", "VID", 0.5, 1, A.NoiseBank(), tmp_path / "late.wav", tmp_path / "cam_unused.wav")
    assert abs(len(sf.read(str(tmp_path / "late.wav"))[0]) - (n0 + C.SR // 2)) < C.SR // 10    # 0.5 s of silence added
    assert not (tmp_path / "cam_unused.wav").exists()                                      # VID: there is no camera sound
    assert "echo" in d_vid and "MP3" not in d_vid
    d_cam = L.make_audio(tmp_path / "own.wav", "C2", "CAM", -0.5, 2, A.NoiseBank(), tmp_path / "early.wav", tmp_path / "cam.wav")
    assert abs(len(sf.read(str(tmp_path / "early.wav"))[0]) - (n0 - C.SR // 2)) < C.SR // 10  # first 0.5 s cut
    assert abs(len(sf.read(str(tmp_path / "cam.wav"))[0]) - n0) < C.SR // 10                # the camera sound stays with the picture
    assert "MP3 32 kbps" in d_cam                                                           # CAM: the level's damage is on the camera sound


def _run_demo(tmp_path, fake_text):
    _clip(tmp_path, "talk", "testsrc")
    _clip(tmp_path, "group", "testsrc2")
    (tmp_path / "fake.py").write_text(fake_text)
    out = tmp_path / "out"
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "demo_levels.py"),
                        "--clip-a", str(tmp_path / "talk.mp4"), "--clip-b", str(tmp_path / "group.mp4"),
                        "--syncnet", "x", "--ckpt", "x", "--conf", "x", "--out", str(out),
                        "--tool", str(tmp_path / "fake.py")], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    return out, json.loads((out / "demo_levels.json").read_text())


def test_demo_levels_tables_for_both_modes(tmp_path):
    out, d = _run_demo(tmp_path, FAKE)
    rows = {(r["mode"], r["clip"], r["level"]): r for r in d["rows"]}
    assert len(rows) == 12
    assert rows[("CAM", "A", "C0")]["true_shift_s"] == 0.6 and rows[("VID", "B", "C0")]["true_shift_s"] == -0.6   # B has the opposite signs
    assert rows[("CAM", "A", "C2")]["true_shift_s"] == 1.0 and rows[("VID", "B", "C1")]["true_shift_s"] == 0.8
    assert {k: r["verdict"] for k, r in rows.items()} == {
        ("CAM", "A", "C0"): "PASS", ("CAM", "A", "C1"): "PASS", ("CAM", "A", "C2"): "SAFE",
        ("CAM", "B", "C0"): "FAIL", ("CAM", "B", "C1"): "MISSED", ("CAM", "B", "C2"): "SAFE",
        ("VID", "A", "C0"): "PASS", ("VID", "A", "C1"): "SAFE", ("VID", "A", "C2"): "SAFE",
        ("VID", "B", "C0"): "SAFE", ("VID", "B", "C1"): "SAFE", ("VID", "B", "C2"): "SAFE"}
    # sound-to-sound answers are judged against the known shift (raw), face answers with the clip's own skew removed
    assert rows[("CAM", "A", "C0")]["error_basis"] == "raw" and abs(rows[("CAM", "A", "C0")]["error_frames_raw"]) < 0.01
    assert abs(rows[("CAM", "A", "C1")]["error_frames_raw"] - 1.0) < 0.01
    assert rows[("CAM", "B", "C0")]["verdict"] == "FAIL" and abs(rows[("CAM", "B", "C0")]["error_frames_raw"] - 5.0) < 0.01
    assert rows[("CAM", "B", "C2")]["error_basis"] == "relative" and abs(rows[("CAM", "B", "C2")]["error_frames_relative"]) < 0.01
    assert rows[("VID", "A", "C0")]["error_basis"] == "relative" and abs(rows[("VID", "A", "C0")]["clip_own_skew_s"] - 0.04) < 1e-9
    assert d["counts"] == {"PASS": 3, "SAFE": 7, "MISSED": 1, "FAIL": 1}
    md = (out / "demo_levels.md").read_text()
    assert "### CAM: video with its own sound" in md and "### VID: silent video" in md
    assert "| clean (C0) | A |" in md and "PASS 3, SAFE 7, MISSED 1, FAIL 1 (of 12)" in md
    assert "audio-to-audio (GCC-PHAT)" in md
    assert "CAM_clean_C0_clip_A" in d["reports"] and "VID_hard_C2_clip_B" in d["reports"]
    assert (out / "inputs" / "clip_A_VID_C2_audio_shift+1.0s.wav").is_file()
    assert (out / "inputs" / "clip_A_CAM_C2_camera_sound.wav").is_file()
    assert (out / "inputs" / "clip_A_CAM_C2.mp4").is_file()


def test_unsure_reference_falls_back_to_raw_error(tmp_path):
    """When the clean reference is not 'auto', the skew is not trusted and the table says 'raw'."""
    out, d = _run_demo(tmp_path, FAKE.replace('r = rep("auto", SKEW)', 'r = rep("review", SKEW)'))
    assert all(r["error_basis"] == "raw" and r["clip_own_skew_s"] is None for r in d["rows"])
    vc0 = next(r for r in d["rows"] if (r["mode"], r["clip"], r["level"]) == ("VID", "A", "C0"))
    assert abs(vc0["error_frames_raw"] - 1.0) < 0.01 and vc0["verdict"] == "PASS"     # the 0.04 s skew now counts as 1 frame of error
