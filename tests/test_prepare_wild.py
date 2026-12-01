import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("pw", Path(__file__).resolve().parents[1] / "scripts" / "prepare_wild.py")
PW = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PW)


def test_segments():
    assert PW.segments(260, 125, 75) == [(0, 125), (125, 250)]          # last 10 frames dropped
    assert PW.segments(200, 125, 75) == [(0, 125), (125, 200)]
    assert PW.segments(60, 125, 75) == []


def test_video_id_and_split_are_stable():
    a = PW.video_id("/x/WhatsApp Video 2026-11-15 at 11.39.20 AM.mp4")
    assert a == PW.video_id("/other/WhatsApp Video 2026-11-15 at 11.39.20 AM.mp4") and a.isalnum()
    assert a != PW.video_id("/x/WhatsApp Video 2026-11-15 at 11.39.21 AM.mp4")
    s = [PW.split_of(PW.video_id(f"v{i}.mp4"), 0.2) for i in range(200)]
    assert set(s) == {"train", "val"} and 20 < s.count("val") < 60
    assert PW.split_of(a, 0.2) == PW.split_of(a, 0.2)
