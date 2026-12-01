import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("wild", Path(__file__).resolve().parents[1] / "scripts" / "wild_test.py")
W = importlib.util.module_from_spec(spec)
spec.loader.exec_module(W)


def test_shift_audio_sign_convention():
    sr = 100
    x = np.arange(1, 501, dtype=np.float32)          # 5 s, sample i = original time i/sr
    pos = W.shift_audio(x, sr, 0.5)                  # tau +0.5: original t=0 sits at file time 0.5
    assert len(pos) == 550 and pos[50] == 1 and pos[:50].sum() == 0
    neg = W.shift_audio(x, sr, -0.5)                 # tau -0.5: file time 0 = original time 0.5
    assert len(neg) == 450 and neg[0] == x[50]
    assert np.array_equal(W.shift_audio(x, sr, 0.0), x)


def test_summarize():
    rows = [{"case": "shift+0.0", "found_tau": 0.01, "err": 0.25, "err_rel": 0.0, "status": "auto"},
            {"case": "shift+1.8", "found_tau": 1.9, "err": 2.5, "err_rel": 2.25, "status": "review"},
            {"case": "mismatch", "found_tau": "", "err": "", "err_rel": "", "status": "no_match"}]
    s = W.summarize(rows)
    assert s["shifted_cases"] == 2 and s["within_1f"] == 0.5 and s["within_1f_rel"] == 0.5
    assert s["mismatch_no_match"] == 1.0 and s["mismatch_not_auto"] == 1.0


def test_same_clip_uploaded_twice_has_one_key(tmp_path):
    """(21 Nov) a clip uploaded twice made the 'mismatch' case use the clip's own sound; identical files are skipped."""
    a, b, c = tmp_path / "x.mp4", tmp_path / "x (1).mp4", tmp_path / "y.mp4"
    a.write_bytes(b"abc" * 1000)
    b.write_bytes(b"abc" * 1000)
    c.write_bytes(b"abd" * 1000)
    assert W.file_key(a) == W.file_key(b) != W.file_key(c)
