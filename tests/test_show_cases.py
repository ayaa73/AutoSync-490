"""Before / after videos from a TikTok test run (17 Nov, step 18d)."""
import csv
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from conftest import HAS_FFMPEG

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not HAS_FFMPEG, reason="needs ffmpeg")
def test_show_cases_writes_before_after_and_index(tmp_path, monkeypatch):
    run = tmp_path / "wild_out" / "m1"
    d = run / "clipA"
    d.mkdir(parents=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=25:duration=4",
                    "-f", "lavfi", "-i", "sine=frequency=300:duration=4", "-shortest", "-c:v", "libx264", "-c:a", "aac",
                    str(d / "clip.mp4")], check=True)
    x = (0.1 * np.sin(np.arange(16000 * 4) / 16000 * 2 * np.pi * 300)).astype(np.float32)
    sf.write(d / "shift+1.8.wav", np.concatenate([np.zeros(int(1.8 * 16000), np.float32), x]), 16000)
    sf.write(d / "mismatch.wav", x, 16000)
    rows = [{"video": "clipA", "case": "shift+1.8", "expected_tau": "1.8", "found_tau": "1.76", "err": "-1.0",
             "err_rel": "", "match": "unsure", "status": "review", "confidence": "0.6", "method": "face"},
            {"video": "clipA", "case": "mismatch", "expected_tau": "", "found_tau": "3.1", "err": "", "err_rel": "",
             "match": "no", "status": "no_match", "confidence": "0.1", "method": "face"}]
    with open(run / "wild_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    monkeypatch.setattr(sys, "argv", ["show_cases.py", "--run", str(run)])
    runpy.run_path(str(ROOT / "scripts" / "show_cases.py"), run_name="__main__")
    v = run / "videos" / "clipA"
    assert (v / "0_original_with_its_own_sound.mp4").exists() and (v / "shift+1.8_2_BEFORE_out_of_sync.mp4").exists()
    assert (v / "shift+1.8_1_AUDIO_given_true_+1.80s.wav").exists() and (v / "mismatch_1_AUDIO_given_true_other_video.wav").exists()
    assert (v / "shift+1.8_3_AFTER_tool_found_+1.76s_review.mp4").exists()
    assert (v / "mismatch_2_BEFORE_wrong_sound.mp4").exists() and not list(v.glob("mismatch_3_AFTER*"))
    idx = (run / "videos" / "INDEX.md").read_text()
    assert "close, but not sure enough" in idx and "OK (did not sync a wrong sound)" in idx
