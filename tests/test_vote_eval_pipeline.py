"""scripts/vote_eval.py end to end on synthetic tracks with a fake embedding network (the answers are meaningless:
this only checks that the script runs, rejoins the pieces, writes paired rows, resumes and prints the verdict line)."""
import csv
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from autosync.models.head import MatchOffsetHead
from conftest import HAS_FFMPEG, speechlike
from test_cache_and_training import FakeNet, frames_from_audio

ROOT = Path(__file__).resolve().parents[1]


def run(args, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["vote_eval.py"] + [str(x) for x in args])
    runpy.run_path(str(ROOT / "scripts" / "vote_eval.py"), run_name="__main__")


@pytest.fixture
def wild(tmp_path, rng, monkeypatch):
    import cv2
    import autosync.models.syncnet as S
    monkeypatch.setattr(S, "FrozenSyncNet", lambda *a, **k: FakeNet())
    rows = []
    for vid in ("va", "vb", "vc"):
        for k in range(3):                                   # three consecutive 5 s pieces = a 15 s track
            sid = f"wild_{vid}_t0_{125 * k}"
            audio = speechlike(rng, 5.0)
            frames = np.repeat(np.repeat(frames_from_audio(audio), 2, 1), 2, 2)
            crop = tmp_path / f"{sid}.avi"
            vw = cv2.VideoWriter(str(crop), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 64))
            for f in frames:
                vw.write(f)
            vw.release()
            wav = tmp_path / f"{sid}.wav"
            sf.write(wav, audio, 16000)
            rows.append({"source_id": sid, "dataset": "wild", "group": vid, "speaker": f"{vid}:t0", "session": str(125 * k),
                         "split": "val", "crop_path": crop, "audio_path": wav, "n_frames": len(frames),
                         "face_coverage": 1.0, "status": "ok"})
    pre = tmp_path / "preprocessed.csv"
    with open(pre, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ck = tmp_path / "best.pt"
    torch.manual_seed(0)
    torch.save({"model": MatchOffsetHead().state_dict()}, ck)
    return tmp_path, pre, ck


def test_vote_eval_runs_resumes_and_prints_the_verdict(wild, monkeypatch, capsys):
    tmp, pre, ck = wild
    out = tmp / "vote.csv"
    args = ["--pre", pre, "--ckpt", ck, "--syncnet", tmp, "--out", out, "--levels", "C0,C2", "--allow-cpu"] \
        + ([] if HAS_FFMPEG else ["--no-ffmpeg"])
    run(args, monkeypatch)
    rows = list(csv.DictReader(open(out)))
    assert len(rows) == 3 * 2 * 2                                     # 3 tracks x 2 levels x 2 modes
    assert {r["n_pieces"] for r in rows} == {"3"} and {r["video_s"] for r in rows} == {"15.0"}
    assert all(r["base_err_s"] and r["out_err_s"] and r["o15_err_s"] for r in rows)
    assert all(int(r["vote_n"]) >= 2 for r in rows)                   # a 15 s track has 10 s pieces
    for r in rows:                                                    # output = base unless the vote overrode it
        if r["force_review"] == "0":
            assert r["out_tau_s"] == r["base_tau_s"]
    text = capsys.readouterr().out
    assert "3 tracks of 12-30 s" in text and "WINDOW VOTE KEPT:" in text and "TOO FEW CASES" in text
    run(args, monkeypatch)                                            # a second run resumes: nothing is added
    assert len(list(csv.DictReader(open(out)))) == len(rows)
    run(["--pre", pre, "--out", out, "--summary-only"], monkeypatch)  # CPU summary from the CSV
    assert "paired cases from 3 tracks" in capsys.readouterr().out


def test_vote_eval_refuses_cpu_without_the_flag(wild, monkeypatch):
    tmp, pre, ck = wild
    if torch.cuda.is_available():
        pytest.skip("this machine has a GPU")
    with pytest.raises(SystemExit, match="NO GPU"):
        run(["--pre", pre, "--ckpt", ck, "--syncnet", tmp, "--out", tmp / "v.csv"], monkeypatch)
