"""EDA script: runs end to end on tiny fake data, finds a leak, and never opens test clips."""
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
cv2 = pytest.importorskip("cv2")
sf = pytest.importorskip("soundfile")
pytest.importorskip("matplotlib")
pytest.importorskip("pandas")


def fake_clip(d, name, n=60, seed=0):
    rng = np.random.default_rng(seed)
    crop = d / f"{name}.avi"
    w = cv2.VideoWriter(str(crop), cv2.VideoWriter_fourcc(*"XVID"), 25, (224, 224))
    for i in range(n):
        w.write(rng.integers(0, 255, (224, 224, 3), dtype=np.uint8))
    w.release()
    wav = d / f"{name}.wav"
    t = np.arange(n * 640) / 16000
    sf.write(wav, (0.1 * np.sin(2 * np.pi * 200 * t) * (t > 0.5)).astype(np.float32), 16000)
    return str(crop), str(wav)


def run(args):
    return subprocess.run([sys.executable, str(ROOT / "scripts/eda.py"), *args], capture_output=True, text=True)


def test_eda_end_to_end(tmp_path):
    rows = []
    for i, (spk, split) in enumerate([("s1", "train"), ("s1", "train"), ("s5", "val"), ("s2", "calib")]):
        c, a = fake_clip(tmp_path, f"grid_{spk}_{i}", seed=i)
        rows.append(dict(source_id=f"grid_{spk}_{i}", dataset="grid", group=spk, speaker=spk, split=split,
                         crop_path=c, audio_path=a, n_frames=60, face_coverage=1.0, status="ok"))
    # a test clip whose files do not exist: the script must count it and never open it
    rows.append(dict(source_id="grid_s10_0", dataset="grid", group="s10", speaker="s10", split="test",
                     crop_path="/nonexistent.avi", audio_path="/nonexistent.wav", n_frames=75, face_coverage=1.0,
                     status="ok"))
    rows.append(dict(source_id="grid_s1_9", dataset="grid", group="s1", speaker="s1", split="train",
                     status="no_face_track"))
    pre = tmp_path / "preprocessed.csv"
    with open(pre, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) )
        w.writeheader()
        for r in rows:
            w.writerow(r)
    lab = tmp_path / "labels"
    lab.mkdir()
    with open(lab / "filmA-activespeaker.csv", "w") as f:
        for k, t in enumerate(np.arange(900, 904, 0.04)):
            f.write(f"filmA,{t:.2f},0.4,0.3,0.6,0.6,{'SPEAKING_AUDIBLE' if t < 903 else 'NOT_SPEAKING'},filmA_900_960:1\n")
    spl = tmp_path / "ava_splits.csv"
    spl.write_text("unit,split\nfilmA,train\n")
    out = tmp_path / "eda"
    r = run(["--pre", str(pre), "--ava-labels", str(lab), "--ava-splits", str(spl), "--levels-demo",
             "--sample", "10", "--out", str(out)])
    assert r.returncode == 0, r.stderr
    md = (out / "EDA.md").read_text()
    assert "no speaker or film appears in more than one split" in md
    assert "| GRID | test | 1 speakers | 1 |" in md                 # counted
    assert "nonexistent" not in r.stdout                            # never opened
    assert "no_face_track 1" in md
    assert "SPEAKING_AUDIBLE" in md and "1 of them at least 2 s" in md
    for f in ("fig_clips", "fig_groups", "fig_content", "fig_ava", "fig_levels"):
        assert (out / f"{f}.png").exists()


def test_eda_reports_a_leak_and_refuses_test_eval(tmp_path):
    pre = tmp_path / "p.csv"
    pre.write_text("source_id,dataset,group,split,n_frames,face_coverage,status\n"
                   "a,grid,s1,train,50,1,no_face_track\nb,grid,s1,val,50,1,no_face_track\n")
    r = run(["--pre", str(pre), "--sample", "0", "--out", str(tmp_path / "o")])
    assert r.returncode == 0, r.stderr
    assert "FAILED: grid:s1" in (tmp_path / "o" / "EDA.md").read_text()
    ev = tmp_path / "test.csv"
    ev.write_text("split,mode,level,clip,is_match,tau_s,video_s\ntest,CAM,C0,x,1,1.0,3.0\n")
    r = run(["--eval", str(ev), "--out", str(tmp_path / "o2")])
    assert r.returncode != 0 and "test split stays closed" in r.stderr


def test_eda_real_life_clips_and_sync_check(tmp_path):
    """(17 Nov) Shofo and hand-picked clips are shown as their own sources, with the per-clip sync table."""
    rows = []
    for i, (sid, grp, split) in enumerate([("wild_sh72ab_t0_0", "sh72ab", "train"), ("wild_sh72ab_t0_125", "sh72ab", "train"),
                                           ("wild_sh73cd_t0_0", "sh73cd", "val"), ("wild_pod1_t0_0", "pod1", "train"),
                                           ("wild_254231ee_t0_0", "254231ee", "train")]):     # (18 Nov) Shofo id without "sh"
        c, a = fake_clip(tmp_path, sid, seed=i)
        rows.append(dict(source_id=sid, dataset="wild", group=grp, speaker=f"{grp}:t0", split=split, crop_path=c,
                         audio_path=a, n_frames=60, face_coverage=1.0, status="ok",
                         licence="Shofo talking-head dataset" if grp == "254231ee" else "public clip"))
    pre = tmp_path / "preprocessed.csv"
    with open(pre, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cs = tmp_path / "clip_sync.csv"
    cs.write_text("source_id,group,split,n_frames,delta,conf\n"
                  "wild_sh72ab_t0_0,sh72ab,train,60,0,6.1\nwild_sh72ab_t0_125,sh72ab,train,60,5,4.0\n"
                  "wild_sh73cd_t0_0,sh73cd,val,60,,\nwild_pod1_t0_0,pod1,train,60,1,1.2\nwild_254231ee_t0_0,254231ee,train,60,1,8.0\n"
                  "ava_film_1,film,train,60,0,7.5\n")
    out = tmp_path / "eda"
    r = run(["--pre", str(pre), "--clip-sync", str(cs), "--frames", "2", "--sample", "4", "--out", str(out)])
    assert r.returncode == 0, r.stderr
    md = (out / "EDA.md").read_text()
    assert "| SHOFO | train | 2 videos | 3 |" in md and "| WILD | train | 1 videos | 1 |" in md
    assert "| SHOFO | 4 | 2 (50 %) | 1 (25 %) | 1 (25 %) |" in md        # kept / unclear / off-sync
    assert "| AVA | 1 | 1 (100 %)" in md
    assert (out / "fig_clip_sync.png").exists()
    assert (out / "CHECK_ONLY_sample_frames_not_for_report.jpg").exists()
