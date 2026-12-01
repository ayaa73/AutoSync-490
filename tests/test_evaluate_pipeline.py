"""Smoke test of the evaluation scripts end to end (evaluate -> fit_confidence -> report) on
synthetic clips, with a fake embedding network in place of SyncNet. Checks that the scripts
run, write the expected rows, refuse the test split before the freeze, and resume."""
import csv
import json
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


def run(script, args, monkeypatch):
    extra = ["--allow-cpu"] if script == "evaluate.py" else []          # the tests run without a GPU
    monkeypatch.setattr(sys, "argv", [script] + [str(x) for x in args] + extra)
    runpy.run_path(str(ROOT / "scripts" / script), run_name="__main__")


@pytest.fixture
def setup(tmp_path, rng, monkeypatch):
    import cv2
    import autosync.models.syncnet as S
    monkeypatch.setattr(S, "FrozenSyncNet", lambda *a, **k: FakeNet())
    rows = []
    for spk in ("s2", "s4", "s9"):
        for k in range(2):
            sid = f"grid_{spk}_c{k}"
            audio = speechlike(rng, 3.0)
            frames = np.repeat(np.repeat(frames_from_audio(audio), 2, 1), 2, 2)      # 64 x 64
            crop = tmp_path / f"{sid}.avi"
            vw = cv2.VideoWriter(str(crop), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 64))
            for f in frames:
                vw.write(f)
            vw.release()
            wav = tmp_path / f"{sid}.wav"
            sf.write(wav, audio, 16000)
            rows.append({"source_id": sid, "speaker": spk, "split": "calib", "status": "ok",
                         "crop_path": crop, "audio_path": wav, "face_coverage": 1.0, "dataset": "grid"})
    pre = tmp_path / "preprocessed.csv"
    with open(pre, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ck = tmp_path / "best.pt"
    torch.manual_seed(0)
    torch.save({"model": MatchOffsetHead().state_dict()}, ck)
    return tmp_path, pre, ck


def test_evaluate_fit_report(setup, monkeypatch):
    tmp, pre, ck = setup
    out = tmp / "eval" / "calib.csv"
    args = ["--pre", pre, "--split", "calib", "--ckpt", ck, "--syncnet", tmp, "--out", out,
            "--group", 3, "--levels", "C0,C2"] + ([] if HAS_FFMPEG else ["--no-ffmpeg"])
    run("evaluate.py", args, monkeypatch)
    rows = list(csv.DictReader(open(out)))
    # 2 groups x 2 levels x 2 modes x 3 videos x 3 recorder files
    assert len(rows) == 2 * 2 * 2 * 3 * 3
    pos = [r for r in rows if r["is_match"] == "1"]
    assert len(pos) == 2 * 2 * 2 * 3
    assert all(r["m1_err_s"] and r["b_err_s"] and r["b0_err_s"] for r in pos)
    assert all(r["hyb_err_s"] and r["m1t1_err_s"] and r["m1eu_err_s"] and r["cos_recall"] in "01" for r in pos)
    assert all(json.loads(r["cands"]) for r in rows)
    assert all(r["rule"].startswith("fused") and r["m1h_tau_s"] for r in rows)
    assert all(r["g_err_s"] for r in pos if r["mode"] == "CAM") and not any(r["g_err_s"] for r in pos if r["mode"] == "VID")
    # GCC-PHAT is exact on clean CAM C0 (camera and recorder share the clean source)
    g = [abs(float(r["g_err_s"])) for r in pos if r["mode"] == "CAM" and r["level"] == "C0"]
    assert max(g) < 0.04
    # rerunning resumes: nothing is added
    run("evaluate.py", args, monkeypatch)
    assert len(list(csv.DictReader(open(out)))) == len(rows)

    conf = tmp / "eval" / "confidence.json"
    run("fit_confidence.py", ["--calib", out, "--out", conf], monkeypatch)
    cal = json.loads(conf.read_text())
    assert set(cal) == {"m1", "syncnet_b", "gcc_phat"}
    assert len(cal["m1"]["w_match"]) == len(cal["m1"]["w"])          # M1's own P(right file) model
    # baselines are fitted on their own errors (g_err_s here; GCC-PHAT is exact on CAM C0), not an all-zero target
    assert any(abs(x) > 1e-6 for x in cal["gcc_phat"]["w"][1:])
    run("report.py", ["--pred", out, "--conf", conf, "--out", tmp / "eval" / "report", "--n-boot", 50], monkeypatch)
    rep = json.loads((tmp / "eval" / "report.json").read_text())
    assert set(rep["cells"]) == {"VID_C0", "VID_C2", "CAM_C0", "CAM_C2"}
    assert rep["group_size_M"] == 3
    assert "acc1f" in rep["cells"]["CAM_C0"]["gcc_phat"] and "ece" in rep["cells"]["VID_C0"]["m1"]
    assert "hyb_vs_syncnet_b" in rep["cells"]["VID_C0"] and "eu_recall" in rep["cells"]["VID_C0"]
    run("tune_rules.py", ["--pred", out, "--out", tmp / "eval" / "rules.json"], monkeypatch)
    rules = json.loads((tmp / "eval" / "rules.json").read_text())
    # w -> infinity picks the smallest distance, i.e. the hybrid rule
    assert rules["fused"]["1000000.0"]["mean"] == pytest.approx(rules["fixed"]["hyb"]["mean"])
    assert 0 <= rules["fused_b"][str(rules["best_w_b"])]["mean"] <= 1
    # apply_rule recomputes the fused rule from the stored candidates: same numbers as evaluate.py
    run("apply_rule.py", ["--pred", out, "--out", tmp / "eval" / "re.csv"], monkeypatch)
    again = list(csv.DictReader(open(tmp / "eval" / "re.csv")))
    assert [float(r["m1_tau_s"]) for r in again] == pytest.approx([float(r["m1_tau_s"]) for r in rows])
    assert (tmp / "eval" / "report.md").read_text().startswith("# AutoSync metrics")
    # change 3 of the 31 Oct review: SyncNet-only vs head-only vs both, same fitting
    run("match_ablation.py", ["--calib", out, "--val", out, "--out", tmp / "eval" / "abl.json"], monkeypatch)
    abl = json.loads((tmp / "eval" / "abl.json").read_text())
    assert set(abl["mean_top1"]) == {"A_syncnet", "B_head", "C_both", "raw_syncnet_b_conf", "raw_head_match_p"}
    assert all(0 <= v <= 1 for v in abl["mean_top1"].values())


def test_test_split_needs_freeze(setup, monkeypatch):
    tmp, pre, ck = setup
    with pytest.raises(SystemExit, match="after the freeze"):
        run("evaluate.py", ["--pre", pre, "--split", "test", "--ckpt", ck, "--syncnet", tmp,
                            "--out", tmp / "t.csv"], monkeypatch)


def test_cache_script_resumes_skips_crashed_clip_and_packs(setup, monkeypatch):
    tmp, pre, _ = setup
    out, packed = tmp / "cache", tmp / "packed"
    out.mkdir()
    # a previous run died in the middle of this clip: "start" logged, no "done", no .npz
    (out / "_progress.log").write_text("start grid_s2_c0\n")
    (out / "grid_s4_c0.npz").write_bytes(b"half a file")          # damaged by a crash
    args = ["--pre", pre, "--split", "calib", "--syncnet", tmp, "--out", out, "--packed", packed,
            "--video-versions", 1, "--audio-versions", 1]
    run("cache_embeddings.py", args, monkeypatch)
    index = json.loads((packed / "index.json").read_text())
    clips = {e["clip_id"] for e in index if e["speaker"] != "__noise__"}
    assert "grid_s2_c0" not in clips and "grid_s4_c0" not in clips      # crashed one skipped, damaged one dropped
    assert len(clips) == 4
    assert not (out / "grid_s4_c0.npz").exists()
    log = (out / "_progress.log").read_text().split("\n")
    assert "done grid_s2_c1" in log and "done grid_s2_c0" not in log
    # --pack-only embeds nothing new; the next normal run redoes only the damaged clip
    run("cache_embeddings.py", args + ["--pack-only"], monkeypatch)
    assert len(json.loads((packed / "index.json").read_text())) == 5
    run("cache_embeddings.py", args, monkeypatch)
    assert (out / "grid_s4_c0.npz").exists() and not (out / "grid_s2_c0.npz").exists()


def test_evaluate_skips_clips_too_short_for_2s_overlap(setup, monkeypatch, rng):
    """(15 Nov) a 2.04 s movie clip gives < 50 video windows: it is left out, not a crash."""
    import cv2
    tmp, pre, ck = setup
    rows = list(csv.DictReader(open(pre)))
    audio = speechlike(rng, 2.04)
    frames = np.repeat(np.repeat(frames_from_audio(audio), 2, 1), 2, 2)
    crop = tmp / "short.avi"
    vw = cv2.VideoWriter(str(crop), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 64))
    for f in frames:
        vw.write(f)
    vw.release()
    sf.write(tmp / "short.wav", audio, 16000)
    rows.append({**rows[0], "source_id": "ava_short", "speaker": "film1", "crop_path": crop, "audio_path": tmp / "short.wav"})
    with open(pre, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out = tmp / "eval" / "short.csv"
    run("evaluate.py", ["--pre", pre, "--split", "calib", "--ckpt", ck, "--syncnet", tmp, "--out", out,
                        "--group", 7, "--levels", "C0", "--modes", "VID", "--no-ffmpeg"], monkeypatch)
    got = list(csv.DictReader(open(out)))
    assert got and "ava_short" not in {r["clip"] for r in got} | {r["audio_clip"] for r in got}


def test_evaluate_with_w2l(setup, monkeypatch):
    """--w2l adds the second expert's columns and changes nothing in the old ones."""
    pytest.importorskip("librosa")
    from autosync.models.wav2lip_expert import SyncNetColor
    tmp, pre, ck = setup
    torch.manual_seed(1)
    torch.save({"state_dict": SyncNetColor().state_dict()}, tmp / "lipsync_expert.pth")
    base = ["--pre", pre, "--split", "calib", "--ckpt", ck, "--syncnet", tmp, "--group", 3, "--levels", "C0",
            "--modes", "VID"] + ([] if HAS_FFMPEG else ["--no-ffmpeg"])
    run("evaluate.py", base + ["--out", tmp / "a.csv"], monkeypatch)
    run("evaluate.py", base + ["--out", tmp / "b.csv", "--w2l", tmp / "lipsync_expert.pth"], monkeypatch)
    a, b = list(csv.DictReader(open(tmp / "a.csv"))), list(csv.DictReader(open(tmp / "b.csv")))
    assert len(a) == len(b)
    for ra, rb in zip(a, b):
        for k in ("m1_tau_s", "b_tau_s", "m1_match_p", "cands", "tau_s"):
            assert ra[k] == rb[k], k
        assert not ra["cands2"] and rb["cands2"]
        c2 = json.loads(rb["cands2"])
        assert all(len(x) == 8 for x in c2) and len(c2) >= len(json.loads(rb["cands"]))
    pos = [r for r in b if r["is_match"] == "1"]
    assert all(r["w2_err_s"] and r["w2_recall"] in "01" for r in pos)
    runpy.run_path  # noqa: B018
    monkeypatch.setattr(sys, "argv", ["tune_expert2.py", "--choose", str(tmp / "b.csv"), "--check", str(tmp / "b.csv"),
                                      "--out", str(tmp / "e2.json")])
    runpy.run_path(str(ROOT / "scripts" / "tune_expert2.py"), run_name="__main__")
    res = json.load(open(tmp / "e2.json"))
    assert "w2" in res and "check_gain_points" in res


def test_evaluate_one_damage_levels(setup, monkeypatch):
    """(19 Nov) 19z: evaluate.py accepts the one-damage levels and writes their name in the level column."""
    tmp, pre, ck = setup
    out = tmp / "eval" / "factors.csv"
    lv = "C0,F_noise,F_echo,F_codec,F_face,F_crf,F_occ,C2"
    run("evaluate.py", ["--pre", pre, "--split", "calib", "--ckpt", ck, "--syncnet", tmp, "--out", out,
                        "--group", 3, "--levels", lv, "--modes", "VID"] + ([] if HAS_FFMPEG else ["--no-ffmpeg"]), monkeypatch)
    rows = list(csv.DictReader(open(out)))
    assert {r["level"] for r in rows} == set(lv.split(","))
    assert all(r["mode"] == "VID" for r in rows)


def test_cache_check_is_remembered_across_restarts(setup, monkeypatch):
    """(19 Nov) a restart does not re-read checked files from Drive, but a file that changed is checked again."""
    tmp, pre, _ = setup
    out, packed = tmp / "cache2", tmp / "packed2"
    args = ["--pre", pre, "--split", "calib", "--syncnet", tmp, "--out", out, "--packed", packed,
            "--video-versions", 1, "--audio-versions", 1]
    run("cache_embeddings.py", args, monkeypatch)
    ok = (out / "_checked.tsv").read_text().splitlines()
    n = len(ok)
    assert n >= 2 and all(ln.split("\t")[0].endswith(".npz") and json.loads(ln.split("\t")[2]) for ln in ok)
    (out / "grid_s2_c1.npz").write_bytes(b"damaged later")          # size changed: must be checked again
    run("cache_embeddings.py", args + ["--pack-only"], monkeypatch)
    index = json.loads((packed / "index.json").read_text())
    assert "grid_s2_c1" not in {e["clip_id"] for e in index}       # damaged file found and dropped
    assert len(index) == (n - 1) + 1                                 # the other checked clips + the noise bank


def test_packed_backup_restores_without_repacking(setup, monkeypatch):
    """(19 Nov) after a disconnect the packed split is copied back from Drive instead of re-packed."""
    tmp, pre, _ = setup
    out, packed, bk = tmp / "cache3", tmp / "packed3", tmp / "drive_packed3"
    args = ["--pre", pre, "--split", "calib", "--syncnet", tmp, "--out", out, "--packed", packed,
            "--video-versions", 1, "--audio-versions", 1, "--packed-backup", bk]
    run("cache_embeddings.py", args, monkeypatch)
    assert (bk / "index.json").exists() and not bk.with_name(bk.name + ".tmp").exists()
    first = (packed / "index.json").read_text()
    import shutil
    shutil.rmtree(packed)                                         # Colab's disk wiped by a disconnect
    import autosync.data.cache as cache_mod
    real = cache_mod.pack_split
    monkeypatch.setattr(cache_mod, "pack_split", lambda *a, **k: (_ for _ in ()).throw(AssertionError("re-packed")))
    run("cache_embeddings.py", args, monkeypatch)
    assert (packed / "index.json").read_text() == first
    monkeypatch.setattr(cache_mod, "pack_split", real)
    # a clip list that no longer matches (a cached clip removed) -> packed again, never a stale copy
    victim = sorted(out.glob("grid_*.npz"))[0]
    victim.unlink()
    run("cache_embeddings.py", args + ["--pack-only"], monkeypatch)
    ids = {e["clip_id"] for e in json.loads((packed / "index.json").read_text())}
    assert victim.stem not in ids
