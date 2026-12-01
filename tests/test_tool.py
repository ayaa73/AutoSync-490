"""Final tool: the routing rules (tool.decide) and the audio shift used to write the synced video."""
import importlib.util
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from autosync.tool import GccResult, TrackResult, decide


def T(i, tau, conf=0.9, mp=0.9, auto=True, match=True, f0=0):
    return TrackResult(track=i, first_frame=f0, n_frames=100, tau_s=tau, confidence=conf, match_p=mp,
                       auto=auto, match=match)


def test_one_confident_face_syncs():
    d = decide([T(0, 1.20)], None)
    assert (d.match, d.status, d.offset_s) == ("yes", "auto", 1.20)


def test_listener_face_is_ignored():
    # two people on screen: the speaker matches, the listener does not
    d = decide([T(0, 1.20), T(1, -3.0, conf=0.1, mp=0.05, auto=False, match=False)], None)
    assert d.status == "auto" and d.offset_s == 1.20 and d.method == "face model (track 0)"


def test_two_speakers_that_agree_sync():
    d = decide([T(0, 1.20, conf=0.8), T(1, 1.24, conf=0.95)], None)
    assert d.status == "auto" and d.offset_s == 1.24          # the most confident one, within 2 frames


def test_two_speakers_that_disagree_go_to_review():
    d = decide([T(0, 1.20), T(1, 2.00)], None)
    assert (d.match, d.status) == ("unsure", "review")


def test_confident_camera_sound_wins():
    d = decide([T(0, 1.22, conf=0.5, auto=False)], GccResult(1.20, 12.0, 0.99, True))
    assert d.status == "auto" and d.method.startswith("audio-to-audio") and d.offset_s == 1.20


def test_camera_sound_and_face_disagree_go_to_review():
    d = decide([T(0, 3.00)], GccResult(1.20, 12.0, 0.99, True))
    assert d.status == "review"


def test_no_face_matches_is_no_match():
    d = decide([T(0, 1.0, conf=0.1, mp=0.1, auto=False, match=False)], None)
    assert (d.match, d.status, d.offset_s) == ("no", "no_match", None)


def test_unsure_face_goes_to_review():
    d = decide([T(0, 1.0, conf=0.5, mp=0.8, auto=False)], None)
    assert (d.match, d.status) == ("unsure", "review")


def test_no_face_no_sound_goes_to_review():
    d = decide([], None)
    assert d.status == "review" and d.offset_s is None


def test_no_face_weak_camera_sound_goes_to_review():
    d = decide([], GccResult(1.0, 2.0, 0.3, False))
    assert d.status == "review"


def _load_script():
    p = Path(__file__).resolve().parents[1] / "scripts" / "autosync_sync.py"
    spec = importlib.util.spec_from_file_location("autosync_sync", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
@pytest.mark.parametrize("tau", [0.8, -0.6])
def test_shift_puts_the_click_under_the_right_frame(tmp_path, tau):
    """tau = audio-file time under the first video frame. A click at file time t must land at
    video time t - tau in the synced video."""
    s = _load_script()
    sr, click_at = 16000, 2.0
    rec = np.zeros(int(sr * 5), np.float32)
    rec[int(click_at * sr):int(click_at * sr) + 160] = 0.9
    sf.write(tmp_path / "rec.wav", rec, sr)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=gray:s=64x64:r=25:d=4",
                    "-c:v", "libx264", str(tmp_path / "v.mp4")], check=True)
    assert not s.has_audio(tmp_path / "v.mp4")
    s.shift_and_mux(tmp_path / "v.mp4", tmp_path / "rec.wav", tau, tmp_path / "out.mp4")
    assert s.has_audio(tmp_path / "out.mp4")
    s.to_wav(tmp_path / "out.mp4", tmp_path / "out.wav")
    y, _ = sf.read(tmp_path / "out.wav")
    got = np.argmax(np.abs(y)) / sr
    assert abs(got - (click_at - tau)) < 0.03, got
    # a video without sound gets a silent track for SyncNet's pipeline, at 25 fps
    s.prepare_video(tmp_path / "v.mp4", tmp_path / "v25.mp4", with_audio=False)
    assert s.has_audio(tmp_path / "v25.mp4")


FAKE_PIPELINE = '''
import argparse, pickle, shutil, numpy as np
from pathlib import Path
ap = argparse.ArgumentParser()
for k in ("--videofile", "--reference", "--data_dir", "--min_track", "--min_face_size"):
    ap.add_argument(k)
a = ap.parse_args()
here = Path(__file__).parent
work = Path(a.data_dir)
(work / "pywork" / "clip").mkdir(parents=True, exist_ok=True)
(work / "pycrop" / "clip").mkdir(parents=True, exist_ok=True)
f0, n = [int(x) for x in (here / "track.txt").read_text().split()]
shutil.copy(here / "crop.avi", work / "pycrop" / "clip" / "00000.avi")
with open(work / "pywork" / "clip" / "tracks.pckl", "wb") as f:
    pickle.dump([{"track": {"frame": np.arange(f0, f0 + n)}, "proc_track": {}}], f)
'''


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_tool_end_to_end(tmp_path, rng, monkeypatch):
    """Whole tool on synthetic media: a fake SyncNet face pipeline gives one face track that starts
    1 s into the video, a fake embedding network stands in for SyncNet. True offset 3.0 s."""
    import json, runpy, sys
    import cv2
    import torch
    import autosync.models.syncnet as S
    from autosync.eval.confidence import Calibrator
    from autosync.models.head import MatchOffsetHead
    from conftest import speechlike
    from test_cache_and_training import FakeNet, frames_from_audio
    import autosync.inference.predict as P
    monkeypatch.setattr(S, "FrozenSyncNet", lambda *a, **k: FakeNet())
    real = P.m1_variants

    def m1_untrained_head(model, v, a, *args, **kw):
        # the head here is untrained, so let SyncNet's distance pick the track offset; this checks the
        # plumbing (track time -> whole-video time), not the head
        out = real(model, v, a, *args, **kw)
        out["fused"] = dict(out["fused"], tau_s=P.syncnet_b_predict(v, a, out["b_dist"])["tau_s"])
        return out
    monkeypatch.setattr(P, "m1_variants", m1_untrained_head)
    sr, tau, f0 = 16000, 3.0, 25
    rec = speechlike(rng, 12.0)
    sf.write(tmp_path / "rec.wav", rec, sr)
    cam = rec[int(tau * sr):int((tau + 6) * sr)]
    sf.write(tmp_path / "cam.wav", cam + 0.003 * rng.standard_normal(len(cam)).astype(np.float32), sr)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=gray:s=64x64:r=25:d=6",
                    "-i", str(tmp_path / "cam.wav"), "-shortest", "-c:v", "libx264", "-c:a", "aac",
                    str(tmp_path / "talk.mp4")], check=True)
    sn = tmp_path / "syncnet"
    sn.mkdir()
    (sn / "run_pipeline.py").write_text(FAKE_PIPELINE)
    crop = frames_from_audio(cam[f0 * 640:])
    crop = np.repeat(np.repeat(crop, 2, 1), 2, 2)
    vw = cv2.VideoWriter(str(sn / "crop.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 64))
    for f in crop:
        vw.write(f)
    vw.release()
    (sn / "track.txt").write_text(f"{f0} {len(crop)}")
    torch.manual_seed(0)
    torch.save({"model": MatchOffsetHead().state_dict()}, tmp_path / "best.pt")
    m1 = Calibrator("m1", mean=[0] * 6, std=[1] * 6, w=[5, 0, 0, 0, 0, 0, 0], theta=0.5, theta_match=0.0)
    g = Calibrator("gcc_phat", mean=[0, 0], std=[1, 1], w=[5, 0, 0], theta=0.5)
    from dataclasses import asdict
    (tmp_path / "conf.json").write_text(json.dumps({"m1": asdict(m1), "gcc_phat": asdict(g)}))

    def tool(out, *extra):
        monkeypatch.setattr(sys, "argv", ["autosync_sync.py", "--video", tmp_path / "talk.mp4", "--audio",
                                          tmp_path / "rec.wav", "--syncnet", sn, "--ckpt", tmp_path / "best.pt",
                                          "--conf", tmp_path / "conf.json", "--out", tmp_path / out, *extra])
        sys.argv = [str(x) for x in sys.argv]
        runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "autosync_sync.py"), run_name="__main__")
        return json.loads((tmp_path / out / "report.json").read_text())

    r = tool("a")                                    # camera has sound: audio-to-audio decides
    assert r["status"] == "auto" and r["method"].startswith("audio-to-audio")
    assert abs(r["offset_s"] - tau) < 0.02
    assert (tmp_path / "a" / "synced.mp4").exists()
    assert (tmp_path / "a" / "1_BEFORE_video_with_the_audio_file_as_given.mp4").exists()     # (19 Nov) watchable pair
    assert len(list((tmp_path / "a").glob("2_AFTER_tool_moved_audio_*_synced.mp4"))) == 1
    r = tool("b", "--no-gcc")                         # face model alone, track starts at frame 25
    assert r["tracks"][0]["first_frame"] == f0
    assert r["method"] == "face model (track 0)"
    assert abs(r["tracks"][0]["tau_s"] - tau) <= 0.04, r["tracks"]


def test_unclear_match_goes_to_review_not_no_match():
    """14 Nov, real phone video: best match probability 0.59 (below theta_match) gave a confident
    'no match' for the right audio. Between the two thresholds the tool must ask a person."""
    tracks = [T(0, 1.89, conf=0.53, mp=0.59, auto=False, match=False),
              T(1, 7.36, conf=0.12, mp=0.58, auto=False, match=False)]
    tracks[0].no_match = False
    tracks[1].no_match = False
    d = decide(tracks, None)
    assert (d.match, d.status) == ("unsure", "review")
    assert d.offset_s == 1.89 and "track 0" in d.method


def test_all_faces_clearly_below_nomatch_is_no_match():
    tracks = [T(0, 1.0, conf=0.05, mp=0.1, auto=False, match=False)]
    tracks[0].no_match = True
    assert decide(tracks, None).status == "no_match"


def test_calibrator_three_bands():
    from autosync.eval.confidence import Calibrator
    import numpy as np
    cal = Calibrator("m1", theta=0.5, theta_match=0.6, theta_nomatch=0.3)
    cal.confidence = lambda rows: np.asarray([r["c"] for r in rows])
    cal.match_probability = lambda rows: np.asarray([r["m"] for r in rows])
    rows = [{"c": 0.9, "m": 0.9}, {"c": 0.9, "m": 0.5}, {"c": 0.9, "m": 0.2}, {"c": 0.2, "m": 0.9}]
    assert list(cal.status(rows)) == ["auto", "review", "no_match", "review"]
    old = Calibrator("m1", theta=0.5, theta_match=0.6)            # file without theta_nomatch: as before
    old.confidence, old.match_probability = cal.confidence, cal.match_probability
    assert list(old.status(rows)) == ["auto", "no_match", "no_match", "review"]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
@pytest.mark.parametrize("fps", ["25", "30", "30000/1001", "60"])
def test_prepare_video_keeps_frames_and_sound_together(tmp_path, fps):
    """18 Nov bug: '-r 25' put 2 extra frames at the start of 30/60 fps videos (phones, TikTok), so the face came
    80 ms late for its own sound. A white flash and a beep at the same moments must stay on the same 25 fps frame."""
    import cv2
    spec = importlib.util.spec_from_file_location("autosync_sync", Path(__file__).parents[1] / "scripts" / "autosync_sync.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    src, v25, wav = tmp_path / "src.mp4", tmp_path / "v25.mp4", tmp_path / "a.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                    f"color=black:s=160x120:r={fps}:d=5,geq=lum='if(lt(mod(T,1),0.12)*gte(T,1),255,0)':cb=128:cr=128",
                    "-f", "lavfi", "-i", "aevalsrc='if(lt(mod(t,1),0.12)*gte(t,1),0.5*sin(2*PI*1000*t),0)':s=48000:d=5",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(src)], check=True)
    tool.prepare_video(src, v25, True)
    tool.to_wav(v25, wav)
    lum = np.array([f.mean() for f in tool.read_frames(v25)])
    flash = np.where((lum[1:] > 100) & (lum[:-1] <= 100))[0] + 1
    a, sr = sf.read(wav)
    on = np.abs(a) > 0.05
    beep = (np.where(on[1:] & ~on[:-1])[0] + 1) / sr * 25
    beep = np.array([b for k, b in enumerate(beep) if k == 0 or b - beep[k - 1] > 10])
    n = min(len(flash), len(beep))
    assert n >= 3
    assert np.all(np.abs(beep[:n] - flash[:n]) <= 0.6), (fps, beep[:n] - flash[:n])


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_tool_vote_option_on_a_long_track(tmp_path, rng, monkeypatch):
    """--vote (25 Nov, step 21v): a 14 s video has a 13 s face track, so its 10 s pieces vote. The pieces find the same
    offset as the whole track here, so the answer is unchanged and nothing is forced to review; the report lists the vote."""
    import json, runpy, sys
    import cv2
    import torch
    import autosync.models.syncnet as S
    from autosync.eval.confidence import Calibrator
    from autosync.models.head import MatchOffsetHead
    from conftest import speechlike
    from test_cache_and_training import FakeNet, frames_from_audio
    import autosync.inference.predict as P
    monkeypatch.setattr(S, "FrozenSyncNet", lambda *a, **k: FakeNet())
    real = P.m1_variants

    def m1_untrained_head(model, v, a, *args, **kw):
        out = real(model, v, a, *args, **kw)
        out["fused"] = dict(out["fused"], tau_s=P.syncnet_b_predict(v, a, out["b_dist"])["tau_s"])
        return out
    monkeypatch.setattr(P, "m1_variants", m1_untrained_head)
    sr, tau, f0 = 16000, 3.0, 25
    rec = speechlike(rng, 22.0)
    sf.write(tmp_path / "rec.wav", rec, sr)
    cam = rec[int(tau * sr):int((tau + 14) * sr)]
    sf.write(tmp_path / "cam.wav", cam + 0.003 * rng.standard_normal(len(cam)).astype(np.float32), sr)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=gray:s=64x64:r=25:d=14",
                    "-i", str(tmp_path / "cam.wav"), "-shortest", "-c:v", "libx264", "-c:a", "aac",
                    str(tmp_path / "talk.mp4")], check=True)
    sn = tmp_path / "syncnet"
    sn.mkdir()
    (sn / "run_pipeline.py").write_text(FAKE_PIPELINE)
    crop = np.repeat(np.repeat(frames_from_audio(cam[f0 * 640:]), 2, 1), 2, 2)
    vw = cv2.VideoWriter(str(sn / "crop.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 64))
    for f in crop:
        vw.write(f)
    vw.release()
    (sn / "track.txt").write_text(f"{f0} {len(crop)}")
    torch.manual_seed(0)
    torch.save({"model": MatchOffsetHead().state_dict()}, tmp_path / "best.pt")
    from dataclasses import asdict
    m1 = Calibrator("m1", mean=[0] * 6, std=[1] * 6, w=[5, 0, 0, 0, 0, 0, 0], theta=0.5, theta_match=0.0)
    g = Calibrator("gcc_phat", mean=[0, 0], std=[1, 1], w=[0, 0, 0], theta=0.5)
    (tmp_path / "conf.json").write_text(json.dumps({"m1": asdict(m1), "gcc_phat": asdict(g)}))

    def tool(out, *extra):
        argv = ["autosync_sync.py", "--video", tmp_path / "talk.mp4", "--audio", tmp_path / "rec.wav", "--syncnet", sn,
                "--ckpt", tmp_path / "best.pt", "--conf", tmp_path / "conf.json", "--out", tmp_path / out, "--no-gcc",
                "--no-preview", *extra]
        monkeypatch.setattr(sys, "argv", [str(x) for x in argv])
        runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "autosync_sync.py"), run_name="__main__")
        return json.loads((tmp_path / out / "report.json").read_text())

    plain = tool("plain")
    voted = tool("voted", "--vote")
    assert "window_vote" not in plain
    (v,) = voted["window_vote"]
    assert v["voted"] is True and v["pieces"] >= 2 and v["forced_review"] is False
    assert voted["tracks"][0]["tau_s"] == plain["tracks"][0]["tau_s"]
    assert abs(voted["tracks"][0]["tau_s"] - tau) <= 0.04
