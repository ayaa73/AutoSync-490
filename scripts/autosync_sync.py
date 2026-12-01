"""AutoSync, the final tool: one video + one separate audio file in, a decision out (plan v6, section 05).

Output (printed, and saved as <out>/report.json):
  match yes / no / unsure, the offset (seconds), a calibrated confidence, the method that decided,
  and either a synced video (<out>/synced.mp4, status "auto") or a manual-review flag.
  (19 Nov) Also two videos to WATCH: <out>/1_BEFORE_video_with_the_audio_file_as_given.mp4 (audio file simply laid
  under the video) and <out>/2_AFTER_tool_moved_audio_<offset>_<synced|best_guess_NEEDS_REVIEW>.mp4 (not for no match).

Steps:
 1. the video is converted to 25 fps; the camera's own sound (if any) and the audio file go to 16 kHz mono
 2. SyncNet's face pipeline finds and tracks EVERY face (several people, faces entering and leaving)
 3. each face track is scored on its own by the face model M1 (frozen SyncNet + trained head, full-file
    search), then calibrated (confidence, match probability) with the Calib-fitted calibrator
 4. if the camera has sound, GCC-PHAT compares it with the audio file, with its own calibrated confidence
 5. tool.decide() routes: audio-to-audio when confident, else the best matching face; disagreements
    between faces or between face and camera sound go to review; no face and no sound -> review
 6. status auto: the audio file is shifted by the offset and muxed with the original video

  python scripts/autosync_sync.py --video talk.mp4 --audio recorder.wav \
      --syncnet third_party/syncnet_python --ckpt {PERSIST}/checkpoints/m1_grid_seed0/best.pt \
      --conf {PERSIST}/eval/confidence_m1_grid_seed0.json --out /content/autosync_out
"""
import argparse
import json
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from autosync import constants as C  # noqa: E402
from autosync.media import run, shift_and_mux  # noqa: E402,F401  (also imported from here by other scripts)
from autosync.tool import GccResult, TrackResult, decide  # noqa: E402


def has_audio(path):
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
                        "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    return bool(p.stdout.strip())


def to_wav(src, dst):
    run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", str(C.SR), str(dst)])


def prepare_video(src, dst, with_audio):
    """25 fps CFR copy with a sound track (silence if the video has none: SyncNet's pipeline needs one).

    18 Nov fix: the fps FILTER (-vf fps=25), not the output option -r 25. With -r 25 a 30 / 29.97 / 60 fps video
    (phones, TikTok) got 2 extra copies of its first frame, so every later frame came 2 frames (80 ms) too late
    for its sound. Found because 98 % of the Shofo clips were clear but at -3 frames (19w); test_tool checks it."""
    if with_audio:
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-map", "0:v:0", "-map", "0:a:0"]
    else:
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-f", "lavfi", "-i", f"anullsrc=r={C.SR}:cl=mono",
               "-map", "0:v:0", "-map", "1:a:0", "-shortest"]
    run(cmd + ["-vf", f"fps={C.FPS}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
               "-c:a", "aac", str(dst)])


def read_frames(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return np.stack(frames) if frames else np.zeros((0, 224, 224, 3), np.uint8)


def face_tracks(video25, syncnet_dir, work, min_face_size):
    """Every face track: (track index, first frame, crop frames). Uses SyncNet's own pipeline."""
    run([sys.executable, "run_pipeline.py", "--videofile", str(Path(video25).resolve()), "--reference", "clip",
         "--data_dir", str(work), "--min_track", str(C.MIN_OVERLAP_FRAMES), "--min_face_size", str(min_face_size)],
        cwd=syncnet_dir)
    tp = Path(work) / "pywork" / "clip" / "tracks.pckl"
    if not tp.exists():
        return []
    with open(tp, "rb") as f:
        tracks = pickle.load(f)
    out = []
    for i, tr in enumerate(tracks):
        crop = Path(work) / "pycrop" / "clip" / f"{i:05d}.avi"
        if crop.exists():
            out.append((i, int(np.asarray(tr["track"]["frame"])[0]), read_frames(crop)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--audio", required=True, help="the separate audio file (any format ffmpeg reads)")
    ap.add_argument("--syncnet", required=True)
    ap.add_argument("--ckpt", required=True, help="trained head (best.pt)")
    ap.add_argument("--conf", required=True, help="calibrator json from scripts/fit_confidence.py (Calib)")
    ap.add_argument("--weights", help="fine-tuned SyncNet (M2); default: pretrained")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-face-size", type=int, default=40, help="smallest face (pixels) the tracker keeps")
    ap.add_argument("--no-gcc", action="store_true", help="ignore the camera's sound (test the face model alone)")
    ap.add_argument("--no-preview", action="store_true",
                    help="do not write the 1_BEFORE / 2_AFTER videos (the BEFORE puts the audio file under the video as given)")
    ap.add_argument("--enhance", default="none",
                    help="(21 Nov) clean the audio file before SyncNet embeds it: none | dfn | metricgan | wpe | wpe+dfn | "
                         "wpe+metricgan (use the same one the model was tested or trained with)")
    ap.add_argument("--vote", action="store_true",
                    help="(25 Nov, step 21v) window voting on tracks of 12 s or more: repeat the search on 10 s pieces; when the "
                         "normal answer disagrees with the vote, report the vote's offset and send the result to review")
    a = ap.parse_args()

    import soundfile as sf
    import torch
    from autosync.baselines.gcc_phat import gcc_phat_tau
    from autosync.data.cache import vad_per_window
    from autosync.eval.confidence import Calibrator, load_face_calibrator
    from autosync.inference.predict import m1_variants, syncnet_b_predict
    from autosync.models.head import MatchOffsetHead, head_from_checkpoint, load_head
    from autosync.models.syncnet import FrozenSyncNet

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cals = json.loads(Path(a.conf).read_text())
    cal_m1 = Calibrator(**cals["m1"])                 # (24 Nov) replaced below by the per-mode one when the file has it
    cal_g = Calibrator(**cals["gcc_phat"]) if "gcc_phat" in cals else None
    bias_s = float(cals.get("offset_bias_s", 0.0))   # (22 Nov) offset bias correction, fitted on real-life Calib
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cam_sound = has_audio(a.video)
        v25 = tmp / "video25.mp4"
        print("1/5 converting the video to 25 fps and the audio to 16 kHz", flush=True)
        prepare_video(a.video, v25, cam_sound)
        to_wav(a.audio, tmp / "rec.wav")
        rec, _ = sf.read(tmp / "rec.wav", dtype="float32")
        cam = None
        if cam_sound:
            to_wav(a.video, tmp / "cam.wav")
            cam, _ = sf.read(tmp / "cam.wav", dtype="float32")
            if np.sqrt(np.mean(cam ** 2)) < 1e-4:     # a silent sound track is no camera sound
                cam = None
        if "m1_by_mode" in cals:                      # (24 Nov, 20m) thresholds of the input mode: CAM = own sound, VID = silent
            cal_m1 = load_face_calibrator(cals, "CAM" if cam is not None else "VID")
            print(f"    face-model thresholds for mode {'CAM' if cam is not None else 'VID'}", flush=True)
        n_total = len(read_frames(v25))
        if len(rec) / C.SR < C.MIN_OVERLAP_S or n_total < C.MIN_OVERLAP_FRAMES:
            sys.exit("the video and the audio file must each be at least 2 s long")

        print("2/5 finding and tracking every face", flush=True)
        tracks = face_tracks(v25, a.syncnet, tmp / "sn", a.min_face_size)
        print(f"    {len(tracks)} face track(s)", flush=True)

        print("3/5 scoring each face against the audio file (face model M1)", flush=True)
        net = FrozenSyncNet(a.syncnet, a.weights, device=device)
        if a.enhance != "none":                 # (21 Nov) only the face model sees cleaned audio; GCC keeps the original
            from autosync.augment.enhance import wrap as enhance_wrap
            net = enhance_wrap(net, a.enhance, rec[: 20 * C.SR], device)
        model = load_head(a.ckpt, device)              # (24 Nov) also small heads; (25 Nov) a.pt,b.pt = ensemble
        model.eval()
        e = net.embed_audio(rec)
        vad = vad_per_window(rec, len(e))
        results = []
        votes = []
        for i, f0, frames in tracks:
            v = net.embed_video(frames)
            if len(v) < C.MIN_OVERLAP_FRAMES:
                continue
            mv = m1_variants(model, v, e, None, vad, device=device)
            p = mv["fused"]
            b = syncnet_b_predict(v, e, mv["b_dist"])
            row = {"m1_match_p": p["match_p"], "m1_offset_p": p["offset_p"], "m1_margin": p["margin"],
                   "video_s": len(frames) / C.FPS, "face_cov": 1.0, "b_conf": b["conf"],   # a track always shows its face
                   "m1_tau_s": p["tau_s"], "b_tau_s": b["tau_s"]}     # (23 Nov) for the agreement features (20h)
            conf = float(cal_m1.confidence([row])[0])
            mp = float(cal_m1.match_probability([row])[0])
            tau_track, force_review = float(p["tau_s"]), False
            if a.vote:                                    # (25 Nov) pieces vote; a disagreement is never automatic
                from autosync.inference import vote as V
                vt = V.vote_offset(lambda vp, aa: m1_variants(model, vp, aa, None, vad, device=device)["fused"], v, e)
                tau_track, force_review = V.combine(tau_track, vt)
                votes.append({"track": i, "voted": vt is not None, "forced_review": force_review,
                              **({} if vt is None else {"vote_tau_s": round(vt["tau_s"], 4), "pieces": vt["n_pieces"],
                                                        "support": vt["support"], "normal_tau_s": round(float(p["tau_s"]), 4)})})
                if force_review:
                    print(f"    track {i}: the vote ({vt['tau_s']:+.3f} s, {vt['support']} of {vt['n_pieces']} pieces) disagrees "
                          f"with the normal answer ({float(p['tau_s']):+.3f} s): vote reported, review needed", flush=True)
            results.append(TrackResult(track=i, first_frame=f0, n_frames=len(frames),
                                       tau_s=round(tau_track - f0 * C.FRAME_S + bias_s, 4), confidence=round(conf, 4),
                                       match_p=round(mp, 4), auto=conf >= cal_m1.theta and not force_review,
                                       match=mp >= cal_m1.theta_match,
                                       no_match=mp < (cal_m1.theta_match if cal_m1.theta_nomatch is None
                                                      else cal_m1.theta_nomatch)))
            print(f"    track {i}: frames {f0}-{f0 + len(frames) - 1}, offset {results[-1].tau_s:+.3f} s, "
                  f"match {mp:.2f}, confidence {conf:.2f}", flush=True)

        print("4/5 comparing the camera's own sound with the audio file (GCC-PHAT)", flush=True)
        gres = None
        if cam is not None and not a.no_gcc and cal_g is not None:
            g_tau, psr = gcc_phat_tau(cam, rec, video_s=len(cam) / C.SR)
            grow = {"g_psr": psr, "video_s": len(cam) / C.SR, "m1_match_p": 0.5, "m1_offset_p": 0.5, "m1_margin": 0.0}
            gconf = float(cal_g.confidence([grow])[0])      # (the m1 fields are unused by the gcc_phat features)
            gres = GccResult(round(float(g_tau), 4), round(float(psr), 3), round(gconf, 4), gconf >= cal_g.theta)
            print(f"    offset {g_tau:+.3f} s, confidence {gconf:.2f}", flush=True)
        else:
            print("    no camera sound" if cam is None else "    skipped", flush=True)

        print("5/5 deciding", flush=True)
        d = decide(results, gres)
        rep = d.to_dict()
        if a.vote:
            rep["window_vote"] = votes
        rep.update(video=str(a.video), audio=str(a.audio), camera_sound=cam is not None, sound_cleaner=a.enhance, offset_bias_s=bias_s,
                   window_ms=cal_m1.tol_frames * C.FRAME_MS,        # (28 Nov) the window of error the confidence refers to
                   thresholds={"face_auto": cal_m1.theta, "face_match": cal_m1.theta_match, "face_nomatch": cal_m1.theta_nomatch,
                               "gcc_auto": cal_g.theta if cal_g else None})
        if d.status == "auto":
            dst = out / "synced.mp4"
            shift_and_mux(a.video, tmp / "rec.wav", d.offset_s, dst)
            rep["synced_video"] = str(dst)
        if not a.no_preview:
            # (19 Nov, rabab: "I need to see the before and the after") watchable pair, also for a manual review
            for old_ in list(out.glob("1_BEFORE_*.mp4")) + list(out.glob("2_AFTER_*.mp4")):
                old_.unlink()
            before = out / "1_BEFORE_video_with_the_audio_file_as_given.mp4"
            shift_and_mux(a.video, tmp / "rec.wav", 0.0, before)
            rep["before_video"] = str(before)
            if d.offset_s is not None and d.status != "no_match":
                label = "synced" if d.status == "auto" else "best_guess_NEEDS_REVIEW"
                after = out / f"2_AFTER_tool_moved_audio_{d.offset_s:+.3f}s_{label}.mp4"
                shift_and_mux(a.video, tmp / "rec.wav", d.offset_s, after)
                rep["after_video"] = str(after)
        (out / "report.json").write_text(json.dumps(rep, indent=2, default=float))

    print("\n===== AutoSync =====")
    print("match      :", d.match)
    print("offset     :", "-" if d.offset_s is None else f"{d.offset_s:+.3f} s (audio-file time under the first video frame)")
    print("confidence :", f"{d.confidence:.2f}")
    print("decided by :", d.method)
    print("result     :", {"auto": f"synced video written: {out / 'synced.mp4'}",
                           "review": "MANUAL REVIEW needed", "no_match": "no match: this audio does not belong to this video"}[d.status])
    print("why        :", d.reason)
    print("report     :", out / "report.json")


if __name__ == "__main__":
    main()
