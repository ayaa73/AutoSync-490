"""(28 Nov, v2 the same evening) The demo arrangement the professor asked for (23 Nov list): 2 clean, 2 medium, 2 hard cases,
once for each way the tool is used:

  CAM  the video keeps its OWN SOUND (the camera sound) and comes with a separate audio file (the recorder)
       -> the tool can use the sound-to-sound route (GCC-PHAT) and the face model
  VID  the video is SILENT and comes with a separate audio file -> only the face model can decide

Two videos that each have their own sound (TikTok mode, no own recordings): --clip-a (one person) and --clip-b (e.g. two
people). For each clip, mode and difficulty level (C0 clean, C1 medium, C2 hard) the script makes

  * the video: the clip's picture damaged like the level. The picture is shrunk and enlarged back to its own size (the
        evaluation does the same to the face: less detail, same frame size, so the face tracker still finds the face),
        C0 as it is (re-encoded at CRF 18), C1 shrunk to x0.5 + CRF 28, C2 shrunk to x0.25 + CRF 35;
        CAM: with the clip's own sound damaged by the level (room echo, noise at the level's SNR, gain, MP3 at C2);
        VID: without sound;
  * the separate AUDIO FILE: the clip's own voice, put through the evaluation's recorder chain (VID: the level's damage;
        CAM: only the mild recorder chain), then moved by a KNOWN amount (default +0.6 / -0.8 / +1.0 s for C0 / C1 / C2;
        the second clip gets the opposite signs).

and runs the tool on each case. One reference run per clip (clean picture, clean own sound, shift 0) measures the clip's
OWN lip-sync skew, because a downloaded TikTok is rarely perfectly in sync: for answers of the face model the error is
shown with that skew removed ("relative"); the sound-to-sound route gives the shift between the two sound files, which does
not depend on the lips, so its error is "raw".

Verdict per case (a person looking at the demo reads it like this):
  PASS    the tool synced it by itself and the offset is within the window of error (default 2 frames = 80 ms)
  SAFE    the tool did not sync by itself (review): a person is asked, and the table says whether its best guess was right
  MISSED  the tool called a correct audio "no match" (safe, but not helpful)
  FAIL    the tool synced by itself and the offset is outside the window: the only really bad outcome

Limits, said in the report: the picture damage is applied to the whole frame (the evaluation damages a 224 x 224 face
crop) and the "hidden mouth" damage of C2 is not applied; the audio comes from the same recording as the clip, so it is easier
than a real second device; two clips are a demonstration, not a measurement.

    python scripts/demo_levels.py --clip-a talk.mp4 --clip-b group.mp4 --syncnet third_party/syncnet_python \\
        --ckpt best.pt --conf confidence.json --out demo_levels_out [--musan .../musan --rirs .../rirs]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from autosync import constants as C  # noqa: E402
from autosync.augment import audio as A  # noqa: E402
from autosync.data.conditions import build_audio_condition  # noqa: E402
from autosync.media import run  # noqa: E402
import demo_six_cases as D  # noqa: E402
from wild_test import shift_audio  # noqa: E402

LEVELS = ("C0", "C1", "C2")
PLAIN = {"C0": "clean", "C1": "medium", "C2": "hard"}
MODE_TEXT = {"CAM": "video with its own sound + separate audio", "VID": "silent video + separate audio"}
PICTURE = {"C0": (1.0, 18), "C1": (0.5, 28), "C2": (0.25, 35)}       # (shrink factor, H.264 CRF)


def video_size(path):
    p = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", str(path)])
    w, h = (int(x) for x in p.stdout.strip().split(",")[:2])
    return w, h


def damaged_video(src, dst, level, camera_wav=None):
    """The picture of `src` damaged like the level, same frame size. With `camera_wav`: that sound is the video's own sound."""
    k, crf = PICTURE[level]
    w, h = video_size(src)
    ew, eh = w // 2 * 2, h // 2 * 2                                    # H.264 needs even sizes
    vf = [f"scale={ew}:{eh}"] if k >= 1.0 else [f"scale={max(2, int(w * k) // 2 * 2)}:{max(2, int(h * k) // 2 * 2)}", f"scale={ew}:{eh}"]
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src)]
    if camera_wav is not None:
        cmd += ["-i", str(camera_wav), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "128k", "-shortest"]
    else:
        cmd += ["-map", "0:v:0", "-an"]
    run(cmd + ["-vf", ",".join(vf), "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p", str(dst)])
    return dst


def describe(p):
    bits = [f"echo {p['rt60']:.1f} s at {p['dist']:.1f} m", f"{p['noise']}, SNR {p['snr']:+.0f} dB"]
    if p.get("mp3_kbps"):
        bits.append(f"MP3 {p['mp3_kbps']} kbps")
    return ", ".join(bits)


def make_audio(own_wav, level, mode, tau_s, seed, bank, rec_dst, cam_dst):
    """Writes the separate audio file (the recorder, moved by tau_s seconds) and, in CAM mode, the damaged camera sound.
    Returns the plain-words description of the level's audio damage."""
    import soundfile as sf
    x, sr = sf.read(str(own_wav), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    rng = np.random.default_rng(seed)
    cam, rec, params = build_audio_condition(x.astype(np.float32), mode, level, rng, bank)
    sf.write(str(rec_dst), shift_audio(np.asarray(rec, dtype="float32"), sr, tau_s), sr)
    if cam is not None:
        sf.write(str(cam_dst), np.asarray(cam, dtype="float32"), sr)
    return describe(params["camera"] if mode == "CAM" else params["recorder"])


def judge(found, status, err_frames, tol_frames):
    """(verdict, note). err_frames: the error in frames (None if no answer)."""
    near = err_frames is not None and abs(err_frames) <= tol_frames + 1e-6
    if status == "auto":
        return ("PASS", "synced by itself, right within the window") if near else ("FAIL", "synced by itself but outside the window")
    if status == "review":
        if found is None:
            return "SAFE", "a person is asked (no usable guess)"
        return "SAFE", "a person is asked; the best guess was " + ("right" if near else "off")
    if status == "no_match":
        return "MISSED", "called no match although the audio is right"
    return "FAIL", "the tool stopped"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-a", required=True, help="a video WITH its own sound (one person talking)")
    ap.add_argument("--clip-b", required=True, help="another video with its own sound (e.g. two people)")
    ap.add_argument("--syncnet", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--conf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--musan", help="MUSAN folder (noise sounds); left out: synthetic noise")
    ap.add_argument("--rirs", help="RIRS_NOISES folder; left out: synthetic room echoes")
    ap.add_argument("--modes", default="CAM,VID", help="CAM = video with its own sound, VID = silent video")
    ap.add_argument("--shifts", default="0.6,-0.8,1.0", help="the known offsets of C0,C1,C2 for clip A (clip B gets the opposite signs), seconds")
    ap.add_argument("--max-seconds", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tol-frames", type=int, default=2, help="window of error in 40 ms frames (2 = 80 ms)")
    ap.add_argument("--enhance", default="none")
    ap.add_argument("--tool", default=str(D.TOOL), help=argparse.SUPPRESS)      # tests use a fake tool
    a = ap.parse_args()
    shifts = [float(s) for s in a.shifts.split(",")]
    assert len(shifts) == 3, "--shifts needs three numbers (C0,C1,C2)"
    modes = [m.strip().upper() for m in a.modes.split(",") if m.strip()]
    assert modes and all(m in MODE_TEXT for m in modes), "--modes: CAM, VID or CAM,VID"
    out = Path(a.out)
    inp = out / "inputs"
    inp.mkdir(parents=True, exist_ok=True)
    bank = A.NoiseBank.from_dirs(a.musan, a.rirs) if (a.musan or a.rirs) else A.NoiseBank()

    rows, reports = [], {}
    for ci, (cname, src) in enumerate((("A", a.clip_a), ("B", a.clip_b))):
        clip = D.cut(src, inp / f"clip_{cname}{Path(src).suffix.lower() or '.mp4'}", a.max_seconds)
        own = inp / f"clip_{cname}_own.wav"
        run(["ffmpeg", "-y", "-v", "error", "-i", str(clip), "-vn", "-ac", "1", "-ar", str(C.SR), str(own)])
        sign = 1.0 if ci == 0 else -1.0
        # the clip's own skew: clean picture + clean own sound, shift 0
        ref = D.run_tool(a, f"ref_clip_{cname}", D.silent_copy(clip, inp / f"clip_{cname}_silent.mp4"), own, out)
        # the skew counts only when the tool was sure about it (auto); a doubtful reference would move every error
        skew = ref.get("offset_s") if ref.get("status") == "auto" and "error" not in ref else None
        reports[f"ref_{cname}"] = ref
        for mi, mode in enumerate(modes):
            for li, level in enumerate(LEVELS):
                tau = sign * shifts[li]
                tag = f"clip_{cname}_{mode}_{level}"
                aud = inp / f"{tag}_audio_shift{tau:+.1f}s.wav"
                cam = inp / f"{tag}_camera_sound.wav"
                damage = make_audio(own, level, mode, tau, a.seed + 100 * mi + 10 * ci + li, bank, aud, cam)
                vid = damaged_video(clip, inp / f"{tag}.mp4", level, camera_wav=cam if mode == "CAM" else None)
                name = f"{mode}_{PLAIN[level]}_{level}_clip_{cname}"
                t0 = time.time()
                r = D.run_tool(a, name, vid, aud, out)
                reports[name] = r
                ok = "error" not in r
                found = r.get("offset_s") if ok else None
                status = r.get("status") if ok else "error"
                by_sound = ok and "GCC" in str(r.get("method", ""))          # sound-to-sound: does not depend on the lips
                err_raw = None if found is None else (found - tau) / C.FRAME_S
                err_rel = None if (found is None or skew is None) else (found - skew - tau) / C.FRAME_S
                basis = "relative" if (skew is not None and not by_sound) else "raw"
                verdict, note = judge(found, status, err_rel if basis == "relative" else err_raw, a.tol_frames)
                rows.append({"mode": mode, "level": level, "difficulty": PLAIN[level], "clip": cname, "true_shift_s": tau,
                             "damage": damage, "picture_damage": f"shrunk x{PICTURE[level][0]}, CRF {PICTURE[level][1]}",
                             "status": status, "method": r.get("method") if ok else None, "answer_s": found,
                             "clip_own_skew_s": skew,
                             "error_frames_raw": None if err_raw is None else round(err_raw, 2),
                             "error_frames_relative": None if err_rel is None else round(err_rel, 2), "error_basis": basis,
                             "confidence": r.get("confidence") if ok else None, "verdict": verdict, "note": note,
                             "seconds": round(time.time() - t0, 1)})

    counts = {v: sum(r["verdict"] == v for r in rows) for v in ("PASS", "SAFE", "MISSED", "FAIL")}
    (out / "demo_levels.json").write_text(json.dumps({"window_frames": a.tol_frames, "rows": rows, "counts": counts,
                                                      "reports": reports}, indent=2, default=float))
    f = lambda x, d=2: "-" if x is None else f"{x:+.{d}f}"
    md = [f"Window of error: {a.tol_frames} frames = {a.tol_frames * 40} ms. Error basis: 'relative' = with the clip's own lip-sync skew "
          "removed (face answers; the skew is measured on the clean clip), 'raw' = against the known shift (sound-to-sound answers, or skew not measured).\n"]
    for mode in modes:
        md += [f"### {mode}: {MODE_TEXT[mode]}\n",
               "| difficulty | clip | audio damage | picture damage | true shift (s) | answer | decided by | offset (s) | error (frames) | basis | confidence | verdict |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in (x for x in rows if x["mode"] == mode):
            conf = "-" if r["confidence"] is None else f"{r['confidence']:.2f}"
            err = r["error_frames_relative"] if r["error_basis"] == "relative" else r["error_frames_raw"]
            md.append(f"| {r['difficulty']} ({r['level']}) | {r['clip']} | {r['damage']} | {r['picture_damage']} | {f(r['true_shift_s'], 1)} | "
                      f"{r['status']} | {r['method'] or '-'} | {f(r['answer_s'], 3)} | {f(err, 1)} | {r['error_basis']} | {conf} | **{r['verdict']}** |")
        md.append("")
    md += [f"- {r['mode']} {r['difficulty']} clip {r['clip']}: {r['note']}" for r in rows]
    md.append(f"\nPASS {counts['PASS']}, SAFE {counts['SAFE']}, MISSED {counts['MISSED']}, FAIL {counts['FAIL']} (of {len(rows)}). "
              "FAIL is the only really bad outcome: the tool synced by itself and was wrong.")
    (out / "demo_levels.md").write_text("\n".join(md) + "\n")
    print("\n" + "\n".join(md))


if __name__ == "__main__":
    main()
