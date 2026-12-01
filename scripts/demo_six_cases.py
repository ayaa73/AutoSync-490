"""The 6 cases the final tool must handle (professor, 20 Nov), built from 2 videos and run end to end.

Two ways to give the material (docs/SIX_CASES.md):
 A. TikTok mode (21 Nov, the team's choice: no own recordings). Only two videos, each WITH its own sound:
      --talk   one person talking            --group   two or more people, one talking at a time
    The "separately recorded audio file" is made from each video's own sound: it is moved by a known amount
    (--talk-shift 0.8 s, --group-shift 0.5 s: "the second recorder started earlier") and made to sound like a
    different microphone (band limits, a little room echo, background hiss). So every true offset is EXACT.
    Limitation, said in the report: it is the same recording as the camera sound, so case 1 (sound-to-sound) is
    easier than with a real second device.
 B. Own recordings: --talk-audio / --group-audio = a second device's recording of the same moment. The truth then
    comes from GCC-PHAT between the two real recordings (case 1, and a reference run "4ref" for the group video).

  case                         video given to the tool          audio file given                     expected answer
  1 own sound + audio          talk video WITH its sound        talk audio                           auto, sound-to-sound (GCC-PHAT)
  2 silent video + audio       talk video, sound removed        talk audio                           lips: offset = truth
  3 wrong audio                talk video WITH its sound        the GROUP audio                      no match
  4 several people             group video, sound removed       group audio                          the talking face: offset = truth
  5a audio later               talk video, sound removed        talk audio + 1.0 s silence before it truth + 1.0 s
  5b audio earlier             talk video, sound removed        talk audio, first 0.6 s cut          truth - 0.6 s
  6 no face and no sound       no-face video, sound removed     talk audio                           review ("cannot judge")

A case passes when the answer is the expected one and, where an offset is expected, it is within the window of
error: 2 frames = 80 ms (the professor's window from 28 Nov; --tol-frames 1 gives the old, stricter 40 ms).
Output: <out>/six_cases.md + six_cases.json + every case's BEFORE / AFTER videos in <out>/<case>/ (the web page's
"Saved results" tab shows them).

    python scripts/demo_six_cases.py --talk tiktok_one_person.mp4 --group tiktok_podcast.mp4 \
        --syncnet third_party/syncnet_python --ckpt best.pt --conf confidence.json --out six_cases_out
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from autosync import constants as C  # noqa: E402
from autosync.media import run  # noqa: E402

TOOL = Path(__file__).resolve().parent / "autosync_sync.py"
SHIFT_LATER, SHIFT_EARLIER = 1.0, 0.6
TOL_S = 2 * C.FRAME_S + 1e-6                  # window of error, set by --tol-frames (default 2 frames = 80 ms)


def duration(path) -> float:
    p = run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)])
    return float(p.stdout.strip())


def silent_copy(src, dst):
    try:
        run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-map", "0:v:0", "-c:v", "copy", "-an", str(dst)])
    except RuntimeError:
        run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-map", "0:v:0", "-c:v", "libx264", "-preset",
             "veryfast", "-crf", "18", "-an", str(dst)])
    return dst


def shifted_audio(src, dst, extra_s):
    """extra_s > 0: that much silence before the audio (the voice comes LATER than the lips);
    extra_s < 0: its first |extra_s| seconds are cut (the voice comes EARLIER). Offset changes by +extra_s."""
    af = (f"adelay={int(round(extra_s * 1000))}:all=1" if extra_s > 0
          else f"atrim=start={-extra_s:.4f},asetpts=PTS-STARTPTS")
    run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", str(C.SR), "-af", af, str(dst)])
    return dst


def cut(src, dst, seconds):
    """The first `seconds` of a video with its sound (long TikToks make 8 tool runs slow)."""
    try:
        run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-t", f"{seconds:.2f}", "-map", "0:v:0", "-map", "0:a:0?",
             "-c", "copy", str(dst)])
    except RuntimeError:
        run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-t", f"{seconds:.2f}", "-map", "0:v:0", "-map", "0:a:0?",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-c:a", "aac", str(dst)])
    return dst


def second_mic(video, dst, shift_s, seed_hiss=0.004):
    """The video's own sound as if a second device had recorded it: moved by shift_s (offset = +shift_s: the
    recorder started shift_s seconds before the video), band-limited (another microphone), a little room echo and a
    quiet background hiss."""
    mic = "highpass=f=120,lowpass=f=7000,aecho=0.8:0.5:25:0.2,volume=0.9"
    fc = (f"[0:a]aresample={C.SR},aformat=channel_layouts=mono,{mic},adelay={int(round(shift_s * 1000))}:all=1[s];"
          f"anoisesrc=c=pink:r={C.SR}:a={seed_hiss}:seed=7[n];[s][n]amix=inputs=2:duration=first:normalize=0[o]")
    run(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-filter_complex", fc, "-map", "[o]", "-ac", "1",
         "-ar", str(C.SR), str(dst)])
    return dst


def no_face_video(dst, seconds):
    """A plain moving-noise picture with no face and no sound (used when no --no-face video is given)."""
    run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"color=c=0x6f7b86:size=640x360:rate=25:duration={seconds:.2f}",
         "-vf", "noise=alls=25:allf=t", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", str(dst)])
    return dst


def run_tool(a, name, video, audio, out, extra=()):
    o = out / name
    cmd = [sys.executable, str(a.tool), "--video", str(video), "--audio", str(audio), "--syncnet", a.syncnet,
           "--ckpt", a.ckpt, "--conf", a.conf, "--out", str(o), *extra]
    if a.enhance != "none":
        cmd += ["--enhance", a.enhance]
    t0 = time.time()
    print(f"\n=== case {name} ===", flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True)
    sec = round(time.time() - t0, 1)
    rep = o / "report.json"
    if p.returncode or not rep.is_file():
        print(p.stdout[-1500:], p.stderr[-1500:])
        return {"error": (p.stderr or p.stdout).strip().splitlines()[-1:] or ["tool failed"], "seconds": sec}
    r = json.loads(rep.read_text())
    r["seconds"] = sec
    print(f"    {r['status']}  offset {r['offset_s']}  confidence {r['confidence']:.2f}  by {r['method']}  ({sec} s)")
    return r


def judge(case, r, ref):
    """(passed, note). ref = the expected offset in s, or None when no offset is expected."""
    if "error" in r:
        return False, "the tool stopped: " + " ".join(r["error"])
    st, off, m = r["status"], r.get("offset_s"), r.get("method", "")
    err = None if (ref is None or off is None) else off - ref
    near = err is not None and abs(err) <= TOL_S
    ef = "" if err is None else f"error {err / C.FRAME_S:+.1f} frames"
    if case == "1":                       # with a known truth (TikTok mode) the offset must also be right
        ok = st == "auto" and m.startswith("audio-to-audio") and (ref is None or near)
        return ok, f"{st} by {m}" + (f", {ef}" if ef else "")
    if case == "3":
        return st == "no_match", st + ("" if st == "no_match" else " (safe: not synced automatically)"
                                       if st == "review" else " (WRONG: it synced a wrong audio)")
    if case == "6":
        return st == "review" and off is None, f"{st}, {r.get('reason', '')}"
    if case == "4":
        n = len(r.get("tracks") or [])
        return near and st != "no_match" and n >= 2, f"{st}, {n} faces found, chose {m}, {ef}"
    return near and st != "no_match", f"{st} by {m}, {ef}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--talk", required=True, help="one person talking, WITH its own sound")
    ap.add_argument("--talk-audio", help="a second device's recording of the talk (own recordings); "
                                         "left out: made from the video's own sound (TikTok mode)")
    ap.add_argument("--group", required=True, help="two or more people, one talking at a time")
    ap.add_argument("--group-audio", help="as --talk-audio, for the group video")
    ap.add_argument("--talk-shift", type=float, default=0.8, help="TikTok mode: known offset of the talk audio (s)")
    ap.add_argument("--group-shift", type=float, default=0.5, help="TikTok mode: known offset of the group audio (s)")
    ap.add_argument("--max-seconds", type=float, default=60.0, help="use only the first part of each video")
    ap.add_argument("--no-face", help="a video with no face (optional)")
    ap.add_argument("--syncnet", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--conf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--enhance", default="none", choices=["none", "dfn", "metricgan", "wpe", "wpe+dfn", "wpe+metricgan"],
                    help="(22 Nov) clean the sound SyncNet embeds with DeepFilterNet 3 (pretrained, frozen); passed to the tool")
    ap.add_argument("--tool", default=str(TOOL), help=argparse.SUPPRESS)      # tests use a fake tool
    ap.add_argument("--tol-frames", type=int, default=2,
                    help="window of error in 40 ms frames that counts as right (28 Nov: 2 = 80 ms; 1 = the old 40 ms)")
    a = ap.parse_args()
    global TOL_S
    TOL_S = a.tol_frames * C.FRAME_S + 1e-6
    out = Path(a.out)
    inp = out / "inputs"
    inp.mkdir(parents=True, exist_ok=True)

    talk = cut(a.talk, inp / f"talk{Path(a.talk).suffix.lower() or '.mp4'}", a.max_seconds)
    group = cut(a.group, inp / f"group{Path(a.group).suffix.lower() or '.mp4'}", a.max_seconds)
    tiktok = not (a.talk_audio and a.group_audio)
    if tiktok:
        talk_audio = second_mic(talk, inp / f"talk_audio_second_mic_offset_{a.talk_shift:+.1f}s.wav", a.talk_shift)
        group_audio = second_mic(group, inp / f"group_audio_second_mic_offset_{a.group_shift:+.1f}s.wav", a.group_shift)
    else:
        talk_audio, group_audio = a.talk_audio, a.group_audio
    talk_silent = silent_copy(talk, inp / "talk_silent.mp4")
    group_silent = silent_copy(group, inp / "group_silent.mp4")
    later = shifted_audio(talk_audio, inp / f"talk_audio_voice_later_by_{SHIFT_LATER:.1f}s.wav", SHIFT_LATER)
    earlier = shifted_audio(talk_audio, inp / f"talk_audio_voice_earlier_by_{SHIFT_EARLIER:.1f}s.wav", -SHIFT_EARLIER)
    nf = silent_copy(a.no_face, inp / "no_face_silent.mp4") if a.no_face else \
        no_face_video(inp / "no_face_silent.mp4", min(20.0, duration(talk_audio)))

    R = {}
    R["1"] = run_tool(a, "1_own_sound_plus_audio", talk, talk_audio, out)
    if not tiktok:
        R["4ref"] = run_tool(a, "4ref_group_with_its_sound", group, group_audio, out)
    R["2"] = run_tool(a, "2_silent_video_plus_audio", talk_silent, talk_audio, out)
    R["3"] = run_tool(a, "3_wrong_audio", talk, group_audio, out)
    R["4"] = run_tool(a, "4_several_people", group_silent, group_audio, out)
    R["5a"] = run_tool(a, "5a_audio_later", talk_silent, later, out)
    R["5b"] = run_tool(a, "5b_audio_earlier", talk_silent, earlier, out)
    R["6"] = run_tool(a, "6_no_face_no_sound", nf, talk_audio, out)

    if tiktok:                                    # made by us: exact
        t1, tg = a.talk_shift, a.group_shift
    else:                                         # two real recordings: GCC-PHAT between them
        t1 = R["1"].get("offset_s") if R["1"].get("method", "").startswith("audio-to-audio") else None
        tg = R["4ref"].get("offset_s") if R["4ref"].get("method", "").startswith("audio-to-audio") else None
        if t1 is None:
            print("\nWARNING: case 1 did not give a sound-to-sound offset, so cases 2 and 5 have no reference. "
                  "Check that the phone video has its own sound and that both devices recorded the same talk.")
    ref = {"1": t1 if tiktok else None, "2": t1, "3": None, "4": tg, "5a": None if t1 is None else t1 + SHIFT_LATER,
           "5b": None if t1 is None else t1 - SHIFT_EARLIER, "6": None}
    names = {"1": "video with its own sound + audio", "2": "silent video + audio (lips)", "3": "wrong audio",
             "4": "several people", "5a": f"audio later (+{SHIFT_LATER} s)", "5b": f"audio earlier (-{SHIFT_EARLIER} s)",
             "6": "no face and no sound"}
    expect = {"1": "auto, sound-to-sound", "2": "offset = the truth (lips)", "3": "no match",
              "4": "the talking face, offset = the truth", "5a": f"offset = truth + {SHIFT_LATER} s",
              "5b": f"offset = truth - {SHIFT_EARLIER} s", "6": "review, cannot judge"}
    rows = []
    for k in names:
        needs_ref = k in ("2", "4", "5a", "5b")          # case 1 in TikTok mode also checks its offset
        ok, note = (False, "no reference offset (see the warning)") if needs_ref and ref[k] is None \
            else judge(k[0], R[k], ref[k])
        r = R[k]
        rows.append({"case": k, "name": names[k], "expected": expect[k], "status": r.get("status"),
                     "offset_s": r.get("offset_s"), "reference_s": None if ref[k] is None else round(ref[k], 3),
                     "confidence": r.get("confidence"), "method": r.get("method"), "passed": ok, "note": note,
                     "seconds": r.get("seconds")})
    mode = ("TikTok mode: the audio files were made from each video's own sound, moved by a known amount "
            f"(talk {a.talk_shift:+.2f} s, group {a.group_shift:+.2f} s) and changed to sound like a second microphone"
            if tiktok else "own recordings: the truth comes from sound-to-sound alignment of the two real recordings")
    (out / "six_cases.json").write_text(json.dumps({"mode": mode, "rows": rows, "reports": R}, indent=2, default=float))
    md = ["| case | input | expected | answer | offset (s) | reference (s) | confidence | pass |",
          "|---|---|---|---|---|---|---|---|"]
    f = lambda x, d=3: "-" if x is None else f"{x:+.{d}f}"
    for r in rows:
        conf = "-" if r["confidence"] is None else f"{r['confidence']:.2f}"
        md.append(f"| {r['case']} | {r['name']} | {r['expected']} | {r['status']} | {f(r['offset_s'])} | "
                  f"{f(r['reference_s'])} | {conf} | {'PASS' if r['passed'] else 'FAIL'} |")
    md.append("")
    md += [f"- case {r['case']}: {r['note']}" for r in rows]
    md.append(f"\nPassed {sum(r['passed'] for r in rows)} of {len(rows)}. Each case's BEFORE / AFTER videos are in its folder.")
    md.append(f"\nMode: {mode}.")
    (out / "six_cases.md").write_text("\n".join(md) + "\n")
    print("\n" + "\n".join(md))


if __name__ == "__main__":
    main()
