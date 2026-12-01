"""Watchable before / after videos from the TikTok test (17 Nov; step 18d, after 18b). No model, no GPU: only ffmpeg.

For a few clips of a wild_test.py run (step 18b) it writes, per clip, into <run>/videos/<clip>/:
  0_original_with_its_own_sound.mp4             the clip as downloaded (the reference, in sync)
  <case>_1_AUDIO_given_true_<offset>.wav        (18 Nov) the separate audio file we gave the tool, LABELLED with
                                                the true answer (+1.80s, or other_video for a wrong sound)
  <case>_2_BEFORE_<out_of_sync|wrong_sound>.mp4 the clip with that audio, untouched
                                                (shift +1.8 s -> you hear the words 1.8 s late)
  <case>_3_AFTER_tool_found_<offset>_<decision>.mp4  the same audio moved by the tool's answer (its best guess,
                                                also when it asked for a manual review); not written for "no match"
plus videos/INDEX.md: one line per case (true shift, the tool's answer, error in frames, decision, verdict),
so you can watch the cases and see the weaknesses yourself. Third-party faces: for us only, not for the report.

  python scripts/show_cases.py --run {PERSIST}/wild_out/m1_all_seed0 --clips 5 --cases shift+1.8,mismatch
"""
import argparse
import csv
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from autosync import constants as C  # noqa: E402
from autosync_sync import shift_and_mux  # noqa: E402

SAY = {"auto": "synced by itself", "review": "asked for a manual check", "no_match": "said: not the same sound",
       "error": "error"}


def verdict(r):
    if r["case"] == "mismatch":
        return "OK (did not sync a wrong sound)" if r["status"] != "auto" else "WRONG (synced a sound from another video)"
    if r["err"] in ("", None):
        return "no answer"
    good = abs(float(r["err"])) <= C.TOL_PRIMARY_FRAMES
    if r["status"] == "auto":
        return "OK" if good else "WRONG (synced at the wrong place)"
    return ("close, but not sure enough" if good else "off, and it knew it was unsure") if r["status"] == "review" \
        else ("missed (said no match)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="a wild_test.py output folder (wild_out/<TAG>)")
    ap.add_argument("--clips", type=int, default=5)
    ap.add_argument("--cases", default="shift+1.8,mismatch")
    a = ap.parse_args()
    run = Path(a.run)
    res = run / "wild_results.csv"
    if not res.exists():
        sys.exit(f"{res} not found: run 18b first.")
    rows = list(csv.DictReader(open(res)))
    cases = a.cases.split(",")
    clips = sorted({r["video"] for r in rows})[:a.clips]
    out = run / "videos"
    out.mkdir(exist_ok=True)
    lines = ["| clip | case | true shift (s) | tool's answer (s) | error (frames) | the tool | verdict |", "|---" * 7 + "|"]
    for name in clips:
        src = run / name
        dst = out / name
        dst.mkdir(exist_ok=True)
        if not (dst / "0_original_with_its_own_sound.mp4").exists():
            shutil.copy(src / "clip.mp4", dst / "0_original_with_its_own_sound.mp4")
        for case in cases:
            r = next((x for x in rows if x["video"] == name and x["case"] == case), None)
            wav = src / f"{case}.wav"
            if r is None or not wav.exists():
                continue
            truth = f"{float(r['expected_tau']):+.2f}s" if r["expected_tau"] not in ("", None) else "other_video"
            given = dst / f"{case}_1_AUDIO_given_true_{truth}.wav"
            if not given.exists():
                shutil.copy(wav, given)
            before = dst / f"{case}_2_BEFORE_{'wrong_sound' if truth == 'other_video' else 'out_of_sync'}.mp4"
            if not before.exists():
                shift_and_mux(src / "clip.mp4", wav, 0.0, before)
            if r["found_tau"] != "" and r["status"] != "no_match":
                after = dst / f"{case}_3_AFTER_tool_found_{float(r['found_tau']):+.2f}s_{r['status']}.mp4"
                if not after.exists():
                    shift_and_mux(src / "clip.mp4", wav, float(r["found_tau"]), after)
            lines.append(f"| {name[:24]} | {case} | {r['expected_tau'] or 'other video'} | {r['found_tau'] or '-'} | "
                         f"{r['err'] or '-'} | {SAY.get(r['status'], r['status'])} | {verdict(r)} |")
            print(f"{name[:24]:24s} {case:10s} -> {verdict(r)}", flush=True)
    (out / "INDEX.md").write_text(
        "# Before / after videos (TikTok group A)\n\nIn each clip folder: 0_original = the clip with its own sound; "
        "_1_AUDIO_given_true_... = the separate audio we gave the tool, named with the true answer; _2_BEFORE = the "
        "clip with that audio (out of sync on purpose, or a wrong sound); _3_AFTER_tool_found_... = that audio moved "
        "by the tool's answer, named with what the tool found and what it decided. Error: 1 frame = 0.04 s; within "
        "1 frame looks in sync.\n\n" + "\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nvideos: {out}  (open them in Google Drive to watch)")


if __name__ == "__main__":
    main()
