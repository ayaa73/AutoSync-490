"""In-the-wild test of the final tool on videos we did not record (e.g. podcast clips).

We do not know the true offset of a downloaded clip, so we make it ourselves: the clip's own sound is
taken out, shifted by known amounts (e.g. -1.0, 0, +0.6, +1.8 s) and given back to the tool as a
"separate audio file". The camera sound is ignored (--no-gcc), so only the FACE model is tested.
One more case gives each clip the sound of a DIFFERENT clip: the right answer is no match (or review).

Two errors are reported per case, in frames (40 ms):
  err      = found - expected (assumes the downloaded clip itself is perfectly in sync)
  err_rel  = (found - found at shift 0) - expected  (cancels any skew the clip already had)

    python scripts/wild_test.py --videos a.mp4 b.mp4 --syncnet third_party/syncnet_python \
        --ckpt best.pt --conf confidence.json --out wild_out
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from autosync import constants as C  # noqa: E402


def shift_audio(x, sr, tau_s):
    """Audio file whose time under the first video frame is tau_s (AutoSync's sign convention).
    tau > 0: tau seconds of silence before the sound; tau < 0: the first |tau| seconds are cut."""
    n = int(round(abs(tau_s) * sr))
    if tau_s >= 0:
        return np.concatenate([np.zeros(n, dtype=x.dtype), x])
    return x[n:]


def summarize(rows):
    """Share of shifted cases within +-1 frame (raw and relative) and how the mismatched cases were routed."""
    sh = [r for r in rows if r["case"] != "mismatch" and r["found_tau"] != ""]
    mm = [r for r in rows if r["case"] == "mismatch"]
    within = lambda key, tol=1: sum(abs(float(r[key])) <= tol for r in sh if r[key] != "")
    n_rel = sum(r["err_rel"] != "" for r in sh)
    return {"shifted_cases": len(sh),
            "within_1f": within("err") / len(sh) if sh else None,
            "within_1f_rel": within("err_rel") / n_rel if n_rel else None,
            "within_2f": within("err", 2) / len(sh) if sh else None,                  # (28 Nov) the 80 ms window
            "within_2f_rel": within("err_rel", 2) / n_rel if n_rel else None,
            "auto": sum(r["status"] == "auto" for r in sh) / len(sh) if sh else None,
            "mismatch_cases": len(mm),
            "mismatch_not_auto": sum(r["status"] != "auto" for r in mm) / len(mm) if mm else None,
            "mismatch_no_match": sum(r["status"] == "no_match" for r in mm) / len(mm) if mm else None}


def file_key(path, n=1 << 20):
    """Size + hash of the first MB: the same clip uploaded twice gets the same key."""
    import hashlib
    p = Path(path)
    with open(p, "rb") as f:
        return p.stat().st_size, hashlib.md5(f.read(n)).hexdigest()


def ff(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(p.stderr[-1500:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--syncnet", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--conf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--enhance", default="none", choices=["none", "dfn", "metricgan", "wpe", "wpe+dfn", "wpe+metricgan"],
                    help="(22 Nov) clean the sound SyncNet embeds with DeepFilterNet 3 (pretrained, frozen); passed to the tool")
    ap.add_argument("--vote", action="store_true", help="(25 Nov, step 21v) the tool's window voting (inference/vote.py)")
    ap.add_argument("--shifts", default="-1.0,0,0.6,1.8", help="known offsets in seconds (0 must be included)")
    ap.add_argument("--max-seconds", type=float, default=30, help="only the first N seconds of each clip are used")
    a = ap.parse_args()
    import soundfile as sf

    shifts = [float(s) for s in a.shifts.split(",")]
    if 0.0 not in shifts:
        sys.exit("--shifts must include 0")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tool = Path(__file__).with_name("autosync_sync.py")

    clips, seen, used = [], {}, set()
    for v in a.videos:
        # (21 Nov) the same clip uploaded twice (Drive allows two files with one name) gave one folder for both,
        # so the "mismatch" case got the clip's OWN sound: identical files are now used once, names made unique
        key = file_key(v)
        if key in seen:
            print(f"skipped {Path(v).name}: the same file as {seen[key]}")
            continue
        seen[key] = Path(v).name
        name = Path(v).stem.replace(" ", "_")[:60]
        base, k2 = name, 2
        while name in used:
            name, k2 = f"{base}_v{k2}", k2 + 1
        used.add(name)
        d = out / name
        d.mkdir(exist_ok=True)
        cut = d / "clip.mp4"
        if not cut.exists():
            ff(["ffmpeg", "-y", "-v", "error", "-i", v, "-t", str(a.max_seconds), "-map", "0:v:0", "-map", "0:a:0",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-c:a", "aac", str(cut)])
            ff(["ffmpeg", "-y", "-v", "error", "-i", str(cut), "-vn", "-ac", "1", "-ar", str(C.SR), str(d / "own.wav")])
        clips.append((name, d))

    done = {}
    res_path = out / "wild_results.csv"
    if res_path.exists():                             # continue after a Colab stop
        for r in csv.DictReader(open(res_path)):
            if r["status"] != "error":                  # failed cases are tried again
                done[(r["video"], r["case"])] = r
    fields = ["video", "case", "expected_tau", "found_tau", "err", "err_rel", "match", "status", "confidence", "method",
              "partner"]
    names = {n for n, _ in clips}
    for key in [k for k in done if k[0] not in names]:      # rows of clips no longer in the list
        del done[key]

    for k, (name, d) in enumerate(clips):
        own, sr = sf.read(d / "own.wav", dtype="float32")
        cases = [(f"shift{s:+.1f}", s, own) for s in shifts]
        partner = clips[(k + 1) % len(clips)][0] if len(clips) > 1 else ""
        if partner:                                   # the sound of the next clip: must NOT match
            other, _ = sf.read(clips[(k + 1) % len(clips)][1] / "own.wav", dtype="float32")
            cases.append(("mismatch", None, other))
        for case, s, src in cases:
            prev = done.get((name, case))
            if prev is not None and (case != "mismatch" or prev.get("partner") == partner):
                continue                              # (a mismatch row from another partner is made again)
            wav = d / f"{case}.wav"
            sf.write(wav, shift_audio(src, sr, s) if s is not None else src, sr)
            rd = d / case
            print(f"== {name} {case}", flush=True)
            p = subprocess.run([sys.executable, str(tool), "--video", str(d / "clip.mp4"), "--audio", str(wav),
                                "--syncnet", a.syncnet, "--ckpt", a.ckpt, "--conf", a.conf, "--out", str(rd), "--no-gcc", "--no-preview"]
                               + (["--enhance", a.enhance] if a.enhance != "none" else []) + (["--vote"] if a.vote else []),
                               capture_output=True, text=True)
            rep = json.loads((rd / "report.json").read_text()) if (rd / "report.json").exists() else None
            if rep is None:
                print("   failed:", p.stderr[-500:], flush=True)
            found = rep.get("offset_s") if rep else None
            # without a confident answer the tool still gives its best guess in the reason; use the best track
            if found is None and rep and rep.get("tracks"):
                found = max(rep["tracks"], key=lambda t: t["confidence"])["tau_s"]
            r = {"video": name, "case": case, "expected_tau": "" if s is None else s,
                 "found_tau": "" if found is None else round(found, 4),
                 "err": "" if (s is None or found is None) else round((found - s) / C.FRAME_S, 2), "err_rel": "",
                 "match": rep["match"] if rep else "error", "status": rep["status"] if rep else "error",
                 "confidence": round(rep["confidence"], 3) if rep else "", "method": rep["method"] if rep else "",
                 "partner": partner if case == "mismatch" else ""}
            done[(name, case)] = r
            with open(res_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(done.values())
            print(f"   expected {r['expected_tau']}  found {r['found_tau']}  ({r['status']}, conf {r['confidence']})", flush=True)

    rows = list(done.values())
    for name, _ in clips:                             # error relative to the clip's own shift-0 answer
        zero = done.get((name, "shift+0.0"))
        z = float(zero["found_tau"]) if zero and zero["found_tau"] != "" else None
        for r in rows:
            if r["video"] == name and r["case"] != "mismatch" and r["found_tau"] != "" and z is not None:
                r["err_rel"] = round((float(r["found_tau"]) - z - float(r["expected_tau"])) / C.FRAME_S, 2)
    with open(res_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    s = summarize(rows)
    (out / "wild_summary.json").write_text(json.dumps(s, indent=2))
    print("\n===== in-the-wild test =====")
    for r in rows:
        print(f"{r['video'][:28]:28s} {r['case']:10s} expected {str(r['expected_tau']):>5s}  found {str(r['found_tau']):>8s}  "
              f"err {str(r['err']):>6s} f  err_rel {str(r['err_rel']):>6s} f  {r['status']}")
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
