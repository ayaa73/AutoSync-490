"""Preprocess GRID (plan v6, section 03 'Preprocessing'; day 2 pilot, day 4 full).

For each clip in sources.csv (dataset grid, or crema-d with --dataset crema-d):
 1. ffprobe validation (video stream, >= 2 s); bad files are logged with a reason
 2. syncnet_python run_pipeline.py: 25 fps CFR, S3FD detection, tracking, 224x224 crops.
    GRID clips are 3 s (75 frames), shorter than run_pipeline's default min_track of
    100 frames, so we pass --min_track 50 and a smaller --min_face_size.
 3. the longest face track is kept; face coverage = track frames / clip frames
 4. 16 kHz mono audio is cut to exactly the track's frames: samples [640*f0, 640*(f1+1)),
    so crop frame i and audio sample 640*i start at the same time
Writes crops/<source_id>.avi, audio/<source_id>.wav and preprocessed.csv with
coverage, and a report of skip reasons.

  python scripts/preprocess_grid.py --sources data/manifests/sources.csv \
      --syncnet third_party/syncnet_python --out /content/data/grid_proc --speakers s1,s2 --limit 10
"""
import argparse
import csv
import json
import pickle
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from autosync import constants as C  # noqa: E402


def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,r_frame_rate:format=duration",
                        "-of", "json", path], capture_output=True, text=True)
    if r.returncode:
        return None, "ffprobe_failed"
    info = json.loads(r.stdout)
    types = [s.get("codec_type") for s in info.get("streams", [])]
    if "video" not in types:
        return None, "no_video_stream"
    if "audio" not in types:
        return None, "no_audio_stream"
    dur = float(info.get("format", {}).get("duration", 0) or 0)
    if dur < C.MIN_DURATION_S:
        return None, "shorter_than_2s"
    return info, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", required=True)
    ap.add_argument("--syncnet", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--speakers", default="", help="comma list; empty = all")
    ap.add_argument("--limit", type=int, default=0, help="clips per speaker (0 = all); plan fallback is 300")
    ap.add_argument("--min-face-size", type=int, default=40)
    ap.add_argument("--dataset", default="grid", help="grid, or crema-d (same steps; CREMA-D is test only)")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "crops").mkdir(parents=True, exist_ok=True)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    with open(a.sources) as f:
        rows = [r for r in csv.DictReader(f) if r["dataset"] == a.dataset]
    if a.speakers:
        keep = set(a.speakers.split(","))
        rows = [r for r in rows if r["speaker"] in keep]
    if a.limit:
        per, sel = Counter(), []
        for r in rows:
            if per[r["speaker"]] < a.limit:
                per[r["speaker"]] += 1
                sel.append(r)
        rows = sel
    import soundfile as sf
    done_path = out / "preprocessed.csv"
    done = set()
    if done_path.exists():
        with open(done_path) as f:
            # only finished clips are skipped; a file that was missing last time is tried again
            done = {r["source_id"] for r in csv.DictReader(f) if r.get("status") == "ok"}
    reasons = Counter()
    fields = list(dict.fromkeys(list(rows[0].keys()) + ["crop_path", "audio_path", "n_frames", "face_coverage", "status"])) if rows else []
    new = not done_path.exists()
    with open(done_path, "a", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        for k, r in enumerate(rows):
            sid = r["source_id"]
            if sid in done:
                continue
            info, why = probe(r["video_path"])
            if why:
                reasons[why] += 1
                w.writerow({**r, "status": why}); continue
            with tempfile.TemporaryDirectory() as tmp:
                cmd = [sys.executable, "run_pipeline.py", "--videofile", str(Path(r["video_path"]).resolve()),
                       "--reference", "clip", "--data_dir", tmp, "--min_track", "50",
                       "--min_face_size", str(a.min_face_size)]
                p = subprocess.run(cmd, cwd=a.syncnet, capture_output=True, text=True)
                tp = Path(tmp) / "pywork" / "clip" / "tracks.pckl"
                if p.returncode or not tp.exists():
                    reasons["pipeline_failed"] += 1
                    w.writerow({**r, "status": "pipeline_failed"}); continue
                with open(tp, "rb") as f:
                    tracks = pickle.load(f)
                if not tracks:
                    reasons["no_face_track"] += 1
                    w.writerow({**r, "status": "no_face_track"}); continue
                best = max(range(len(tracks)), key=lambda i: len(tracks[i]["track"]["frame"]))
                fr = np.asarray(tracks[best]["track"]["frame"])
                f0, f1 = int(fr[0]), int(fr[-1])
                audio, sr = sf.read(Path(tmp) / "pyavi" / "clip" / "audio.wav", dtype="float32")
                n_total = len(list((Path(tmp) / "pyframes" / "clip").glob("*.jpg"))) if (Path(tmp) / "pyframes" / "clip").exists() else int(round(len(audio) / 640))
                seg = audio[f0 * C.SAMPLES_PER_FRAME:(f1 + 1) * C.SAMPLES_PER_FRAME]
                crop_src = Path(tmp) / "pycrop" / "clip" / f"{best:05d}.avi"
                crop_dst = out / "crops" / f"{sid}.avi"
                shutil.copy(crop_src, crop_dst)
                wav_dst = out / "audio" / f"{sid}.wav"
                sf.write(wav_dst, seg, C.SR, subtype="PCM_16")
                cov = (f1 - f0 + 1) / max(1, n_total)
                reasons["ok"] += 1
                w.writerow({**r, "crop_path": str(crop_dst), "audio_path": str(wav_dst), "n_frames": f1 - f0 + 1,
                            "face_coverage": round(cov, 4), "status": "ok"})
            if k % 50 == 0:
                print(k, dict(reasons), flush=True)
    print("preprocessing report:", dict(reasons))
    (out / "preprocess_report.json").write_text(json.dumps(dict(reasons), indent=2))


if __name__ == "__main__":
    main()
