"""Lever 1: AVA-ActiveSpeaker films, one at a time (plan v6, section 03). CHECKPOINT FIRST.

The checkpoint passed: the 3-film pilot's contact sheet and sync check were fine and the professor
approved AVA (29 Oct), so all films are prepared with this script.

Per film:
 1. download the film (the videos stay under their owners' copyright: never commit them,
    never put frames in the public repo, delete the film after cropping)
 2. cut the annotated 15 minutes (900-1800 s) and convert to 25 fps CFR + 16 kHz mono
 3. read the labels, interpolate each face track's boxes to 25 fps
 4. keep SPEAKING_AUDIBLE runs of at least --min-run-s (2 s: the plan's minimum input; runs
    split by a pause of at most 0.5 s on the same tracked face are joined) and crop them with the SyncNet geometry (data/crops.py)
 5. write crops/<id>.avi, audio/<id>.wav and append to preprocessed.csv
    (dataset ava, group = film, speaker = film:entity, split from ava_splits.csv)

  python scripts/prepare_ava.py --films FILM1,FILM2,FILM3 --labels /content/ava/labels \
      --splits data/manifests/ava_splits.csv --out /content/data/ava_proc

Label rows (no header): video_id, timestamp, x1, y1, x2, y2 (normalised), label, entity_id.
Labels: https://s3.amazonaws.com/ava-dataset/annotations/ava_activespeaker_{train,val}_v1.0.tar.bz2
(the val archive unpacks into a folder named ava_activespeaker_test_v1.0).
File list for download names: https://s3.amazonaws.com/ava-dataset/annotations/ava_file_names_trainval_v2.1.txt
(two films of our splits are missing from it but exist as .mkv; they are found by trying extensions).

The film is read once, frame by frame: every speaking run is planned from the labels first, and each
frame is cropped into the runs that cover it, so memory holds 224x224 crops, never full frames.
A film that was finished before (its id in preprocessed.csv) is skipped, so the step can resume.
"""
import argparse
import csv
import subprocess
import sys
import tempfile
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from autosync import constants as C  # noqa: E402
from autosync.augment.video import frame_sync_option  # noqa: E402
from autosync.data.crops import crop_frame, interpolate_boxes, smooth_boxes  # noqa: E402

FILE_LIST = "https://s3.amazonaws.com/ava-dataset/annotations/ava_file_names_trainval_v2.1.txt"
VIDEO_URL = "https://s3.amazonaws.com/ava-dataset/trainval/{}"
T0, T1 = 900.0, 1800.0
# The v1.0 label files say SPEAKING_AUDIBLE (checked 31 Oct on the real files); the AVA paper and site write
# SPEAKING_AND_AUDIBLE. Both spellings are read as the same label.
LABEL_ALIASES = {"SPEAKING_AND_AUDIBLE": "SPEAKING_AUDIBLE", "SPEAKING_BUT_NOT_AUDIBLE": "SPEAKING_NOT_AUDIBLE"}


def runs(times, labels, min_len_s, max_gap_s=0.2, max_pause_s=0.0):
    """Contiguous SPEAKING_AUDIBLE runs [(t_start, t_end)] of one face track. Runs separated by a
    pause of at most max_pause_s (other labels, same face still tracked) are joined: a speaker's
    short breath pause keeps the face and its silence in sync, and makes longer clips."""
    out, start, prev = [], None, None
    for t, l in zip(times, labels):
        if l == "SPEAKING_AUDIBLE" and start is None:
            start = t
        elif l == "SPEAKING_AUDIBLE" and prev is not None and t - prev > max_gap_s:
            out.append((start, prev)); start = t
        elif l != "SPEAKING_AUDIBLE" and start is not None:
            out.append((start, prev)); start = None
        if l == "SPEAKING_AUDIBLE":
            prev = t
    if start is not None:
        out.append((start, prev))
    ts = np.asarray(times, float)

    def tracked(t0, t1):                                  # the face has a box all the way from t0 to t1
        seg = ts[(ts >= t0) & (ts <= t1)]
        return len(seg) > 1 and np.diff(seg).max() <= max_gap_s

    joined = []
    for a, b in out:
        if joined and a - joined[-1][1] <= max_pause_s and tracked(joined[-1][1], a):
            joined[-1] = (joined[-1][0], b)
        else:
            joined.append((a, b))
    return [(a, b) for a, b in joined if b - a >= min_len_s]


def video_name(film, names):
    """Download name of a film: from AVA's file list, else the first extension that exists on S3."""
    if film in names:
        return names[film]
    for ext in ("mkv", "mp4", "webm"):
        req = urllib.request.Request(VIDEO_URL.format(f"{film}.{ext}"), method="HEAD")
        try:
            with urllib.request.urlopen(req, timeout=30):
                return f"{film}.{ext}"
        except Exception:
            continue
    return None


def plan_runs(lab, W, H, n_frames, min_run_s, max_clip_s, min_face_px, why, max_pause_s=0.5):
    """Speaking runs of every face track as dicts with frame range and smoothed crop boxes."""
    plans = []
    for ent, items in lab.items():
        items.sort()
        ts = np.array([t for t, _, _ in items])
        for (s, e) in runs(ts, [l for _, _, l in items], min_run_s, max_pause_s=max_pause_s):
            e = min(e, s + max_clip_s)
            f0, f1 = int(np.ceil((s - T0) * C.FPS)), int(np.floor((e - T0) * C.FPS))
            if f1 - f0 + 1 < int(C.MIN_DURATION_S * C.FPS) or f0 < 0 or f1 >= n_frames:
                why["outside_cut"] += 1; continue
            sel = (ts >= s - 0.5) & (ts <= e + 0.5)
            boxes = np.array([b for (_, b, _), k in zip(items, sel) if k]) * [W, H, W, H]
            bx = interpolate_boxes(ts[sel], boxes, T0 + np.arange(f0, f1 + 1) / C.FPS)
            if np.median(bx[:, 3] - bx[:, 1]) < min_face_px:
                why["face_too_small"] += 1; continue
            plans.append(dict(ent=ent, f0=f0, f1=f1, sxy=smooth_boxes(bx), crops=[]))
    return plans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--films", required=True)
    ap.add_argument("--labels", required=True, help="folder(s) with <film>-activespeaker.csv files (searched recursively)")
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-run-s", type=float, default=2.0, help="the recorder is padded with context, so 2 s clips keep 2 s of overlap")
    ap.add_argument("--max-pause-s", type=float, default=0.5, help="join speaking runs across pauses this short")
    ap.add_argument("--max-clip-s", type=float, default=10.0)
    ap.add_argument("--min-face-px", type=float, default=50, help="median face box height after scaling to --height")
    ap.add_argument("--height", type=int, default=720, help="films taller than this are scaled down first (speed)")
    ap.add_argument("--extra-train", action="store_true",
                    help="more training data (11 Nov): films marked 'unused' are cropped as train. Only for films from "
                         "AVA's own train labels (the notebook picks them); val, calib and test films never change")
    a = ap.parse_args()
    import cv2
    import soundfile as sf
    out = Path(a.out)
    (out / "crops").mkdir(parents=True, exist_ok=True)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    with open(a.splits) as f:
        split_of = {r["unit"]: r["split"] for r in csv.DictReader(f)}
    names = {}
    for line in urllib.request.urlopen(FILE_LIST).read().decode().split():
        names[line.rsplit(".", 1)[0]] = line
    label_files = {p.name.split("-activespeaker")[0]: p for p in Path(a.labels).rglob("*-activespeaker.csv")}
    pre = out / "preprocessed.csv"
    fields = ["source_id", "dataset", "group", "speaker", "session", "split", "crop_path", "audio_path",
              "n_frames", "face_coverage", "status", "licence"]
    done = set()
    if pre.exists():
        with open(pre) as f:
            done = {r["group"] for r in csv.DictReader(f)}
    new = not pre.exists()
    with open(pre, "a", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=fields)
        if new:
            w.writeheader()
        for film in a.films.split(","):
            split = split_of.get(film, "unused")
            if split == "unused" and a.extra_train:
                split = "train"                     # an unused film can only ever become train: no leakage into val/calib/test
            if split == "unused":
                print(f"{film}: not in any split, skipped"); continue
            if film in done:
                print(f"{film}: already done, skipped"); continue
            if film not in label_files:
                print(f"{film}: no label file found under {a.labels}, skipped"); continue
            name = video_name(film, names)
            if name is None:
                print(f"{film}: video not found on the AVA server, skipped"); continue
            lab = defaultdict(list)
            with open(label_files[film]) as f:
                for r in csv.reader(f):
                    lab[r[7]].append((float(r[1]), [float(v) for v in r[2:6]], LABEL_ALIASES.get(r[6], r[6])))
            why = Counter()
            with tempfile.TemporaryDirectory() as tmp:
                raw = Path(tmp) / name
                print("downloading", film, flush=True)
                urllib.request.urlretrieve(VIDEO_URL.format(name), raw)
                cut = Path(tmp) / "cut.mp4"
                print("cutting minutes 15-30 to 25 fps", flush=True)
                subprocess.run(["ffmpeg", "-v", "error", "-ss", str(T0), "-i", str(raw), "-t", str(T1 - T0),
                                "-vf", f"scale=-2:'min({a.height},ih)'", "-r", "25", frame_sync_option(), "cfr",
                                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-an", str(cut)], check=True)
                wav = Path(tmp) / "cut.wav"
                subprocess.run(["ffmpeg", "-v", "error", "-ss", str(T0), "-i", str(raw), "-t", str(T1 - T0),
                                "-vn", "-ac", "1", "-ar", str(C.SR), str(wav)], check=True)
                raw.unlink()                                  # don't keep the film
                audio, _ = sf.read(wav, dtype="float32")
                cap = cv2.VideoCapture(str(cut))
                W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                n_frames = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), len(audio) // C.SAMPLES_PER_FRAME)
                plans = plan_runs(lab, W, H, n_frames, a.min_run_s, a.max_clip_s, a.min_face_px, why, a.max_pause_s)
                by_start = defaultdict(list)
                for p in plans:
                    by_start[p["f0"]].append(p)
                active, rows, i = [], [], 0
                while plans:
                    ok, fr = cap.read()
                    if not ok:
                        break
                    active += by_start.pop(i, [])
                    for p in active:
                        k = i - p["f0"]
                        s_, x_, y_ = p["sxy"]
                        p["crops"].append(crop_frame(fr, s_[k], x_[k], y_[k]))
                    for p in [p for p in active if p["f1"] == i]:
                        active.remove(p)
                        sid = f"ava_{film}_{p['ent'].replace(':', '-')}_{p['f0']}"
                        vw = cv2.VideoWriter(str(out / "crops" / f"{sid}.avi"), cv2.VideoWriter_fourcc(*"XVID"),
                                             C.FPS, (C.SYNCNET_CROP, C.SYNCNET_CROP))
                        for c in p["crops"]:
                            vw.write(c)
                        vw.release()
                        p["crops"] = None
                        sf.write(out / "audio" / f"{sid}.wav",
                                 audio[p["f0"] * C.SAMPLES_PER_FRAME:(p["f1"] + 1) * C.SAMPLES_PER_FRAME], C.SR,
                                 subtype="PCM_16")
                        rows.append(dict(source_id=sid, dataset="ava", group=film, speaker=f"{film}:{p['ent']}",
                                        session=str(p["f0"]), split=split, crop_path=str(out / "crops" / f"{sid}.avi"),
                                        audio_path=str(out / "audio" / f"{sid}.wav"), n_frames=p["f1"] - p["f0"] + 1,
                                        face_coverage=1.0, status="ok", licence="labels CC BY 4.0; video (c) owners"))
                    i += 1
                    if not active and not by_start:
                        break
                cap.release()
                # rows are written only when the whole film is done, so a stopped film is redone on resume
                w.writerows(rows or [dict(source_id=f"ava_{film}_none", dataset="ava", group=film, split=split,
                                          status="no_clips")])
                fo.flush()
                print(f"{film} ({split}): {len(rows)} speaking clips; skipped runs: {dict(why)}", flush=True)


if __name__ == "__main__":
    main()
