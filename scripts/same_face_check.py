"""Same-person check across splits (19 Nov, step 19y; the outside evaluation: "separate video lists are not enough,
check that the same people do not appear across splits").

Shofo gives no creator names, so two videos of one creator can land in train and in test. This script compares
FACES: one face embedding per video (OpenCV's YuNet face detector + SFace face recognizer, two small ONNX models,
no training, no pip install), then for every val / calib / test video (and any extra videos, e.g. TikTok group A)
the most similar TRAIN video. Cosine >= --threshold (0.363 = OpenCV's recommended SFace threshold) = probably the
same person.

Output:
  <out>.csv                 one row per non-train video: split, best train match, cosine, same_person
  <exclude-out> (optional)  test video ids that look like a train person -> passed to the locked test as --exclude,
                            so the final Shofo test only has people the model never saw
Only crops are read (third-party faces never leave Drive); nothing is trained.

  python scripts/same_face_check.py --pre /content/data/wild_proc/preprocessed.csv --extra-videos wild_in/*.mp4 \
      --models /content/face_models --out eval/same_face --exclude-out manifests/same_face_test_exclude.txt
"""
import argparse
import csv
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

URLS = {"yunet.onnx": "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
                      "face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "sface.onnx": "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
                      "face_recognition_sface/face_recognition_sface_2021dec.onnx"}


def get_models(d):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    for name, url in URLS.items():
        p = d / name
        if not p.exists() or p.stat().st_size < 100_000:          # (a GitHub error page is a few hundred bytes)
            urllib.request.urlretrieve(url, p)
        if p.stat().st_size < 100_000:
            sys.exit(f"download of {name} failed ({url})")
    det = cv2.FaceDetectorYN.create(str(d / "yunet.onnx"), "", (320, 320), 0.6)
    rec = cv2.FaceRecognizerSF.create(str(d / "sface.onnx"), "")
    return det, rec


def frames_at(path, fractions=(0.25, 0.5, 0.75)):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    out = []
    for fr in fractions:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(n * fr)))
        ok, img = cap.read()
        if ok:
            out.append(img)
    cap.release()
    return out


def face_feature(img, det, rec):
    """Embedding of the LARGEST face in the image (None if no face)."""
    h, w = img.shape[:2]
    if max(h, w) < 320:                                            # small crops: upscale so YuNet finds the face
        s = 320 / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)))
        h, w = img.shape[:2]
    det.setInputSize((w, h))
    _, faces = det.detect(img)
    if faces is None or not len(faces):
        return None
    f = max(faces, key=lambda x: x[2] * x[3])
    feat = rec.feature(rec.alignCrop(img, f)).ravel().astype(np.float32)
    return feat / (np.linalg.norm(feat) + 1e-9)


def video_feature(paths, det, rec):
    feats = [x for p in paths for img in frames_at(p) for x in [face_feature(img, det, rec)] if x is not None]
    if not feats:
        return None
    m = np.mean(feats, 0)
    return m / (np.linalg.norm(m) + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre", nargs="+", required=True, help="preprocessed.csv of the real-life clips (wild_proc)")
    ap.add_argument("--extra-videos", nargs="*", default=[], help="e.g. the TikTok group A clips (compared with train)")
    ap.add_argument("--models", required=True, help="folder for the two ONNX models (downloaded once)")
    ap.add_argument("--out", required=True, help="output prefix (writes <out>.csv)")
    ap.add_argument("--exclude-out", help="write the test video ids that look like a train person here")
    ap.add_argument("--threshold", type=float, default=0.363)
    ap.add_argument("--clips-per-video", type=int, default=3)
    a = ap.parse_args()
    from autosync.data.rows import read_pre

    det, rec = get_models(a.models)
    by = defaultdict(list)                                         # (split, video) -> crop files
    for r in read_pre(a.pre):
        if r.get("status") == "ok" and r.get("crop_path"):
            by[(r["split"], r["group"])].append(r["crop_path"])
    feats = {}
    for k, (key, crops) in enumerate(sorted(by.items())):
        f = video_feature(sorted(crops)[:a.clips_per_video], det, rec)
        if f is not None:
            feats[key] = f
        if k % 50 == 0:
            print(f"faces: {k} / {len(by)} videos", flush=True)
    for v in a.extra_videos:
        f = video_feature([v], det, rec)
        if f is not None:
            feats[("extra", Path(v).stem)] = f
    no_face = len(by) + len(a.extra_videos) - len(feats)
    train = [(k, f) for k, f in feats.items() if k[0] == "train"]
    if not train:
        sys.exit("no train videos with a face found")
    T = np.stack([f for _, f in train])
    rows, flagged_test = [], []
    for k, f in sorted(feats.items()):
        if k[0] == "train":
            continue
        sims = T @ f
        j = int(np.argmax(sims))
        same = bool(sims[j] >= a.threshold)
        rows.append({"split": k[0], "video": k[1], "best_train_video": train[j][0][1],
                     "cosine": round(float(sims[j]), 3), "same_person": int(same)})
        if same and k[0] == "test":
            flagged_test.append(k[1])
    out = Path(a.out).with_suffix(".csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(rows[0]) if rows else ["split"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nvideos with a face: {len(feats)} (no face found: {no_face}); train videos: {len(train)}")
    print(f"{'split':8s} {'videos':>7s} {'look like a TRAIN person':>25s}")
    for s in ("val", "calib", "test", "extra"):
        rr = [r for r in rows if r["split"] == s]
        if rr:
            n = sum(r["same_person"] for r in rr)
            print(f"{s:8s} {len(rr):7d} {n:12d} ({100 * n / len(rr):.0f} %)")
    if a.exclude_out:
        Path(a.exclude_out).write_text("# 19y same-face check: test videos whose face matches a train video\n"
                                       + "".join(f"{v}\n" for v in flagged_test))
        print(f"wrote {len(flagged_test)} test video id(s) to {a.exclude_out}")
    print("details:", out)


if __name__ == "__main__":
    main()
