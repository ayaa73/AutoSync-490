"""Training clips from real-life videos (podcasts, TikTok...): ML step 2 for the "wild" data (15 Nov).

GRID is one studio and AVA movies are few and noisy, so the head never saw phone / podcast footage. Each
downloaded video gives several short training clips: SyncNet's own face pipeline finds and tracks every
face (as in the final tool), each track is cut into pieces of --seg-s seconds, and each piece is saved like
an AVA clip (224 x 224 face crop at 25 fps + its own 16 kHz sound). The video's own sound is the "right
answer" (offset 0). Clips where the face is not the voice (a listener, an off-screen speaker) are removed
afterwards by scripts/clip_sync.py, exactly like the movie clips.

Splits are by VIDEO (= by person): --val-share of the videos go to Val, the rest to Train. Never put the
TikTok TEST clips (groups A and B) in here: different people only.

  python scripts/prepare_wild.py --videos /content/drive/MyDrive/autosync/wild_train_in/*.mp4 \
      --syncnet third_party/syncnet_python --out /content/data/wild_proc
"""
import argparse
import csv
import hashlib
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from autosync import constants as C  # noqa: E402

FIELDS = ["source_id", "dataset", "group", "speaker", "session", "split", "crop_path", "audio_path",
          "n_frames", "face_coverage", "status", "licence"]


def video_id(path):
    """Short stable id from the file name (Drive names have spaces, dots, brackets)."""
    stem = re.sub(r"[^A-Za-z0-9]+", "", Path(path).stem)[-12:] or "v"
    return f"{stem}{hashlib.md5(Path(path).name.encode()).hexdigest()[:6]}"


def split_of(vid, val_share):
    """Stable split per video: the same file always lands in the same split."""
    h = int(hashlib.md5(f"wild-split-{vid}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "val" if h < val_share else "train"


def segments(n_frames, seg, min_len):
    """Cut a track of n_frames into pieces of `seg` frames; a last piece shorter than min_len is dropped."""
    out = []
    for s in range(0, n_frames, seg):
        e = min(n_frames, s + seg)
        if e - s >= min_len:
            out.append((s, e))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--syncnet", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seg-s", type=float, default=5.0)
    ap.add_argument("--min-s", type=float, default=3.0)
    ap.add_argument("--max-s", type=float, default=90.0, help="only the first N seconds of each video")
    ap.add_argument("--val-share", type=float, default=0.2)
    ap.add_argument("--split", choices=["auto", "train", "val", "calib", "test"], default="auto",
                    help="auto = by video (val-share); 'test' for a held-out TEST set (18 Nov: Shofo test videos)")
    ap.add_argument("--min-face-size", type=int, default=50)
    ap.add_argument("--prefix", default="", help="NOT applied (18 Nov): ids stay as they are so clips already saved keep their names; "
                    "Shofo rows are recognised by their --licence text")
    ap.add_argument("--licence", default="public clip, (c) owners; not redistributed")
    a = ap.parse_args()
    import cv2
    import soundfile as sf
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from autosync_sync import face_tracks, prepare_video, run, to_wav

    out = Path(a.out)
    (out / "crops").mkdir(parents=True, exist_ok=True)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    pre = out / "preprocessed.csv"
    done = set()
    if pre.exists():
        done = {r["group"] for r in csv.DictReader(open(pre))}
    new = not pre.exists()
    seg, min_len = int(a.seg_s * C.FPS), int(a.min_s * C.FPS)
    with open(pre, "a", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for v in a.videos:
            vid = video_id(v)
            if vid in done:
                continue
            split = split_of(vid, a.val_share) if a.split == "auto" else a.split
            rows = []
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    tmp = Path(tmp)
                    cut = tmp / "cut.mp4"
                    run(["ffmpeg", "-y", "-v", "error", "-i", v, "-t", str(a.max_s), "-map", "0:v:0", "-map", "0:a:0",
                         "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-c:a", "aac", str(cut)])
                    v25 = tmp / "video25.mp4"
                    prepare_video(cut, v25, True)
                    tracks = face_tracks(v25, a.syncnet, tmp / "sn", a.min_face_size)
                    # 18 Nov: the sound SyncNet's own pipeline cut from the same file as the crop frames (like
                    # preprocess_grid.py for GRID), so crop frame i and sample 640*i line up the same way as in training
                    sn_wav = tmp / "sn" / "pyavi" / "clip" / "audio.wav"
                    if not sn_wav.exists():
                        to_wav(v25, sn_wav := tmp / "a.wav")
                    audio, _ = sf.read(sn_wav, dtype="float32")
                    for ti, f0, frames in tracks:
                        n = min(len(frames), len(audio) // C.SAMPLES_PER_FRAME - f0)
                        for s, e in segments(n, seg, min_len):
                            sid = f"wild_{vid}_t{ti}_{f0 + s}"
                            crop = out / "crops" / f"{sid}.avi"
                            vw = cv2.VideoWriter(str(crop), cv2.VideoWriter_fourcc(*"XVID"), C.FPS,
                                                 (C.SYNCNET_CROP, C.SYNCNET_CROP))
                            for fr in frames[s:e]:
                                if fr.shape[:2] != (C.SYNCNET_CROP, C.SYNCNET_CROP):
                                    fr = cv2.resize(fr, (C.SYNCNET_CROP, C.SYNCNET_CROP))
                                vw.write(fr)
                            vw.release()
                            a0 = (f0 + s) * C.SAMPLES_PER_FRAME
                            sf.write(out / "audio" / f"{sid}.wav", audio[a0:a0 + (e - s) * C.SAMPLES_PER_FRAME], C.SR,
                                     subtype="PCM_16")
                            rows.append(dict(source_id=sid, dataset="wild", group=vid, speaker=f"{vid}:t{ti}",
                                             session=str(f0 + s), split=split, crop_path=str(crop),
                                             audio_path=str(out / "audio" / f"{sid}.wav"), n_frames=e - s,
                                             face_coverage=1.0, status="ok", licence=a.licence))
            except Exception as ex:
                print(f"{Path(v).name}: failed ({ex!r})", flush=True)
            w.writerows(rows or [dict(source_id=f"wild_{vid}_none", dataset="wild", group=vid, split=split,
                                      status="no_clips")])
            fo.flush()
            print(f"{Path(v).name} -> {vid} ({split}): {len(rows)} clips", flush=True)
            print(f"VIDEO_DONE {vid}", flush=True)


if __name__ == "__main__":
    main()
