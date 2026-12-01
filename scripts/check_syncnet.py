"""Day-1/day-8 check: our frozen-SyncNet wrapper reproduces the syncnet_python demo.

The README's reference on data/example.avi is: AV offset 3, min dist ~5.35, confidence ~10.02.
In our sign convention the same result is delta = -3 (see models/syncnet.py).

  python scripts/check_syncnet.py --syncnet third_party/syncnet_python
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from autosync.models.syncnet import FrozenSyncNet, syncnet_demo_offset  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--syncnet", required=True)
    ap.add_argument("--video", default=None, help="default: <syncnet>/data/example.avi")
    ap.add_argument("--weights", help="fine-tuned SyncNet (M2) best.pt; default: the pretrained syncnet_v2.model")
    a = ap.parse_args()
    import cv2
    import soundfile as sf
    video = a.video or str(Path(a.syncnet) / "data" / "example.avi")
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "a.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-ac", "1", "-vn", "-acodec", "pcm_s16le",
                        "-ar", "16000", str(wav)], check=True)
        audio, _ = sf.read(wav, dtype="int16")
    cap = cv2.VideoCapture(video)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    frames = np.stack(frames)
    n = min(len(frames), len(audio) // 640)
    net = FrozenSyncNet(a.syncnet, a.weights)
    v = net.embed_video(frames[:n])
    e = net.embed_audio(audio[: n * 640])
    m = min(len(v), len(e))
    delta, conf = syncnet_demo_offset(v[:m], e[:m], vshift=15)
    print(f"windows: video {len(v)}, audio {len(e)}")
    print(f"delta (ours) = {delta}  -> SyncNet AV offset = {-delta}   confidence = {conf:.2f}")
    print("expected: AV offset 3 (delta -3), confidence about 10")
    sys.exit(0 if delta == -3 else 1)


if __name__ == "__main__":
    main()
