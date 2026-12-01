"""Save a small, Drive-friendly subset of MUSAN and RIRS_NOISES (16 kHz mono WAV).

The full MUSAN archive is about 11 GB, too big to keep on a free Drive. Augmentation only
reads a few hundred files (NoiseBank max_files=300), so we keep that many, cut to
--max-s seconds, and the next Colab session restores them from Drive instead of downloading again.

  python scripts/make_noise_subset.py --musan /content/data/musan --rirs /content/data/RIRS_NOISES \
      --out /content/drive/MyDrive/autosync/raw/noise_small
"""
import argparse
import random
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly


def save_subset(files, out_dir, n, max_s, seed, sr=16000):
    import soundfile as sf
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(files)
    random.Random(seed).shuffle(files)
    done = 0
    for p in files:
        if done >= n:
            break
        try:
            y, s = sf.read(str(p), dtype="float32", always_2d=True, frames=int(max_s * 48000))
        except Exception:
            continue
        y = y.mean(axis=1)
        if s != sr:
            g = np.gcd(s, sr)
            y = resample_poly(y, sr // g, s // g).astype(np.float32)
        y = y[: int(max_s * sr)]
        if len(y) < sr // 10:
            continue
        sf.write(str(out_dir / f"{p.parent.name}_{p.stem}.wav"), y, sr, subtype="PCM_16")
        done += 1
    print(f"{out_dir}: {done} files")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--musan", required=True)
    ap.add_argument("--rirs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--max-s", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out, m = Path(a.out), Path(a.musan)
    save_subset(list((m / "noise").rglob("*.wav")), out / "musan" / "noise", a.n, a.max_s, a.seed)
    save_subset(list((m / "music").rglob("*.wav")), out / "musan" / "music", a.n, a.max_s, a.seed)
    rirs = [p for p in Path(a.rirs).rglob("*.wav") if "pointsource_noises" not in p.parts and "noise" not in p.parent.name.lower()]
    save_subset(rirs, out / "rirs", a.n, 2.0, a.seed)


if __name__ == "__main__":
    main()
