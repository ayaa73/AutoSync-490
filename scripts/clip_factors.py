"""Automatic factors for the fairness audit (25 Nov, Responsible ML): measured by the computer, nobody labels anything.

For every clip (or every video / speaker, see --by) in a preprocessed.csv it measures, from the face crops and the audio:
  brightness   mean grey level of the face crop (0-255): dark vs well lit faces
  sharpness    variance of the Laplacian of the face crop: blurry (low resolution, motion, compression) vs sharp
  loudness     RMS level of the speech track (dBFS)
  noise_floor  level of the quietest 10 % of 20 ms frames (dBFS): how noisy the pauses are
  duration     clip length in seconds
  coverage     share of frames where a face was found (the crops' face_coverage)
  padding      (28 Nov) share of the 224 x 224 face crop that is grey fill: syncnet's run_pipeline cuts the crop from the
               frame padded with grey 110, so a face close to the frame border gets grey bands inside the crop
  blackbars    (28 Nov) share of the face crop that is black bands along its edges: black boxes that are part of the video
               itself (a vertical video shown in a wide frame), when the face crop reaches into them
Each factor is then cut into three bins (low / mid / high) at the terciles of THIS set, so every bin has about a third
of the clips, and written as one CSV: key column + <factor>_value (the number) + <factor> (the bin).
scripts/subgroup_report.py --factors <this csv> reports the metrics per bin with bootstrap CIs and the largest gap.
The terciles depend on the set, so they say "darker than most of this test set", not "dark" in an absolute sense.

    python scripts/clip_factors.py --pre /content/data/wild_proc/preprocessed.csv --split test --by speaker \
        --out factors_shofo_test.csv
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from autosync import constants as C  # noqa: E402

FACTORS = ["brightness", "sharpness", "loudness", "noise_floor", "duration", "coverage", "padding", "blackbars"]
PAD_GREY = 110                                  # the constant run_pipeline.crop_video (and data/crops.py) pads the frame with


def audio_factors(audio: np.ndarray, sr: int = C.SR) -> dict:
    """Speech level and noise floor in dBFS from 20 ms frames (silence is clipped at -100 dB)."""
    n = max(sr // 50, 1)
    k = len(audio) // n
    if k == 0:
        return {"loudness": float("nan"), "noise_floor": float("nan")}
    rms = np.sqrt(np.mean(audio[:k * n].reshape(k, n).astype(np.float64) ** 2, axis=1))
    db = 20 * np.log10(np.maximum(rms, 1e-5))
    return {"loudness": float(20 * np.log10(max(np.sqrt(np.mean(audio.astype(np.float64) ** 2)), 1e-5))),
            "noise_floor": float(np.percentile(db, 10))}


def _band_share(near: np.ndarray, g: np.ndarray, band: float, flat_std: float) -> float:
    """Share of the crop covered by flat bands along its four edges; `near` marks the pixels of the band colour, `g` is the
    grey picture. A band is a run of whole rows (or columns) from the edge in which at least `band` of the pixels have the
    band colour and the row is flat (std <= flat_std), as constant fill is even after video compression."""
    row_ok = (near.mean(1) >= band) & (g.std(1) <= flat_std)
    col_ok = (near.mean(0) >= band) & (g.std(0) <= flat_std)

    def lead(flags):
        n = 0
        for f in flags:
            if not f:
                break
            n += 1
        return n

    h, w = near.shape
    top, bottom, left, right = lead(row_ok), lead(row_ok[::-1]), lead(col_ok), lead(col_ok[::-1])
    keep_h, keep_w = max(0, h - top - bottom) / h, max(0, w - left - right) / w
    return float(1.0 - keep_h * keep_w)


def padding_share(img: np.ndarray, tol: int = 8, band: float = 0.9, flat_std: float = 3.5) -> float:
    """Share of one BGR crop covered by grey-fill bands along its edges (0 = none, 1 = all grey): the tool's own padding,
    used when the square crop reaches past the border of the frame."""
    near = np.all(np.abs(img.astype(np.int16) - PAD_GREY) <= tol, axis=2)
    return _band_share(near, img.astype(np.float32).mean(2), band, flat_std)


def blackbar_share(img: np.ndarray, dark: int = 24, band: float = 0.9, flat_std: float = 3.5) -> float:
    """Share of one BGR crop covered by black bands along its edges: black bars that are part of the VIDEO itself (a vertical
    video shown in a wide frame has black boxes on the sides) and that the face crop may include. Video black is 0 to 16, so a
    pixel counts when every channel is <= `dark`. A very dark flat background also counts, so this can only over-count."""
    near = np.all(img <= dark, axis=2)
    return _band_share(near, img.astype(np.float32).mean(2), band, flat_std)


def frame_factors(frames: np.ndarray) -> dict:
    """frames [T, H, W, 3] uint8 BGR (the crops). Brightness and sharpness on at most 25 evenly spaced frames."""
    import cv2
    idx = np.linspace(0, len(frames) - 1, num=min(25, len(frames))).astype(int)
    grey = [cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY) for i in idx]
    return {"brightness": float(np.mean([g.mean() for g in grey])),
            "sharpness": float(np.mean([cv2.Laplacian(g, cv2.CV_64F).var() for g in grey])),
            "padding": float(np.mean([padding_share(frames[i]) for i in idx])),
            "blackbars": float(np.mean([blackbar_share(frames[i]) for i in idx]))}


def clip_factors(row: dict) -> dict:
    import cv2
    import soundfile as sf
    cap = cv2.VideoCapture(str(row["crop_path"]))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    out = {"brightness": float("nan"), "sharpness": float("nan"), "padding": float("nan"), "blackbars": float("nan")}
    if frames:
        out.update(frame_factors(np.stack(frames)))
    audio, sr = sf.read(row["audio_path"], dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(1)
    out.update(audio_factors(audio, sr))
    out["duration"] = len(frames) * C.FRAME_S if frames else float("nan")
    cov = row.get("face_coverage", "")
    out["coverage"] = float(cov) if cov not in ("", None) else float("nan")
    return out


def terciles(values: dict) -> dict:
    """{key: value} -> {key: 'low' | 'mid' | 'high'} by the 1/3 and 2/3 quantiles of the finite values."""
    fin = np.array([v for v in values.values() if np.isfinite(v)])
    if len(fin) < 3:
        return {}
    lo, hi = np.quantile(fin, [1 / 3, 2 / 3])
    if lo == hi:                                   # a constant factor (e.g. coverage 1.0 everywhere) has no groups
        return {}
    return {k: ("low" if v <= lo else "high" if v > hi else "mid") for k, v in values.items() if np.isfinite(v)}


def aggregate(per_clip: dict, by: dict) -> dict:
    """Mean of each factor over the clips that share one key (video / speaker); by = {clip: key}."""
    acc = defaultdict(lambda: defaultdict(list))
    for clip, fx in per_clip.items():
        for f, v in fx.items():
            if np.isfinite(v):
                acc[by[clip]][f].append(v)
    return {k: {f: float(np.mean(v)) for f, v in fs.items()} for k, fs in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre", required=True, nargs="+", help="preprocessed.csv file(s)")
    ap.add_argument("--split", help="only this split (val / calib / test)")
    ap.add_argument("--by", default="source_id", choices=["source_id", "speaker", "group"],
                    help="one row per clip (source_id) or per speaker / group (mean over its clips); "
                         "must be the key of the subgroup report")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for p in a.pre:
        rows += [r for r in csv.DictReader(open(p)) if r.get("crop_path") and (not a.split or r["split"] == a.split)]
    if not rows:
        sys.exit("no rows (check --split and --pre)")
    per_clip = {}
    for i, r in enumerate(rows):
        try:
            per_clip[r["source_id"]] = clip_factors(r)
        except Exception as e:                      # one unreadable clip must not stop the table
            print(f"skipped {r['source_id']}: {e}", flush=True)
        if (i + 1) % 200 == 0:
            print(f"{i + 1}/{len(rows)} clips", flush=True)
    by = {r["source_id"]: r[a.by] for r in rows if r["source_id"] in per_clip}
    keyed = aggregate(per_clip, by) if a.by != "source_id" else per_clip
    bins = {f: terciles({k: fx.get(f, float("nan")) for k, fx in keyed.items()}) for f in FACTORS}
    with open(a.out, "w", newline="") as fo:
        w = csv.writer(fo)
        used = [f for f in FACTORS if bins[f]]
        w.writerow([a.by] + [c for f in used for c in (f, f + "_value")])
        for k, fx in sorted(keyed.items()):
            w.writerow([k] + [c for f in used for c in (bins[f].get(k, ""), round(fx.get(f, float("nan")), 3))])
    skipped = [f for f in FACTORS if not bins[f]]
    print(f"wrote {a.out}: {len(keyed)} rows, factors {used}" + (f"; no spread, left out: {skipped}" if skipped else ""))


if __name__ == "__main__":
    main()
