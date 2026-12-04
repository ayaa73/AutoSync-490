"""Lever 2 (video): augmentation of SyncNet face crops (plan v6, sections 01 and 04).

Input and output: uint8 array [T, H, W, 3] of 224 x 224 colour face crops at 25 fps.
Same rule as audio: frame count and frame timing are preserved. Per-clip geometric
and colour changes are constant over the clip (a real camera doesn't jump between
frames). Frame-rate conversion and dropped/duplicated frames move any frame by at
most one frame index, which is what happens in real footage.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Tuple

import numpy as np

from .. import constants as C

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


def _need_cv2():
    if cv2 is None:
        raise ImportError("opencv-python is needed for this augmentation")


def color_jitter(x: np.ndarray, brightness: float, contrast: float, gamma: float) -> np.ndarray:
    """brightness: additive in [-1, 1] of full scale; contrast and gamma: multiplicative."""
    y = x.astype(np.float32) / 255.0
    y = (y - 0.5) * contrast + 0.5 + brightness
    y = np.clip(y, 0, 1) ** gamma
    return (y * 255 + 0.5).astype(np.uint8)


def hflip(x: np.ndarray) -> np.ndarray:
    return x[:, :, ::-1].copy()


def affine_jitter(x: np.ndarray, scale: float, angle_deg: float, shift_px: Tuple[float, float]) -> np.ndarray:
    _need_cv2()
    T, H, W, _ = x.shape
    M = cv2.getRotationMatrix2D((W / 2, H / 2), angle_deg, scale)
    M[:, 2] += shift_px
    return np.stack([cv2.warpAffine(f, M, (W, H), borderMode=cv2.BORDER_REFLECT) for f in x])


def downscale_face(x: np.ndarray, face_px: float) -> np.ndarray:
    """Make the face look face_px wide: shrink the crop, then scale back to its size."""
    _need_cv2()
    T, H, W, _ = x.shape
    crop_px = face_px / C.FACE_FRACTION_OF_CROP
    s = min(1.0, crop_px / W)
    if s >= 1.0:
        return x.copy()
    w, h = max(4, int(round(W * s))), max(4, int(round(H * s)))
    return np.stack([cv2.resize(cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA), (W, H),
                                interpolation=cv2.INTER_LINEAR) for f in x])


def blur(x: np.ndarray, kind: str, size: int, angle_deg: float = 0.0) -> np.ndarray:
    """'defocus' (Gaussian) or 'motion' (line kernel)."""
    _need_cv2()
    size = max(3, size | 1)
    if kind == "defocus":
        return np.stack([cv2.GaussianBlur(f, (size, size), 0) for f in x])
    k = np.zeros((size, size), np.float32)
    k[size // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((size / 2 - 0.5, size / 2 - 0.5), angle_deg, 1.0)
    k = cv2.warpAffine(k, M, (size, size))
    k /= k.sum() + 1e-9
    return np.stack([cv2.filter2D(f, -1, k) for f in x])


def occlude(x: np.ndarray, rng: np.random.Generator, frac_frames: float,
            area: Tuple[float, float] = (0.05, 0.25)) -> Tuple[np.ndarray, np.ndarray]:
    """Random erasing on about frac_frames of the frames, in a few contiguous runs
    (a hand or mic passing in front). The box covers the lower half (mouth) half the time.
    Returns (frames, bool mask of occluded frames)."""
    T, H, W, _ = x.shape
    y = x.copy()
    occ = np.zeros(T, bool)
    target = int(round(frac_frames * T))
    while occ.sum() < target:
        L = int(rng.integers(3, max(4, T // 4)))
        s = int(rng.integers(0, max(1, T - L + 1)))
        a = rng.uniform(*area) * H * W
        ar = rng.uniform(0.5, 2.0)
        h, w = int(min(H, np.sqrt(a / ar))), int(min(W, np.sqrt(a * ar)))
        lo_top = min(H // 2, H - h) if rng.random() < 0.5 else 0
        top = int(rng.integers(lo_top, H - h + 1))
        left = int(rng.integers(0, W - w + 1))
        color = rng.integers(0, 256, size=3, dtype=np.uint8)
        e = min(T, s + L)
        y[s:e, top:top + h, left:left + w] = color
        occ[s:e] = True
    return y, occ


def fps_roundtrip_indices(n: int, via_fps: float, fps: float = C.FPS) -> np.ndarray:
    """Source index of each output frame after converting fps -> via_fps -> fps by
    nearest-earlier-frame sampling (what a frame-rate converter without blending does)."""
    t_via = np.arange(int(np.floor(n / fps * via_fps))) / via_fps
    src_via = np.minimum(np.floor(t_via * fps + 1e-6).astype(int), n - 1)
    t_out = np.arange(n) / fps
    pick = np.minimum(np.floor(t_out * via_fps + 1e-6).astype(int), len(src_via) - 1)
    return src_via[pick]


def drop_dup_indices(n: int, rng: np.random.Generator, rate: float) -> np.ndarray:
    """Occasional duplicated frame (a repeat) or dropped frame (a skip). Each event
    changes one frame by one index and the count stays n."""
    idx = np.arange(n)
    for i in range(1, n - 1):
        if rng.random() < rate:
            idx[i] = i - 1 if rng.random() < 0.5 else i + 1
    return idx


@lru_cache(maxsize=None)
def frame_sync_option() -> str:
    """The FFmpeg option for the frame timing mode: -fps_mode, or -vsync on builds too old to have it."""
    probe = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "nullsrc=d=0.04", "-fps_mode", "passthrough", "-f", "null", "-"],
        capture_output=True)
    return "-fps_mode" if probe.returncode == 0 else "-vsync"


def h264_roundtrip(x: np.ndarray, crf: int, fps: int = C.FPS) -> np.ndarray:
    """Encode with libx264 at the given CRF and decode back, frame-exact."""
    T, H, W, _ = x.shape
    enc = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps),
         "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p",
         "-f", "matroska", "-"], input=np.ascontiguousarray(x).tobytes(), check=True, capture_output=True).stdout
    dec = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", "-", "-f", "rawvideo", "-pix_fmt", "rgb24", frame_sync_option(), "passthrough", "-"],
        input=enc, check=True, capture_output=True).stdout
    y = np.frombuffer(dec, np.uint8).reshape(-1, H, W, 3)
    if len(y) != T:
        raise RuntimeError(f"H.264 round trip changed the frame count {T} -> {len(y)}")
    return y.copy()


# ---------------------------------------------------------------------------- strong training augmentation

@dataclass(frozen=True)
class VideoAugConfig:
    p_color: float = 0.8
    p_flip: float = 0.5
    p_affine: float = 0.5
    p_downscale: float = 0.5
    face_px: Tuple[float, float] = (20.0, 100.0)
    p_blur: float = 0.3
    p_occlude: float = 0.3
    p_h264: float = 0.5
    crf: Tuple[int, int] = (23, 40)
    p_fps: float = 0.3
    p_dropdup: float = 0.2


def augment_video_train(x: np.ndarray, rng: np.random.Generator, cfg: VideoAugConfig = VideoAugConfig(),
                        allow_ffmpeg: bool = True):
    """Random camera chain for training. Returns (frames, params, occluded-frame mask)."""
    p: Dict[str, object] = {}
    y = x
    T = len(x)
    idx = np.arange(T)
    if rng.random() < cfg.p_fps:
        p["fps_via"] = float(rng.choice([24.0, 29.97, 30.0]))
        idx = fps_roundtrip_indices(T, p["fps_via"])
    if rng.random() < cfg.p_dropdup:
        p["dropdup"] = True
        idx = idx[drop_dup_indices(T, rng, 0.02)]
    if not np.array_equal(idx, np.arange(T)):
        y = y[idx]
    if rng.random() < cfg.p_affine:
        p["affine"] = (float(rng.uniform(0.9, 1.1)), float(rng.uniform(-8, 8)),
                       (float(rng.uniform(-8, 8)), float(rng.uniform(-8, 8))))
        y = affine_jitter(y, *p["affine"])
    if rng.random() < cfg.p_flip:
        p["flip"] = True
        y = hflip(y)
    if rng.random() < cfg.p_color:
        p["color"] = (float(rng.uniform(-0.15, 0.15)), float(rng.uniform(0.7, 1.3)), float(rng.uniform(0.7, 1.4)))
        y = color_jitter(y, *p["color"])
    if rng.random() < cfg.p_downscale:
        p["face_px"] = float(rng.uniform(*cfg.face_px))
        y = downscale_face(y, p["face_px"])
    if rng.random() < cfg.p_blur:
        p["blur"] = (str(rng.choice(["defocus", "motion"])), int(rng.integers(3, 12)), float(rng.uniform(0, 180)))
        y = blur(y, *p["blur"])
    occ = np.zeros(T, bool)
    if rng.random() < cfg.p_occlude:
        p["occlude"] = float(rng.uniform(0.1, 0.4))
        y, occ = occlude(y, rng, p["occlude"])
    if allow_ffmpeg and rng.random() < cfg.p_h264:
        p["crf"] = int(rng.integers(cfg.crf[0], cfg.crf[1] + 1))
        y = h264_roundtrip(y, p["crf"])
    return y, p, occ
