"""SyncNet-format face crops from given boxes (port of syncnet_python run_pipeline.crop_video).

Used for AVA, where the dataset provides the face boxes, so AVA crops are made with
exactly the same geometry as the GRID crops that run_pipeline.py produces.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import signal

from .. import constants as C


def interpolate_boxes(ts: np.ndarray, boxes: np.ndarray, t_frames: np.ndarray) -> np.ndarray:
    """Linear interpolation of [N, 4] boxes (x1, y1, x2, y2) at times ts to the 25 fps
    frame times t_frames (as plan section 03 asks for AVA)."""
    order = np.argsort(ts)
    ts, boxes = ts[order], boxes[order]
    return np.stack([np.interp(t_frames, ts, boxes[:, i]) for i in range(4)], axis=1)


def smooth_boxes(boxes: np.ndarray):
    """run_pipeline's smoothing: half-size s and centre (x, y) of each box, median-filtered over
    the track (kernel 13). Needs only the boxes, so a long film can then be cropped frame by frame."""
    s = np.maximum(boxes[:, 3] - boxes[:, 1], boxes[:, 2] - boxes[:, 0]) / 2
    y = (boxes[:, 1] + boxes[:, 3]) / 2
    x = (boxes[:, 0] + boxes[:, 2]) / 2
    k = 13 if len(s) >= 13 else (len(s) // 2) * 2 + 1 if len(s) > 1 else 1
    return tuple(signal.medfilt(a, kernel_size=k) if k > 1 else a for a in (s, x, y))


def crop_frame(img: np.ndarray, bs: float, x: float, y: float, crop_scale: float = C.SYNCNET_CROP_SCALE,
               size: int = C.SYNCNET_CROP) -> np.ndarray:
    """One SyncNet crop from one full BGR frame, given the smoothed half-size bs and centre (x, y)."""
    import cv2
    cs = crop_scale
    bsi = int(bs * (1 + 2 * cs))
    fr = np.pad(img, ((bsi, bsi), (bsi, bsi), (0, 0)), "constant", constant_values=(110, 110))
    my, mx = y + bsi, x + bsi
    face = fr[int(my - bs):int(my + bs * (1 + 2 * cs)), int(mx - bs * (1 + cs)):int(mx + bs * (1 + cs))]
    return cv2.resize(face, (size, size))


def crop_track(frames_bgr: Sequence[np.ndarray], boxes: np.ndarray, crop_scale: float = C.SYNCNET_CROP_SCALE,
               size: int = C.SYNCNET_CROP) -> np.ndarray:
    """frames_bgr[i] is the full frame for boxes[i] (pixel x1, y1, x2, y2). Returns [T, 224, 224, 3]."""
    s, x, y = smooth_boxes(boxes)
    return np.stack([crop_frame(img, s[i], x[i], y[i], crop_scale, size) for i, img in enumerate(frames_bgr)])
