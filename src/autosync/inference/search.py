"""Full-file offset search and the head's 33 x T input (plan v6, sections 02 and 04).

Embeddings are per window, one per 40 ms step: v[t] for video, a[j] for audio.
Offset index delta (frames) pairs audio window t + delta with video window t.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from scipy.signal import fftconvolve

from .. import constants as C


def _l2n(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def delta_bounds(n_video: int, n_audio: int, min_overlap: int = C.MIN_OVERLAP_FRAMES) -> Tuple[int, int]:
    """-(Tv - 2 s) <= delta <= Ta - 2 s, in window units."""
    if n_video < min_overlap or n_audio < min_overlap:
        raise ValueError("an input is shorter than the minimum overlap")
    return -(n_video - min_overlap), n_audio - min_overlap


def overlap_count(delta: np.ndarray, n_video: int, n_audio: int) -> np.ndarray:
    """Number of video windows t with 0 <= t + delta < n_audio."""
    lo = np.maximum(0, -delta)
    hi = np.minimum(n_video, n_audio - delta)
    return np.maximum(0, hi - lo)


def score_curve(v: np.ndarray, a: np.ndarray, w: Optional[np.ndarray] = None,
                min_overlap: int = C.MIN_OVERLAP_FRAMES):
    """Weighted mean cosine similarity for every allowed delta, via FFT.

    score(delta) = sum_t w_t cos(v_t, a_{t+delta}) / sum_t w_t, over overlapping t only.
    w: per-video-window weights (face confidence x VAD); default 1.
    Returns (deltas, scores). Deltas with less than min_overlap windows of overlap
    are excluded (enforced again here, including at the file edges).
    """
    nv, na = len(v), len(a)
    lo, hi = delta_bounds(nv, na, min_overlap)
    w = np.ones(nv) if w is None else np.asarray(w, float)
    vn = _l2n(v.astype(np.float64)) * w[:, None]
    an = _l2n(a.astype(np.float64))
    # corr[delta] = sum_t sum_d vn[t,d] an[t+delta,d]; convolve an with time-reversed vn
    num = fftconvolve(an, vn[::-1], mode="full", axes=0).sum(axis=1)   # index i <-> delta = i - (nv - 1)
    den = fftconvolve(np.ones(na), w[::-1], mode="full")
    deltas = np.arange(-(nv - 1), na)
    keep = (deltas >= lo) & (deltas <= hi) & (overlap_count(deltas, nv, na) >= min_overlap)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = num / np.where(den > 1e-8, den, np.nan)
    s = np.where(np.isfinite(s), s, -np.inf)
    return deltas[keep], s[keep]


def top_candidates(deltas: np.ndarray, scores: np.ndarray, n: int = C.N_CANDIDATES,
                   nms_radius: int = C.K_MAX) -> List[int]:
    """The n best deltas, at least nms_radius + 1 apart (so their head windows differ)."""
    order = np.argsort(-scores, kind="stable")
    chosen: List[int] = []
    for i in order:
        d = int(deltas[i])
        if all(abs(d - c) > nms_radius for c in chosen):
            chosen.append(d)
            if len(chosen) == n:
                break
    return chosen


def head_input(v: np.ndarray, a: np.ndarray, delta0: int,
               face_conf: Optional[np.ndarray] = None, vad: Optional[np.ndarray] = None,
               video_mask: Optional[np.ndarray] = None):
    """Build the head's 33 x T input for one coarse candidate delta0.

    Channels 0..30: S_k[t] = cos(v_t, a_{t+delta0+k}), k = -15..+15 (channel k + 15).
    Channel 31: face-detection confidence f[t].
    Channel 32: recorder voice activity at the candidate's position, u[t + delta0].
    Entries whose audio index is outside the file are 0. A video window is masked
    when a_{t+delta0} doesn't exist or video_mask says it has no usable frame.
    Returns (x [33, T] float32, mask [T] bool).
    """
    nv, na = len(v), len(a)
    vn, an = _l2n(v.astype(np.float32)), _l2n(a.astype(np.float32))
    face_conf = np.ones(nv, np.float32) if face_conf is None else face_conf
    vad = np.ones(na, np.float32) if vad is None else vad
    x = np.zeros((C.N_HEAD_CHANNELS, nv), np.float32)
    t = np.arange(nv)
    for c, k in enumerate(range(-C.K_MAX, C.K_MAX + 1)):
        j = t + delta0 + k
        ok = (j >= 0) & (j < na)
        x[c, ok] = np.einsum("td,td->t", vn[ok], an[j[ok]])
    j0 = t + delta0
    ok0 = (j0 >= 0) & (j0 < na)
    x[C.N_OFFSET_CLASSES] = face_conf
    x[C.N_OFFSET_CLASSES + 1, ok0] = vad[j0[ok0]]
    mask = ok0.copy()
    if video_mask is not None:
        mask &= video_mask.astype(bool)
    x[:, ~mask] = 0.0
    return x, mask


def syncnet_rule_offset(v: np.ndarray, a: np.ndarray, delta0: int) -> int:
    """Baseline B2(b): SyncNet's own rule inside the +-15 window, the argmax of the
    mean similarity curve. The head must beat this on the same embeddings."""
    x, m = head_input(v, a, delta0)
    curve = x[: C.N_OFFSET_CLASSES, m].mean(axis=1)
    return int(np.argmax(curve)) - C.K_MAX
