"""The fused candidate rule (AutoSync M1 from 30 Oct; see docs/GUIDE.md, "Candidate rules").

Both coarse searches (cosine and SyncNet's mean distance) propose candidates; the head scores
each one. The winner maximises
    match logit - w * (distance - smallest candidate distance) / spread of candidate distances,
so the head's opinion and SyncNet's distance vote together (w = 0: head alone; w -> inf:
SyncNet's distance alone). The head's offset class refines the winner, and when that lands
within FUSE_KEEP_B_FRAMES of SyncNet (b)'s own answer, b's sub-frame (parabolic) offset is kept.

A candidate row is [delta0, cosine score, mean distance, match logit, offset class, offset prob],
the format evaluate.py stores, so the same function serves inference and offline tuning.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

from .. import constants as C


def fused_select(cands: Sequence[Sequence[float]], w: float = C.FUSE_W, b_tau: Optional[float] = None,
                 keep_b_frames: int = C.FUSE_KEEP_B_FRAMES) -> Dict[str, float]:
    c = np.asarray(cands, float)
    dist, logit = c[:, 2], c[:, 3]
    spread = max(float(np.std(dist)), 1e-6)
    i = int(np.argmax(logit - w * (dist - dist.min()) / spread))
    tau = (c[i, 0] + c[i, 4] - C.K_MAX) * C.FRAME_S
    if b_tau is not None and abs(tau - b_tau) <= keep_b_frames * C.FRAME_S + 1e-9:
        tau = float(b_tau)
    pm = 1.0 / (1.0 + np.exp(-logit))
    rest = np.delete(pm, i)
    return {"tau_s": float(tau), "index": i, "match_p": float(pm[i]), "offset_p": float(c[i, 5]),
            "margin": float(pm[i] - (rest.max() if len(rest) else 0.0))}


def fused2_select(cands2: Sequence[Sequence[float]], w: float = C.FUSE_W, w2: float = 0.0, b_tau: Optional[float] = None,
                  keep_b_frames: int = C.FUSE_KEEP_B_FRAMES, at: str = "d0") -> Dict[str, float]:
    """The fused rule with a SECOND pretrained expert (16 Nov, Wav2Lip's lip-sync expert) voting too:
        match logit - w * normalised SyncNet distance + w2 * normalised expert-2 similarity.
    A row of cands2 is a fused_select row + [expert-2 similarity at delta0, at the head-refined offset];
    `at` picks which one votes. w2 = 0 is the old rule on the larger candidate pool."""
    c = np.asarray(cands2, float)
    dist, logit = c[:, 2], c[:, 3]
    s2 = c[:, 6] if at == "d0" else c[:, 7]
    s2 = np.where(np.isfinite(s2), s2, np.nanmin(s2) if np.isfinite(s2).any() else 0.0)
    dist = np.where(np.isfinite(dist), dist, np.nanmax(dist) if np.isfinite(dist).any() else 0.0)
    spread = max(float(np.std(dist)), 1e-6)
    spread2 = max(float(np.std(s2)), 1e-6)
    i = int(np.argmax(logit - w * (dist - dist.min()) / spread + w2 * (s2 - s2.max()) / spread2))
    tau = (c[i, 0] + c[i, 4] - C.K_MAX) * C.FRAME_S
    if b_tau is not None and abs(tau - b_tau) <= keep_b_frames * C.FRAME_S + 1e-9:
        tau = float(b_tau)
    pm = 1.0 / (1.0 + np.exp(-logit))
    rest = np.delete(pm, i)
    return {"tau_s": float(tau), "index": i, "match_p": float(pm[i]), "offset_p": float(c[i, 5]),
            "margin": float(pm[i] - (rest.max() if len(rest) else 0.0))}
