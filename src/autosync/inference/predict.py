"""Full-file prediction for one video and one recorder file, from SyncNet embeddings
(plan v6, sections 02 and 04).

M1 (ours): full-file cosine search -> 5 coarse candidates -> the trained head on each
  candidate's 33 x T input -> the candidate with the highest match probability wins;
  tau_hat = (delta0 + c_hat - 15) x 40 ms.
B2 (b): SyncNet's own rule on the same embeddings, over the same full-file range: the shift
  with the smallest mean Euclidean distance between video and audio windows, refined by
  parabolic interpolation; confidence = median distance - minimum distance (as in its demo).
B0: a random offset inside the allowed range.

Embeddings: v [Tv, D] video windows, a [Na, D] recorder windows (one per 40 ms).
Window t of the video pairs with window t + delta of the audio, so tau = delta x 40 ms.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch

from .. import constants as C
from .rules import fused_select
from .search import delta_bounds, head_input, overlap_count, score_curve, top_candidates


def parabolic(y: np.ndarray, i: int) -> float:
    """Sub-sample peak (or trough) position around index i."""
    if 0 < i < len(y) - 1 and np.all(np.isfinite(y[i - 1:i + 2])):
        y0, y1, y2 = y[i - 1], y[i], y[i + 1]
        den = y0 - 2 * y1 + y2
        if abs(den) > 1e-12:
            return i + float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5))
    return float(i)


@torch.no_grad()
def m1_predict(model, v: np.ndarray, a: np.ndarray, face: Optional[np.ndarray] = None,
               vad: Optional[np.ndarray] = None, n_candidates: int = C.N_CANDIDATES,
               device: str = "cpu") -> Dict[str, float]:
    """Returns tau_hat (s), the winner's match and offset-class probabilities, the margin
    to the runner-up candidate's match probability, and the coarse candidates."""
    deltas, scores = score_curve(v, a, face)
    cands = top_candidates(deltas, scores, n_candidates)
    xs, ms = zip(*(head_input(v, a, d0, face, vad) for d0 in cands))
    x = torch.from_numpy(np.stack(xs)).to(device)
    m = torch.from_numpy(np.stack(ms)).to(device)
    model.eval()
    off, mt = model(x, m)
    po = torch.softmax(off.float(), 1).cpu().numpy()
    pm = torch.sigmoid(mt.float()).cpu().numpy()
    order = np.argsort(-pm)
    w = int(order[0])
    c = int(po[w].argmax())
    return {"tau_s": (cands[w] + c - C.K_MAX) * C.FRAME_S, "match_p": float(pm[w]), "offset_p": float(po[w, c]),
            "margin": float(pm[w] - (pm[order[1]] if len(order) > 1 else 0.0)),
            "coarse_tau_s": cands[0] * C.FRAME_S, "candidates": [int(d) for d in cands]}


@torch.no_grad()
def m1_variants(model, v: np.ndarray, a: np.ndarray, face: Optional[np.ndarray] = None,
                vad: Optional[np.ndarray] = None, n_candidates: int = C.N_CANDIDATES,
                device: str = "cpu", w: float = C.FUSE_W, extra: Optional[list] = None) -> Dict[str, object]:
    """Diagnostic run of several candidate rules on one (video, recorder) pair, sharing one head pass.

    Candidates come from two coarse curves over the full file: the cosine curve (m1's own search)
    and SyncNet's mean Euclidean distance curve (the one SyncNet (b) minimises). The head scores
    every candidate of both lists. Rules returned (tau_s, match_p, offset_p, margin for each):
      fused  AutoSync M1 from 30 Oct: head and SyncNet's distance vote (inference.rules), weight w
      m1     cosine top-n, winner = highest match probability (the first rule, m1_predict)
      m1t1   head refines the cosine top-1 only (no switching between candidates)
      m1eu   distance top-n, winner = highest match probability
      hyb    head refines the distance top-1 only: SyncNet's search proposes, the head refines
    'cands' lists every candidate as [delta0, cosine score, mean distance, match logit,
    offset class, offset probability], so other rules can be tried offline from the CSV.
    extra (16 Nov): more coarse candidates (e.g. the second expert's top-n). The head scores them too and they
    are returned separately in 'cands_extra'; every rule above, and 'cands', still use the two curves only."""
    deltas, scores = score_curve(v, a, face)
    dd, dist = mean_distance_curve(v, a)
    cos_c = top_candidates(deltas, scores, n_candidates)
    eu_c = top_candidates(dd, -dist, n_candidates)
    allc = list(dict.fromkeys(cos_c + eu_c))
    n_base = len(allc)
    allc += [int(d) for d in dict.fromkeys(extra or []) if int(d) not in allc and dd[0] <= int(d) <= dd[-1]]
    xs, ms = zip(*(head_input(v, a, d0, face, vad) for d0 in allc))
    off, mt = model(torch.from_numpy(np.stack(xs)).to(device), torch.from_numpy(np.stack(ms)).to(device))
    po = torch.softmax(off.float(), 1).cpu().numpy()
    lm = mt.float().cpu().numpy()
    pm = 1.0 / (1.0 + np.exp(-lm))
    cls = po.argmax(1)
    at = {d: i for i, d in enumerate(allc)}
    s_at = dict(zip(deltas.tolist(), scores.tolist()))
    d_at = dict(zip(dd.tolist(), dist.tolist()))

    def tau(i):
        return (allc[i] + int(cls[i]) - C.K_MAX) * C.FRAME_S

    def best(cands):
        return max((at[d] for d in cands), key=lambda i: pm[i])

    out = {}
    for name, i, cands in (("m1", best(cos_c), cos_c), ("m1t1", at[cos_c[0]], cos_c),
                           ("m1eu", best(eu_c), eu_c), ("hyb", at[eu_c[0]], eu_c)):
        rest = [pm[at[d]] for d in cands if at[d] != i]
        out[name] = {"tau_s": tau(i), "match_p": float(pm[i]), "offset_p": float(po[i, cls[i]]),
                     "margin": float(pm[i] - (max(rest) if rest else 0.0))}
    out["coarse_tau_s"] = cos_c[0] * C.FRAME_S
    out["cos_cands"], out["eu_cands"] = cos_c, eu_c
    rows = [[int(d), round(float(s_at.get(d, np.nan)), 5), round(float(d_at.get(d, np.nan)), 5),
             round(float(lm[i]), 4), int(cls[i]), round(float(po[i, cls[i]]), 4)] for i, d in enumerate(allc)]
    out["cands"], out["cands_extra"] = rows[:n_base], rows[n_base:]
    out["b_dist"] = (dd, dist)
    out["fused"] = fused_select(out["cands"], w, syncnet_b_predict(v, a, out["b_dist"])["tau_s"])
    return out


def mean_distance_curve(v: np.ndarray, a: np.ndarray, min_overlap: int = C.MIN_OVERLAP_FRAMES):
    """Mean Euclidean distance between v_t and a_{t+delta} over overlapping t, for every
    allowed delta (-(Tv - 2 s) .. Ta - 2 s). Returns (deltas, mean distances)."""
    nv, na = len(v), len(a)
    lo, hi = delta_bounds(nv, na, min_overlap)
    vt = torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32))
    at = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
    D = torch.cdist(vt, at).numpy().astype(np.float64)         # [nv, na]
    deltas = np.arange(lo, hi + 1)
    tot = np.zeros(len(deltas))
    for t in range(nv):
        j = t + deltas
        ok = (j >= 0) & (j < na)
        tot[ok] += D[t, j[ok]]
    cnt = overlap_count(deltas, nv, na)
    keep = cnt >= min_overlap
    return deltas[keep], tot[keep] / cnt[keep]


def syncnet_b_predict(v: np.ndarray, a: np.ndarray, curve=None) -> Dict[str, float]:
    deltas, dist = mean_distance_curve(v, a) if curve is None else curve
    i = int(np.argmin(dist))
    pos = parabolic(dist, i)
    return {"tau_s": float(np.interp(pos, np.arange(len(deltas)), deltas)) * C.FRAME_S,
            "conf": float(np.median(dist) - dist[i])}


def chance_predict(rng: np.random.Generator, n_video: int, n_audio: int) -> Dict[str, float]:
    lo, hi = delta_bounds(n_video, n_audio)
    return {"tau_s": float(rng.uniform(lo, hi)) * C.FRAME_S}
