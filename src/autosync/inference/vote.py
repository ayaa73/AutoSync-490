"""Window voting (25 Nov, step 21v): an inference-only check on long inputs.

The normal search scores the WHOLE track at once: one cosine curve over all windows, five coarse candidates,
the head on each. When the right place is not among the candidates (the first coarse guess is wrong, seconds
away), nothing later can repair it. Voting repeats the whole search on several shorter pieces of the same
track (default 10 s windows, step 5 s). Every piece proposes an offset; the offset most pieces agree on wins.

Fixed BEFORE any result (report_notes.md, 25 Nov 21:15):
  * tracks shorter than MIN_TRACK_S are not voted (the normal answer is kept)
  * the winner is the offset that most pieces support within AGREE_FRAMES; ties go to the larger sum of match
    probabilities; the reported offset is the median of the supporters
  * combine(): if the normal answer agrees with the winner (within AGREE_FRAMES) nothing changes; if not, the
    output is the winner's offset and the result is forced to review, never automatic.

This module has no torch import: `predict(v_piece, a)` is any function returning {"tau_s", "match_p"} for the
piece, with tau_s measured at the piece's own first video window (as predict.m1_variants()["fused"] does).
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .. import constants as C

WIN_S = 10.0          # length of one piece
STEP_S = 5.0          # distance between the starts of two pieces
MIN_TRACK_S = 12.0    # shorter tracks are not voted
AGREE_FRAMES = 2      # two offsets "agree" when they are at most this many frames apart


def piece_ranges(n_video: int, win_s: float = WIN_S, step_s: float = STEP_S,
                 min_track_s: float = MIN_TRACK_S) -> List[Tuple[int, int]]:
    """(start, end) video-window ranges of the pieces; [] when the track is too short to vote.

    A video window is one 40 ms step (v[t] covers frames t..t+4), so seconds x 25 = windows. The last
    piece is moved back so that it ends exactly at the end of the track."""
    win, step = int(round(win_s * C.FPS)), int(round(step_s * C.FPS))
    n_frames = n_video + C.VIDEO_WIN_FRAMES - 1          # n_video windows come from n_video + 4 frames
    if n_frames < int(round(min_track_s * C.FPS)) or n_video < win:
        return []
    starts = list(range(0, n_video - win + 1, step))
    if starts[-1] != n_video - win:
        starts.append(n_video - win)
    return [(s, s + win) for s in starts]


def tally(taus_s: Sequence[float], match_p: Sequence[float], agree_frames: int = AGREE_FRAMES) -> Dict[str, float]:
    """Pick the offset most pieces support. taus_s are already in whole-track time."""
    t = np.asarray(taus_s, float)
    p = np.asarray(match_p, float)
    tol = agree_frames * C.FRAME_S + 1e-9
    close = np.abs(t[:, None] - t[None, :]) <= tol                 # close[i, j]: piece j supports piece i's offset
    support = close.sum(axis=1)
    weight = (close * p[None, :]).sum(axis=1)
    best = int(np.lexsort((-weight, -support))[0])                # most supporters, then the larger match mass
    members = close[best]
    return {"tau_s": float(np.median(t[members])), "support": int(support[best]), "n_pieces": int(len(t)),
            "share": float(support[best] / len(t)), "match_p": float(p[members].mean())}


def vote_offset(predict: Callable[[np.ndarray, np.ndarray], Dict[str, float]], v: np.ndarray, a: np.ndarray,
                win_s: float = WIN_S, step_s: float = STEP_S, min_track_s: float = MIN_TRACK_S,
                agree_frames: int = AGREE_FRAMES) -> Optional[Dict[str, float]]:
    """Run `predict` on every piece of the video embeddings v against the whole audio a and tally the answers.

    Returns None when the track is too short (no vote). Offsets are converted from the piece's first window to
    the track's first window: tau_track = tau_piece - start x 40 ms."""
    ranges = piece_ranges(len(v), win_s, step_s, min_track_s)
    if not ranges:
        return None
    taus, mps = [], []
    for s, e in ranges:
        r = predict(v[s:e], a)
        taus.append(float(r["tau_s"]) - s * C.FRAME_S)
        mps.append(float(r["match_p"]))
    out = tally(taus, mps, agree_frames)
    out["piece_taus_s"] = taus
    return out


def combine(base_tau_s: float, voted: Optional[Dict[str, float]],
            agree_frames: int = AGREE_FRAMES) -> Tuple[float, bool]:
    """(offset to report, force_review). No vote, or the normal answer agrees with it: the normal answer, as before."""
    if voted is None:
        return float(base_tau_s), False
    if abs(float(base_tau_s) - voted["tau_s"]) <= agree_frames * C.FRAME_S + 1e-9:
        return float(base_tau_s), False
    return float(voted["tau_s"]), True
