"""Lever 4 (part 1): synthetic recorder files with known signed offsets (plan v6, section 03).

At video time t the clip's audio is at tau + t in the recorder file.
- tau >= 0: the recorder started first. The whole clip audio is placed at tau.
- tau <  0: the recorder started |tau| s after the camera. The first |tau| s of
  the clip audio are dropped, the rest goes at time 0, and the first |tau| s of
  video have no recorder audio (masked). The label is still the signed tau.

Offsets are quantised to whole samples, and the function returns the tau that
was actually realised, so labels are exact.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

from .. import constants as C


def valid_tau_range(video_s: float, audio_s: float, min_overlap_s: float = C.MIN_OVERLAP_S):
    """Offsets with at least min_overlap_s of overlap: -(Tv - 2) <= tau <= Ta - 2."""
    if video_s < min_overlap_s or audio_s < min_overlap_s:
        raise ValueError("both inputs must be at least the minimum overlap long")
    return -(video_s - min_overlap_s), audio_s - min_overlap_s


def overlap_s(tau: float, video_s: float, audio_s: float) -> float:
    """Length of the time span where the clip and the recording overlap."""
    start = max(0.0, -tau)              # first video time that has recorder audio
    end = min(video_s, audio_s - tau)   # last video time that has recorder audio
    return max(0.0, end - start)


def sample_tau(rng: np.random.Generator, video_s: float,
               lo: float = C.TAU_MIN_S, hi: float = C.TAU_MAX_S,
               min_overlap_s: float = C.MIN_OVERLAP_S) -> float:
    """tau ~ U(-10, 20) s, with the lower bound raised so overlap >= 2 s.
    (The recorder file is always built long enough for the upper side.)"""
    lo = max(lo, -(video_s - min_overlap_s))
    return float(rng.uniform(lo, hi))


def tau_to_label(tau_s: float):
    """d* = tau / 40 ms rounded to the nearest frame; residual in [-0.5, 0.5] frames."""
    f = C.seconds_to_frames(tau_s)
    d = int(np.floor(f + 0.5))
    return d, f - d


def candidate_label(tau_s: float, delta0: int, right_file: bool = True):
    """Labels for one coarse candidate delta0 (frames).

    Returns (match, offset_class). offset_class is k* + 15 when the candidate is
    within +-15 frames of the truth in the right file, otherwise -1 (no offset loss).
    """
    d, _ = tau_to_label(tau_s)
    k = d - delta0
    if right_file and abs(k) <= C.K_MAX:
        return 1, k + C.K_MAX
    return 0, -1


def video_audio_mask(n_frames: int, tau_s: float, audio_s: float) -> np.ndarray:
    """True for video frames whose start time has recorder audio under it."""
    t = np.arange(n_frames) * C.FRAME_S
    a = t + tau_s
    return (a >= 0) & (a < audio_s)


@dataclass
class Placement:
    clip_id: str
    tau_s: float                 # realised signed offset (exact, sample-quantised)
    start_sample: int            # where the (possibly trimmed) clip audio begins in the recorder
    dropped_samples: int         # samples cut from the clip's start (tau < 0)
    length_samples: int          # samples of clip audio placed


@dataclass
class RecorderFile:
    audio: np.ndarray
    sr: int
    placements: List[Placement] = field(default_factory=list)

    @property
    def duration_s(self) -> float:
        return len(self.audio) / self.sr


def _fill(rng, n, fillers: Sequence[np.ndarray], room_tone_db: float, ref_rms: float):
    """Room tone plus other speakers' utterances, laid end to end with gaps."""
    out = rng.standard_normal(n).astype(np.float32) * ref_rms * 10 ** (room_tone_db / 20)
    if fillers:
        pos = int(rng.integers(0, max(1, C.SR)))
        while pos < n:
            f = fillers[int(rng.integers(len(fillers)))]
            m = min(len(f), n - pos)
            out[pos:pos + m] += f[:m]
            pos += m + int(rng.uniform(0.2, 1.5) * C.SR)
    return out


def make_recorder(
    clips: Sequence[np.ndarray],
    taus_s: Sequence[float],
    rng: np.random.Generator,
    fillers: Sequence[np.ndarray] = (),
    clip_ids: Optional[Sequence[str]] = None,
    tail_s: float = 3.0,
    room_tone_db: float = -40.0,
    sr: int = C.SR,
) -> RecorderFile:
    """Build a recorder file holding one or more clips at known offsets.

    clips: the clips' clean audio at sr (the audio that is in sync with each video).
    taus_s: requested signed offsets. Only the first clip may have tau < 0
            (a recorder can only start late relative to one take at its start).
    fillers: other speakers' audio from the SAME split (leakage rule), used as padding.
    """
    if len(clips) != len(taus_s):
        raise ValueError("one tau per clip")
    clip_ids = list(clip_ids or [f"clip{i}" for i in range(len(clips))])
    spans, plc = [], []
    for cid, x, tau in zip(clip_ids, clips, taus_s):
        s = int(round(tau * sr))
        drop = max(0, -s)
        start = max(0, s)
        length = len(x) - drop
        if length < int(C.MIN_OVERLAP_S * sr):
            raise ValueError(f"tau {tau} leaves less than {C.MIN_OVERLAP_S} s of overlap")
        if drop and plc:
            raise ValueError("only the first clip can have a negative offset")
        plc.append(Placement(cid, s / sr, start, drop, length))
        spans.append((start, start + length))
    order = sorted(range(len(spans)), key=lambda i: spans[i][0])
    for a, b in zip(order, order[1:]):
        if spans[a][1] > spans[b][0]:
            raise ValueError("clips overlap inside the recorder file")
    n = max(e for _, e in spans) + int(tail_s * sr)
    ref_rms = float(np.sqrt(np.mean(np.concatenate(clips) ** 2)) + 1e-8)
    audio = _fill(rng, n, fillers, room_tone_db, ref_rms)
    for x, p in zip(clips, plc):
        seg = slice(p.start_sample, p.start_sample + p.length_samples)
        # keep only room tone under the clip, so the take is not mixed with filler speech
        audio[seg] = audio[seg] * 0.0 + rng.standard_normal(p.length_samples).astype(np.float32) * ref_rms * 10 ** (room_tone_db / 20)
        audio[seg] += x[p.dropped_samples:].astype(np.float32)
    return RecorderFile(audio.astype(np.float32), sr, plc)


def sample_multi_take_taus(rng, clip_lengths_s: Sequence[float], gap_s=(1.0, 6.0),
                           first_tau_s: Optional[float] = None) -> List[float]:
    """Offsets for 2-3 clips laid out one after another in one recorder file."""
    taus = [first_tau_s if first_tau_s is not None else sample_tau(rng, clip_lengths_s[0])]
    end = taus[0] + clip_lengths_s[0]
    for L in clip_lengths_s[1:]:
        t = end + float(rng.uniform(*gap_s))
        taus.append(t)
        end = t + L
    return taus


def pad_with_context(x: np.ndarray, rng: np.random.Generator, fillers: Sequence[np.ndarray],
                     pad_s: float = 2.0, sr: int = C.SR, room_tone_db: float = -40.0):
    """Surround a clip's audio with same-split speech on both sides.

    Used when caching audio embeddings for head training: shifted and wrong-position
    candidates then see real audio around the clip instead of an empty edge. Without
    this, the position of the out-of-range (zeroed) entries would reveal the offset
    class, a shortcut that doesn't exist in real recorder files.
    Returns (padded_audio, pad_frames): the clip starts at video-frame index pad_frames.
    """
    pad_frames = int(round(pad_s * C.FPS))
    n = pad_frames * C.SAMPLES_PER_FRAME
    ref_rms = float(np.sqrt(np.mean(x ** 2)) + 1e-8)
    left = _fill(rng, n, fillers, room_tone_db, ref_rms)
    right = _fill(rng, n, fillers, room_tone_db, ref_rms)
    return np.concatenate([left, x.astype(np.float32), right]), pad_frames
