"""B1: GCC-PHAT between camera (scratch) audio and recorder audio (Knapp and Carter, 1976).

Convention matches constants.py: if the camera audio's content appears in the
recorder starting at tau, i.e. recorder[n] ~ camera[n - tau*sr], the returned
lag is +tau*sr samples.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .. import constants as C


def gcc_phat(camera: np.ndarray, recorder: np.ndarray, sr: int = C.SR,
             max_lag: Optional[int] = None, min_lag: Optional[int] = None,
             interp: bool = True) -> Tuple[float, float]:
    """Return (lag_samples, peak_to_sidelobe_ratio).

    The lag is searched in [min_lag, max_lag] (defaults: the full range).
    PSR = (peak - mean of sidelobes) / std of sidelobes, sidelobes excluding +-1 ms.
    """
    n = len(camera) + len(recorder)
    nfft = 1 << (n - 1).bit_length()
    X = np.fft.rfft(camera, nfft)
    Y = np.fft.rfft(recorder, nfft)
    R = Y * np.conj(X)
    R /= np.abs(R) + 1e-12
    cc = np.fft.irfft(R, nfft)
    # cc[m] for lag m >= 0 at index m, negative lags wrap to the end
    lags = np.concatenate([np.arange(0, len(recorder)), np.arange(-(len(camera) - 1), 0)])
    vals = np.concatenate([cc[: len(recorder)], cc[nfft - (len(camera) - 1):]])
    lo = -(len(camera) - 1) if min_lag is None else min_lag
    hi = len(recorder) - 1 if max_lag is None else max_lag
    keep = (lags >= lo) & (lags <= hi)
    lags, vals = lags[keep], vals[keep]
    order = np.argsort(lags)
    lags, vals = lags[order], vals[order]
    i = int(np.argmax(vals))
    lag = float(lags[i])
    if interp and 0 < i < len(vals) - 1:
        y0, y1, y2 = vals[i - 1], vals[i], vals[i + 1]
        den = y0 - 2 * y1 + y2
        if abs(den) > 1e-12:
            lag += 0.5 * (y0 - y2) / den
    guard = max(1, sr // 1000)
    side = np.ones(len(vals), bool)
    side[max(0, i - guard): i + guard + 1] = False
    sl = vals[side]
    psr = float((vals[i] - sl.mean()) / (sl.std() + 1e-12)) if sl.size else 0.0
    return lag, psr


def gcc_phat_tau(camera: np.ndarray, recorder: np.ndarray, sr: int = C.SR,
                 video_s: Optional[float] = None) -> Tuple[float, float]:
    """tau in seconds, restricted to -(Tv-2) <= tau <= Ta-2."""
    video_s = len(camera) / sr if video_s is None else video_s
    lo = int(np.ceil(-(video_s - C.MIN_OVERLAP_S) * sr))
    hi = int(np.floor((len(recorder) / sr - C.MIN_OVERLAP_S) * sr))
    lag, psr = gcc_phat(camera, recorder, sr, max_lag=hi, min_lag=lo)
    return lag / sr, psr
