"""Lever 3: frozen pretrained SyncNet encoders (joonson/syncnet_python, MIT licence).

Input conventions copied from SyncNetInstance.evaluate so the encoders see exactly
what they were trained on:
- video: 224 x 224 face crops from run_pipeline.py, BGR channel order (cv2.imread),
  raw 0-255 floats, no normalisation; 5 frames per window -> [B, 3, 5, 224, 224]
- audio: 16 kHz int16-scale samples, python_speech_features.mfcc defaults
  (13 coefficients, 25 ms window, 10 ms step, no centring); 20 MFCC frames per window
  -> [B, 1, 13, 20]
Each window gives one 1024-d embedding.

Sign note: SyncNet's demo prints "AV offset" = vshift - argmin, which equals -delta in
our convention (delta: audio window t + delta pairs with video window t). Never mix the two.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from .. import constants as C


def mfcc_syncnet(audio: np.ndarray, sr: int = C.SR) -> np.ndarray:
    """[13, N] MFCCs exactly as syncnet_python computes them. `audio` may be float in
    [-1, 1] (converted to int16 scale) or int16."""
    import python_speech_features
    a = audio
    if a.dtype != np.int16:
        a = np.clip(a, -1, 1) * 32767.0
    return np.asarray(python_speech_features.mfcc(a, sr), dtype=np.float32).T


def load_syncnet(syncnet_dir: str, weights: Optional[str] = None, device: str = "cpu") -> torch.nn.Module:
    """syncnet_python's network S with weights loaded the way its demo loads them.
    weights: default <syncnet_dir>/data/syncnet_v2.model; a fine-tuned checkpoint (M2) saved with
    torch.save(net.state_dict()) loads the same way."""
    syncnet_dir = str(Path(syncnet_dir).resolve())
    if syncnet_dir not in sys.path:
        sys.path.insert(0, syncnet_dir)
    from SyncNetModel import S  # noqa: E402  (third_party/syncnet_python)
    net = S(num_layers_in_fc_layers=1024).to(device).eval()
    weights = weights or str(Path(syncnet_dir) / "data" / "syncnet_v2.model")
    state = torch.load(weights, map_location=device)
    own = net.state_dict()
    for k, v in state.items():
        own[k].copy_(v)
    return net


class FrozenSyncNet:
    def __init__(self, syncnet_dir: str, weights: Optional[str] = None, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = load_syncnet(syncnet_dir, weights, self.device)
        for p in self.net.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def embed_video(self, frames_bgr: np.ndarray, batch: int = 64) -> np.ndarray:
        """frames_bgr: uint8 [T, 224, 224, 3]. Returns [T - 4, 1024] (window t = frames t..t+4)."""
        x = torch.from_numpy(np.ascontiguousarray(frames_bgr.transpose(3, 0, 1, 2))).float()  # [3, T, H, W]
        n = C.n_video_windows(len(frames_bgr))
        out = []
        for i in range(0, n, batch):
            b = torch.stack([x[:, t:t + C.VIDEO_WIN_FRAMES] for t in range(i, min(n, i + batch))])
            out.append(self.net.forward_lip(b.to(self.device)).float().cpu())
        return torch.cat(out).numpy() if out else np.zeros((0, 1024), np.float32)

    @torch.no_grad()
    def embed_audio(self, audio: np.ndarray, batch: int = 256) -> np.ndarray:
        """audio: 16 kHz mono. Returns [Na, 1024] (window j = MFCC frames 4j..4j+19)."""
        cc = torch.from_numpy(mfcc_syncnet(audio))           # [13, N]
        n = C.n_audio_windows(cc.shape[1])
        out = []
        for i in range(0, n, batch):
            b = torch.stack([cc[:, 4 * j:4 * j + C.AUDIO_WIN_MFCC] for j in range(i, min(n, i + batch))])
            out.append(self.net.forward_aud(b.unsqueeze(1).to(self.device)).float().cpu())
        return torch.cat(out).numpy() if out else np.zeros((0, 1024), np.float32)


def syncnet_demo_offset(v: np.ndarray, a: np.ndarray, vshift: int = 15):
    """Reproduce SyncNet's own decision (B2a-style) on our embeddings: mean Euclidean
    distance over windows for shifts -vshift..+vshift, argmin. Returns (delta, conf) in
    OUR sign convention (delta = -SyncNet 'AV offset'); conf = median - min distance."""
    n = min(len(v), len(a))
    v, a = torch.from_numpy(v[:n]), torch.from_numpy(a[:n])
    ap = torch.nn.functional.pad(a, (0, 0, vshift, vshift))
    d = torch.stack([torch.nn.functional.pairwise_distance(v[i:i + 1].repeat(2 * vshift + 1, 1),
                                                           ap[i:i + 2 * vshift + 1]) for i in range(n)], 1)
    m = d.mean(1)
    j = int(torch.argmin(m))
    return j - vshift, float(torch.median(m) - m[j])
