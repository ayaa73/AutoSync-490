"""M2: fine-tune SyncNet's own encoders on the train speakers (plan v6, section 04, approved 29 Oct).

Objective (the plan's "multi-way matching", Perfect Match style): for a video window t of a clip,
the candidates are the 31 audio windows t + delta (delta = -15..+15) of the same clip, only
delta = 0 is right, plus the in-sync audio windows of the other clips in the batch as extra
negatives. Loss = cross-entropy over cosine similarity times a learned scale (1 / temperature,
temperature starts at 0.07).

Clips get the strong training augmentation on the fly (augment/), which never moves audio
against video, so the label "delta = 0 is right" stays exact. BatchNorm statistics stay frozen
(small batches), only the weights move. The result is saved as a plain state_dict, the format
of syncnet_v2.model, so every other script loads it with --weights.
"""
from __future__ import annotations

import csv
import math
from collections import Counter
from pathlib import Path
from typing import Optional, Dict, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .. import constants as C
from ..augment import audio as A
from ..augment import video as V
from ..data import conditions as CO
from ..data.shifts import pad_with_context
from ..inference.search import score_curve
from ..models.syncnet import mfcc_syncnet

K = C.K_MAX


def read_rows(paths: Sequence[str], split: str, per_speaker: int = 0, min_coverage: float = 0.0,
              exclude: Optional[str] = None) -> List[Dict]:
    from autosync.data.rows import read_pre
    rows = [r for r in read_pre(paths, exclude) if r.get("status") == "ok" and r["split"] == split
            and float(r.get("face_coverage") or 1) >= min_coverage]          # each clip once
    rows.sort(key=lambda r: r["source_id"])
    if per_speaker:
        per, sel = Counter(), []
        for r in rows:
            if per[r["speaker"]] < per_speaker:
                per[r["speaker"]] += 1
                sel.append(r)
        rows = sel
    return rows


def load_clip(r: Dict):
    import cv2
    import soundfile as sf
    cap = cv2.VideoCapture(str(r["crop_path"]))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    audio, _ = sf.read(r["audio_path"], dtype="float32")
    n = min(len(frames), len(audio) // C.SAMPLES_PER_FRAME)
    return np.stack(frames[:n]), audio[:n * C.SAMPLES_PER_FRAME]


def audio_windows(audio: np.ndarray) -> np.ndarray:
    """[Na, 13, 20] MFCC windows, window j = MFCC frames 4j..4j+19 (as embed_audio)."""
    cc = mfcc_syncnet(audio)
    n = C.n_audio_windows(cc.shape[1])
    return np.stack([cc[:, 4 * j:4 * j + C.AUDIO_WIN_MFCC] for j in range(n)]).astype(np.float32)


def video_windows(frames: np.ndarray, ts: Sequence[int]) -> np.ndarray:
    """uint8 [len(ts), 3, 5, H, W] for video windows starting at frames ts (BGR, as SyncNet)."""
    x = frames.transpose(3, 0, 1, 2)                     # [3, T, H, W]
    return np.stack([x[:, t:t + C.VIDEO_WIN_FRAMES] for t in ts])


class FinetuneDataset:
    """One item = one augmented train clip: W video windows and all of its audio windows."""

    def __init__(self, rows: List[Dict], bank: A.NoiseBank, windows_per_clip: int = 4, n_per_epoch: int = 4800,
                 seed: int = 0, use_ffmpeg: bool = False):
        self.rows, self.bank, self.W, self.n = rows, bank, windows_per_clip, n_per_epoch
        self.seed, self.epoch, self.use_ffmpeg = seed, 0, use_ffmpeg

    def __len__(self):
        return self.n

    def __getitem__(self, idx: int):
        rng = np.random.default_rng([self.seed, self.epoch, idx])
        for _ in range(5):
            r = self.rows[int(rng.integers(len(self.rows)))]
            frames, audio = load_clip(r)
            frames, _, _ = V.augment_video_train(frames, rng, allow_ffmpeg=self.use_ffmpeg)
            audio, _ = A.augment_audio_train(audio, rng, self.bank, allow_codec=self.use_ffmpeg)
            aw = audio_windows(audio)
            hi = min(C.n_video_windows(len(frames)), len(aw)) - K - 1
            if hi >= K:
                break
        ts = np.sort(rng.choice(np.arange(K, hi + 1), size=min(self.W, hi - K + 1), replace=False))
        return video_windows(frames, ts), aw, ts


def collate(batch):
    vids = torch.from_numpy(np.concatenate([b[0] for b in batch]))            # uint8 [sum W, 3, 5, H, W]
    auds = torch.from_numpy(np.concatenate([b[1] for b in batch]))            # [sum Na, 13, 20]
    clip_of, cand = [], []
    off = 0
    for c, (_, aw, ts) in enumerate(batch):
        for t in ts:
            clip_of.append(c)
            cand.append(off + t + np.arange(-K, K + 1))
        off += len(aw)
    return vids, auds, torch.tensor(clip_of), torch.from_numpy(np.stack(cand))


def pm_loss(v: torch.Tensor, a: torch.Tensor, clip_of: torch.Tensor, cand: torch.Tensor, scale: torch.Tensor,
            in_clip_only: bool = False):
    """v [N, D] video windows; a [M, D] all audio windows of the batch; cand [N, 31] indices into a
    (column 15 is in sync); clip_of [N]. Negatives: the 30 shifted windows of the same clip and the
    in-sync windows of the other clips' rows (in_clip_only: only the 30 shifts, a pure timing objective
    that can't be lowered by telling speakers apart). Returns (loss, accuracy of picking delta = 0 among the 31)."""
    v = F.normalize(v.float(), dim=1)
    a = F.normalize(a.float(), dim=1)
    own = torch.einsum("nd,nkd->nk", v, a[cand])                               # [N, 31]
    sync = a[cand[:, K]]                                                       # [N, D]
    if in_clip_only:
        return F.cross_entropy(scale * own, torch.full((len(v),), K, dtype=torch.long, device=v.device)), \
            (own.argmax(1) == K).float().mean()
    other = v @ sync.T                                                         # [N, N]
    # mask AFTER scaling: scale * -inf would give the scale a NaN gradient (0 * -inf), and on the GPU
    # the GradScaler then skips every optimizer step, so the weights never move (13 Nov, 19g)
    other = (scale * other).masked_fill(clip_of[:, None] == clip_of[None, :], float("-inf"))
    logits = torch.cat([scale * own, other], 1)
    target = torch.full((len(v),), K, dtype=torch.long, device=v.device)
    acc = (own.argmax(1) == K).float().mean()
    return F.cross_entropy(logits, target), acc


def forward_batch(net, vids, auds, device):
    v = net.forward_lip(vids.to(device, non_blocking=True).float())
    a = net.forward_aud(auds.to(device, non_blocking=True).unsqueeze(1))
    return v, a


class ValSet:
    """Fixed degraded versions of some val clips (VID mode, C0/C1/C2), made once with a fixed seed.
    Score: on the clip padded with 2.5 s of other val speech, search every shift and count the clip
    right if the best one is within 1 frame of the truth (SyncNet's rule with the current encoders)."""

    def __init__(self, rows: List[Dict], bank: A.NoiseBank, n: int = 40, seed: int = 1234, use_ffmpeg: bool = True):
        rng0 = np.random.default_rng(seed)
        pick = rng0.choice(len(rows), size=min(n, len(rows)), replace=False)
        clips = [load_clip(rows[i]) for i in pick]
        fillers = [a for _, a in clips]
        self.items = []
        for j, (frames, audio) in enumerate(clips):
            for li, lvl in enumerate(C.LEVELS):
                rng = np.random.default_rng([seed, j, li])
                f, _, _ = CO.build_video_condition(frames, lvl, rng, use_ffmpeg)
                padded, pad = pad_with_context(audio, rng, [x for k, x in enumerate(fillers) if k != j], 2.5)
                _, rec, _ = CO.build_audio_condition(padded, "VID", lvl, rng, bank, use_ffmpeg)
                self.items.append((lvl, f, audio_windows(rec), pad))

    @torch.no_grad()
    def score(self, net, device, batch: int = 64) -> Dict[str, float]:
        net.eval()
        hits: Dict[str, List[bool]] = {l: [] for l in C.LEVELS}
        for lvl, f, aw, pad in self.items:
            ts = np.arange(C.n_video_windows(len(f)))
            v = torch.cat([net.forward_lip(torch.from_numpy(video_windows(f, ts[i:i + batch])).to(device).float())
                           for i in range(0, len(ts), batch)]).float().cpu().numpy()
            a = torch.cat([net.forward_aud(torch.from_numpy(aw[i:i + 256]).to(device).unsqueeze(1))
                           for i in range(0, len(aw), 256)]).float().cpu().numpy()
            deltas, s = score_curve(v, a)
            hits[lvl].append(abs(int(deltas[int(np.argmax(s))]) - pad) <= C.TOL_PRIMARY_FRAMES)
        res = {f"val_{l}_acc1f": float(np.mean(h)) for l, h in hits.items()}
        res["val_acc1f"] = float(np.mean([res[f"val_{l}_acc1f"] for l in C.LEVELS]))
        return res


def init_scale(temperature: float = 0.07) -> torch.nn.Parameter:
    return torch.nn.Parameter(torch.tensor(math.log(1.0 / temperature)))
