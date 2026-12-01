"""Head training examples drawn on the fly from a packed embedding cache (plan v6, section 04).

For a clip with context-padded recorder embeddings, the truth is d* = pad_frames
(audio window pad_frames + t pairs with video window t). An example with candidate
error k uses delta0 = d* - k, so the right class is k + 15.
Wrong-audio examples pair the clip's video with another clip's recorder track from
the SAME split (other speaker, same speaker with a different sentence) or with a
noise/music-only track, at a random candidate position.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .. import constants as C
from ..data.cache import dequantize
from ..data.sampler import ExampleSpec, MixConfig, sample_example
from ..inference.search import head_input


class PackedSplit:
    def __init__(self, packed_dir: str, max_versions: int = 0):
        """max_versions = 1 keeps only version 0 of each level (the level's own noise / blur / occlusion, without
        the strong random camera + microphone chain of versions >= 1): the 'no extra augmentation' ablation."""
        self.max_versions = max_versions
        d = Path(packed_dir)
        self.W = np.load(d / "windows.npy", mmap_mode="r")
        self.S = np.load(d / "side.npy", mmap_mode="r")
        with open(d / "index.json") as f:
            self.index: List[Dict] = json.load(f)
        self.clips = [i for i, e in enumerate(self.index) if e.get("speaker") != "__noise__"]
        self.noise = [i for i, e in enumerate(self.index) if e.get("speaker") == "__noise__"]
        self.by_speaker: Dict[str, List[int]] = defaultdict(list)
        for i in self.clips:
            self.by_speaker[self.index[i]["speaker"]].append(i)
        self.speakers = sorted(self.by_speaker)

    def emb(self, i: int, key: str) -> np.ndarray:
        s, n = self.index[i]["w"][key]
        return dequantize(np.asarray(self.W[s:s + n]))

    def side(self, i: int, key: str) -> np.ndarray:
        s, n = self.index[i]["s"][key]
        return np.asarray(self.S[s:s + n], dtype=np.float32)

    def versions(self, i: int, prefix: str) -> List[str]:
        ks = sorted(k for k in self.index[i]["w"] if k.startswith(prefix + "/"))
        if self.max_versions:
            ks = [k for k in ks if int(k.rsplit("/", 1)[1]) < self.max_versions]
        return ks


def _audio_key(spec_mode: str, level: str) -> str:
    return "a/base" if spec_mode == "CAM" else f"a/{level}"


def make_example(ps: PackedSplit, i: int, spec: ExampleSpec, rng: np.random.Generator):
    """Returns (x [33, T], mask [T], offset_class, match, info)."""
    e = ps.index[i]
    vkey = str(rng.choice(ps.versions(i, f"v/{spec.level}")))
    v = ps.emb(i, vkey)
    face = ps.side(i, "face")[: len(v)]
    akey_prefix = _audio_key(spec.mode, spec.level)
    src = i
    if spec.kind == "wrong_audio":
        if spec.wrong_type == "same_speaker":
            pool = [j for j in ps.by_speaker[e["speaker"]] if j != i and ps.index[j].get("sentence") != e.get("sentence")]
        elif spec.wrong_type == "other_speaker":
            others = [s for s in ps.speakers if s != e["speaker"]]
            pool = ps.by_speaker[str(rng.choice(others))] if others else []
        else:
            pool = ps.noise
        if not pool:
            pool = [j for j in ps.clips if j != i]
        src = int(rng.choice(pool))
        if src in ps.noise:
            akey_prefix = "a/noise"
    akeys = ps.versions(src, akey_prefix) or ps.versions(src, "a/base")
    akey = str(rng.choice(akeys))
    a = ps.emb(src, akey)
    vad = ps.side(src, akey.replace("a/", "vad/", 1))
    if spec.kind == "wrong_audio":
        lo = -(len(v) - C.MIN_OVERLAP_FRAMES)
        hi = len(a) - C.MIN_OVERLAP_FRAMES
        delta0 = int(rng.integers(lo, hi + 1))
    else:
        delta0 = e["pad_frames"] - spec.k
    x, m = head_input(v, a, delta0, face, vad)
    return x, m, spec.offset_class, spec.match, {"clip": i, "src": src, "delta0": delta0, **spec.as_dict()}


class HeadDataset:
    """Infinite-style dataset: each __getitem__ draws a fresh example (seeded per index
    and epoch, so a run is reproducible). Use a fixed epoch for validation."""

    def __init__(self, packed_dir: str, n_per_epoch: int, mix: MixConfig = MixConfig(), seed: int = 0,
                 max_versions: int = 0):
        self.ps = PackedSplit(packed_dir, max_versions)
        self.n = n_per_epoch
        self.mix = mix
        self.seed = seed
        self.epoch = 0
        need = mix.wrong_pos_max + C.K_MAX
        pad = min(self.ps.index[i]["pad_frames"] for i in self.ps.clips)
        if pad < need:
            raise ValueError(f"cache pad of {pad} frames is too short for wrong_pos_max {mix.wrong_pos_max}; need {need}")

    def __len__(self):
        return self.n

    def __getitem__(self, idx: int):
        rng = np.random.default_rng([self.seed, self.epoch, idx])
        i = int(rng.choice(self.ps.clips))
        spec = sample_example(rng, self.mix)
        x, m, c, y, _ = make_example(self.ps, i, spec, rng)
        return x, m, c, y


def collate(batch):
    import torch
    T = max(b[0].shape[1] for b in batch)
    B = len(batch)
    x = torch.zeros(B, C.N_HEAD_CHANNELS, T)
    m = torch.zeros(B, T, dtype=torch.bool)
    for i, (xi, mi, _, _) in enumerate(batch):
        x[i, :, : xi.shape[1]] = torch.from_numpy(xi)
        m[i, : len(mi)] = torch.from_numpy(mi)
    c = torch.tensor([b[2] for b in batch], dtype=torch.long)
    y = torch.tensor([b[3] for b in batch], dtype=torch.long)
    return x, m, c, y
