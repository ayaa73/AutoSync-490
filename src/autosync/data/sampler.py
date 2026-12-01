"""Lever 4 (part 2): the training-example mix for the match-and-offset head (plan v6, section 04).

Mix (fractions of examples), all drawn from the TRAIN split only:
  in sync         10 %   k* = 0, match = 1
  shifted         50 %   candidate at delta0 = d* - k, k uniform over -15..+15, match = 1
  wrong position  10 %   right file, candidate more than 15 frames away, match = 0
  wrong audio     30 %   another speaker / SAME speaker different sentence / noise or music only

Hard examples (the lever-4 addition, controlled by two knobs so the ablation can switch them off):
  p_near        share of *shifted* examples whose k is in +-1..+-3 frames. These are the
                hardest offset decisions and decide Acc@1f. 0 reproduces the plan's uniform k.
  p_near_wrong  share of *wrong-position* examples placed just outside the window
                (|k| in 16..20), so the match logit learns a sharp edge.
  same-speaker  share of wrong-audio examples that use the same speaker saying a different
                sentence; they stop the model recognising voices instead of timing.
Every example is drawn at a random level (C0, C1, C2) and mode (CAM, VID).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np

from .. import constants as C


@dataclass(frozen=True)
class MixConfig:
    p_sync: float = 0.10
    p_wrong_pos: float = 0.10
    p_wrong_audio: float = 0.30
    # remaining probability mass is 'shifted'
    p_near: float = 0.25
    near_max: int = 3
    p_near_wrong: float = 0.5
    wrong_pos_max: int = 40          # needs >= 40 frames of context audio on each side
    wrong_audio_types: tuple = ("other_speaker", "same_speaker", "noise_music")
    wrong_audio_probs: tuple = (0.4, 0.4, 0.2)
    levels: tuple = C.LEVELS
    modes: tuple = C.MODES
    level_probs: Optional[tuple] = None   # (22 Nov) e.g. (0.25, 0.25, 0.5): practise C2 more; None = uniform as before

    def __post_init__(self):
        if self.p_sync + self.p_wrong_pos + self.p_wrong_audio > 1:
            raise ValueError("fractions add to more than 1")
        if abs(sum(self.wrong_audio_probs) - 1) > 1e-9:
            raise ValueError("wrong_audio_probs must sum to 1")
        if self.level_probs is not None and (len(self.level_probs) != len(self.levels)
                                             or abs(sum(self.level_probs) - 1) > 1e-6):
            raise ValueError("level_probs needs one probability per level, summing to 1")


@dataclass(frozen=True)
class ExampleSpec:
    kind: str                    # sync | shifted | wrong_position | wrong_audio
    k: int                       # candidate error in frames: delta0 = d* - k (0 for wrong_audio)
    match: int                   # 1 or 0
    offset_class: int            # k + 15, or -1 when there is no offset loss
    wrong_type: Optional[str]    # for wrong_audio
    level: str
    mode: str

    def as_dict(self):
        return asdict(self)


def sample_example(rng: np.random.Generator, cfg: MixConfig = MixConfig()) -> ExampleSpec:
    level = str(rng.choice(cfg.levels) if cfg.level_probs is None else rng.choice(cfg.levels, p=list(cfg.level_probs)))
    mode = str(rng.choice(cfg.modes))
    u = rng.random()
    if u < cfg.p_sync:
        return ExampleSpec("sync", 0, 1, C.K_MAX, None, level, mode)
    u -= cfg.p_sync
    if u < cfg.p_wrong_pos:
        sign = 1 if rng.random() < 0.5 else -1
        hi = min(20, cfg.wrong_pos_max) if rng.random() < cfg.p_near_wrong else cfg.wrong_pos_max
        k = sign * int(rng.integers(C.K_MAX + 1, hi + 1))
        return ExampleSpec("wrong_position", k, 0, -1, None, level, mode)
    u -= cfg.p_wrong_pos
    if u < cfg.p_wrong_audio:
        wt = str(rng.choice(cfg.wrong_audio_types, p=cfg.wrong_audio_probs))
        return ExampleSpec("wrong_audio", 0, 0, -1, wt, level, mode)
    if rng.random() < cfg.p_near:
        k = int(rng.integers(1, cfg.near_max + 1)) * (1 if rng.random() < 0.5 else -1)
    else:
        k = int(rng.integers(-C.K_MAX, C.K_MAX + 1))
    return ExampleSpec("shifted", k, 1, k + C.K_MAX, None, level, mode)
