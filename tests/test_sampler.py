import numpy as np

from autosync import constants as C
from autosync.data.sampler import MixConfig, sample_example


def draw(n=20000, cfg=MixConfig(), seed=0):
    rng = np.random.default_rng(seed)
    return [sample_example(rng, cfg) for _ in range(n)]


def test_mix_fractions():
    ex = draw()
    frac = {k: np.mean([e.kind == k for e in ex]) for k in ("sync", "shifted", "wrong_position", "wrong_audio")}
    assert abs(frac["sync"] - 0.10) < 0.01
    assert abs(frac["wrong_position"] - 0.10) < 0.01
    assert abs(frac["wrong_audio"] - 0.30) < 0.015
    assert abs(frac["shifted"] - 0.50) < 0.015


def test_labels_consistent():
    for e in draw(5000):
        if e.match:
            assert abs(e.k) <= C.K_MAX and e.offset_class == e.k + C.K_MAX
        else:
            assert e.offset_class == -1
        if e.kind == "wrong_position":
            assert C.K_MAX < abs(e.k) <= 40
        assert e.level in C.LEVELS and e.mode in C.MODES


def test_hard_near_offsets_and_same_speaker():
    ex = draw()
    sh = [e.k for e in ex if e.kind == "shifted"]
    near = np.mean([1 <= abs(k) <= 3 for k in sh])
    assert near > 0.35                                  # uniform alone would give 6/31 = 0.19
    assert set(range(-15, 16)) <= set(sh)              # every magnitude, both signs
    wa = [e.wrong_type for e in ex if e.kind == "wrong_audio"]
    assert abs(np.mean([w == "same_speaker" for w in wa]) - 0.4) < 0.03


def test_plan_uniform_when_hard_mining_off():
    sh = [e.k for e in draw(cfg=MixConfig(p_near=0.0)) if e.kind == "shifted"]
    assert abs(np.mean([1 <= abs(k) <= 3 for k in sh]) - 6 / 31) < 0.02
