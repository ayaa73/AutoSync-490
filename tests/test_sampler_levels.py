"""(22 Nov) hard-example oversampling: MixConfig.level_probs."""
import numpy as np
import pytest

from autosync.data.sampler import MixConfig, sample_example


def test_default_is_uniform_and_unchanged():
    a = [sample_example(np.random.default_rng(3)).level for _ in range(1)]
    b = [sample_example(np.random.default_rng(3), MixConfig(level_probs=None)).level for _ in range(1)]
    assert a == b
    rng = np.random.default_rng(0)
    lv = [sample_example(rng).level for _ in range(6000)]
    assert all(abs(lv.count(x) / 6000 - 1 / 3) < 0.03 for x in ("C0", "C1", "C2"))


def test_c2_practised_more():
    rng = np.random.default_rng(1)
    cfg = MixConfig(level_probs=(0.25, 0.25, 0.5))
    lv = [sample_example(rng, cfg).level for _ in range(8000)]
    assert abs(lv.count("C2") / 8000 - 0.5) < 0.03 and abs(lv.count("C0") / 8000 - 0.25) < 0.03


def test_bad_probs_refused():
    with pytest.raises(ValueError):
        MixConfig(level_probs=(0.5, 0.5))
    with pytest.raises(ValueError):
        MixConfig(level_probs=(0.5, 0.5, 0.5))
