import numpy as np
import pytest

from autosync.baselines.gcc_phat import gcc_phat, gcc_phat_tau


@pytest.mark.parametrize("k", [0, 37, -37, 1600])
def test_known_delay(rng, k):
    x = rng.standard_normal(32000)
    n = 48000
    rec = 0.01 * rng.standard_normal(n)
    start = 8000 + k
    rec[start:start + len(x)] += x
    lag, psr = gcc_phat(x, rec)
    assert round(lag) == start and psr > 20


def test_unrelated_noise_low_confidence(rng):
    _, psr_bad = gcc_phat(rng.standard_normal(16000), rng.standard_normal(48000))
    x = rng.standard_normal(16000)
    rec = np.concatenate([np.zeros(5000), x, np.zeros(27000)]) + 0.1 * rng.standard_normal(48000)
    _, psr_good = gcc_phat(x, rec)
    assert psr_bad < 8 < psr_good


def test_negative_tau_sign(rng):
    x = rng.standard_normal(16000 * 4)
    rec = x[8000:].copy()          # recorder started 0.5 s after the camera
    tau, _ = gcc_phat_tau(x, rec)
    assert tau == pytest.approx(-0.5, abs=1 / 16000)
