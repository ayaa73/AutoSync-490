import shutil
import numpy as np
import pytest

HAS_FFMPEG = shutil.which("ffmpeg") is not None
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")


@pytest.fixture
def rng():
    return np.random.default_rng(1234)


def speechlike(rng, seconds, sr=16000):
    """Synthetic 'speech': noise bursts with a syllable-rate envelope. No licensed media."""
    n = int(seconds * sr)
    t = np.arange(n) / sr
    env = np.clip(np.sin(2 * np.pi * rng.uniform(3, 5) * t + rng.uniform(0, 6)), 0, None) ** 2
    env *= (rng.random(n // 1600 + 1).repeat(1600)[:n] > 0.3)
    x = rng.standard_normal(n) * env
    return (0.1 * x / (np.abs(x).max() + 1e-9)).astype(np.float32)
