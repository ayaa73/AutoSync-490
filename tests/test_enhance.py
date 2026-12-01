"""(21 Nov) Sound cleaner plumbing: delay measurement and correction, the 'none' no-op, the SyncNet wrapper.
The pretrained cleaners themselves (DeepFilterNet, MetricGAN+, WPE) are checked on Colab by scripts/enhance_check.py."""
import numpy as np
import pytest

from autosync.augment import enhance as E


def speechlike(n, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 16000
    env = (np.sin(2 * np.pi * 3 * t) > 0).astype(np.float32)          # syllable-like on/off
    return (0.3 * env * rng.standard_normal(n)).astype(np.float32)


@pytest.mark.parametrize("d", [0, 7, 160, -40])
def test_estimate_lag_finds_the_delay(d):
    x = speechlike(32000)
    y = np.roll(x, d)
    assert E.estimate_lag(x, y) == d


@pytest.mark.parametrize("d", [5, -12, 300])
def test_shift_back_realigns_and_keeps_length(d):
    x = speechlike(16000, 1)
    y = np.r_[np.zeros(d, np.float32), x] if d > 0 else x[-d:]
    z = E.shift_back(y, d, len(x))
    assert len(z) == len(x)
    if d > 0:
        np.testing.assert_allclose(z, x)
    else:
        np.testing.assert_allclose(z[-d:], x[-d:])    # y was early by |d|: zeros in front, then x again


class DelayedCleaner(E.SpeechEnhancer):
    """A fake cleaner with a fixed 23-sample delay and some gain change, no model needed."""
    def __init__(self):
        self.method, self.use_wpe, self.lag, self._dfn, self._mg = "fake", False, 0, None, None

    def raw(self, x):
        return 0.5 * np.r_[np.zeros(23, np.float32), x]


def test_calibrated_cleaner_keeps_the_timing():
    enh = DelayedCleaner()
    x = speechlike(32000, 2)
    assert enh.calibrate(x) == 23
    noisy = x + 0.05 * np.random.default_rng(3).standard_normal(len(x)).astype(np.float32)
    out = enh(noisy)
    assert len(out) == len(noisy) and E.estimate_lag(x, out) == 0


def test_none_is_a_no_op_and_wrap_returns_the_same_net():
    net = object()
    assert E.wrap(net, "none") is net
    enh = E.SpeechEnhancer("none")
    x = speechlike(8000)
    np.testing.assert_array_equal(enh(x), x)
    with pytest.raises(ValueError):
        E.SpeechEnhancer("magic")


def test_enhanced_net_cleans_audio_only():
    class Net:
        def embed_audio(self, a):
            return ("audio", float(np.sum(a)))

        def embed_video(self, f):
            return ("video", f)

        device = "cpu"

    w = E.EnhancedNet(Net(), lambda a: a * 0)
    assert w.embed_audio(np.ones(10)) == ("audio", 0.0)
    assert w.embed_video("frames") == ("video", "frames")
    assert w.device == "cpu"


def test_si_sdr_prefers_the_cleaner_signal():
    x = speechlike(16000, 4)
    n = np.random.default_rng(5).standard_normal(len(x)).astype(np.float32)
    assert E.si_sdr(x, x + 0.1 * n) > E.si_sdr(x, x + 1.0 * n)


def test_dfn_falls_back_to_the_c_runtime_package(monkeypatch):
    """(21 Nov) Python 3.13: no `df` module -> dfnstream-py. A stand-in that delays by 480 samples at 48 kHz
    (one DeepFilterNet frame) and returns part of the audio from finalize() must still give aligned output."""
    import sys, types

    class FakeStream:
        sample_rate = 48000

        def __init__(self, compensate_delay=True):
            self.buf = np.zeros(480, np.float32)

        def process_chunk(self, x):
            y = np.r_[self.buf, x]
            self.buf = y[len(x):]
            return y[: len(x) - 1000]

        def finalize(self):
            return np.zeros(1000, np.float32)

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "df", None)                 # `import df.enhance` -> ImportError
    monkeypatch.setitem(sys.modules, "df.enhance", None)
    monkeypatch.setitem(sys.modules, "dfnstream_py", types.SimpleNamespace(DeepFilterNetStreaming=FakeStream))
    enh = E.SpeechEnhancer("dfn", device="cpu")
    x = speechlike(32000, 6)
    assert enh.calibrate(x) == 160                               # 480 samples at 48 kHz = 160 at 16 kHz
    out = enh(x)
    assert len(out) == len(x) and E.estimate_lag(x, out) == 0
