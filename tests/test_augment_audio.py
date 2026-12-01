"""Every audio augmentation keeps length and timing (labels stay exact)."""
import numpy as np
import pytest

from autosync import constants as C
from autosync.augment import audio as A
from autosync.baselines.gcc_phat import gcc_phat
from autosync.data import conditions as CO
from conftest import needs_ffmpeg, speechlike


def lag_of(ref, y):
    lag, _ = gcc_phat(ref, y, max_lag=1600, min_lag=-1600, interp=False)
    return int(round(lag))


def test_exact_snr(rng):
    x = speechlike(rng, 2.0)
    noise = rng.standard_normal(5000).astype(np.float32)
    for snr in (-5, 0, 10, 20):
        y = A.add_noise_snr(x, noise, snr, rng)
        n = y - x
        assert 10 * np.log10(np.mean(x.astype(np.float64) ** 2) / np.mean(n.astype(np.float64) ** 2)) == pytest.approx(snr, abs=1e-3)


@pytest.mark.parametrize("fn", [
    lambda x, r: A.bandpass(x, 120, 7000),
    lambda x, r: A.high_shelf(x, 3.0),
    lambda x, r: A.high_shelf(x, -3.0),
    lambda x, r: A.apply_rir(x, A.synthetic_rir(r, 0.8, 4.0)),
    lambda x, r: A.resample_roundtrip(x, 44100),
    lambda x, r: A.resample_roundtrip(x, 48000),
    lambda x, r: A.soft_clip(x, 9.0),
    lambda x, r: A.compress(x, -25, 6),
    lambda x, r: A.gain_db(x, -10),
])
def test_no_time_shift(rng, fn):
    x = speechlike(rng, 3.0)
    y = fn(x, rng)
    assert len(y) == len(x)
    assert lag_of(x, y) == 0


def test_rir_with_predelay_is_realigned(rng):
    x = speechlike(rng, 3.0)
    h = np.concatenate([np.zeros(300, np.float32), A.synthetic_rir(rng, 0.5, 2.0)])   # 300-sample pre-delay
    assert lag_of(x, A.apply_rir(x, h)) == 0


@needs_ffmpeg
@pytest.mark.parametrize("codec,kbps", [("mp3", 32), ("mp3", 128), ("aac", 64)])
def test_codec_delay_is_removed(rng, codec, kbps):
    pytest.importorskip("soundfile")
    x = speechlike(rng, 3.0)
    y = A.codec_roundtrip(x, codec, kbps)
    assert len(y) == len(x)
    assert lag_of(x, y) == 0


@pytest.mark.parametrize("mode", C.MODES)
@pytest.mark.parametrize("level", C.LEVELS)
def test_conditions_keep_alignment(rng, mode, level):
    x = speechlike(rng, 3.0)
    cam, rec, p = CO.build_audio_condition(x, mode, level, rng, A.NoiseBank(), use_codec=False)
    assert len(rec) == len(x) and lag_of(x, rec) == 0
    if mode == "CAM":
        assert cam is not None and len(cam) == len(x)
        assert lag_of(x, cam) == 0
        assert not np.allclose(cam, rec)          # the two tracks are never identical
    else:
        assert cam is None
    assert p["mode"] == mode and p["level"] == level


def test_train_chain_keeps_alignment(rng):
    bank = A.NoiseBank(speech=[speechlike(rng, 2.0) for _ in range(5)])
    x = speechlike(rng, 3.0)
    for _ in range(10):
        y, p = A.augment_audio_train(x, rng, bank, allow_codec=False)
        assert len(y) == len(x)
        if p.get("snr", 99) > 5:                  # at very low SNR GCC-PHAT itself is unreliable
            assert lag_of(x, y) == 0, p
