"""(19 Nov) Step 19z: one-damage levels differ from C0 in exactly one factor, and both builders accept them."""
import numpy as np
import pytest

from autosync.augment import audio as A
from autosync.data import conditions as CO


def test_each_factor_changes_exactly_one_thing():
    for name, (aud, vid) in CO.FACTOR_LEVELS.items():
        da = {k for k in aud if aud[k] != CO.AUDIO_LEVELS["C0"][k]}
        dv = {k for k in vid if vid[k] != CO.VIDEO_LEVELS["C0"][k]}
        changed = da | dv
        if name == "F_video":                                    # (21 Nov) all video damages, clean audio
            assert not da and dv == {"crf", "face_px", "occlude"}
            continue
        assert len(changed) in (1, 2), (name, changed)          # noise = (noise types, snr) or echo = (rt60, dist)
        assert (not da) or (not dv), name                       # never audio AND video at once
        for k in da:
            assert aud[k] == CO.AUDIO_LEVELS["C2"][k]
        for k in dv:
            assert vid[k] == CO.VIDEO_LEVELS["C2"][k]


@pytest.mark.parametrize("name", list(CO.FACTOR_LEVELS))
def test_builders_accept_factor_levels(name):
    rng = np.random.default_rng(0)
    x = (0.1 * rng.standard_normal(16000 * 2)).astype(np.float32)
    y, p = CO.degrade_audio(x, name, rng, A.NoiseBank(), use_codec=False)
    assert y.shape == x.shape and p["level"] == name
    if name == "F_noise":
        assert -5 <= p["snr"] <= 5
    frames = rng.integers(0, 255, (10, 112, 112, 3), dtype=np.uint8)
    f, pv, occ = CO.build_video_condition(frames, name, rng, use_ffmpeg=False)
    assert f.shape[0] == 10
    assert ("occlude" in pv) == (name in ("F_occ", "F_video"))
    assert ("face_px" in pv) == (name in ("F_face", "F_video"))


def test_c_levels_unchanged():
    assert CO.AUDIO_LEVELS["C2"]["snr"] == (-5.0, 5.0) and CO.VIDEO_LEVELS["C2"]["crf"] == 35
    assert set(CO.AUDIO_LEVELS) == {"C0", "C1", "C2"}
