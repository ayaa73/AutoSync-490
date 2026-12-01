"""Exact tests of the shift generator and the timestamp conversions (plan section 05)."""
import numpy as np
import pytest

from autosync import constants as C
from autosync.data import shifts as SH
from conftest import speechlike


def recover_tau(clip, rec):
    """Find where the clip's audio sits in the recorder by exact sample matching of a
    middle segment (independent of the generator's own bookkeeping)."""
    from scipy.signal import correlate
    i0 = len(clip) // 2
    seg = clip[i0: i0 + 8000].astype(np.float64)
    r = rec.astype(np.float64)
    energy = correlate(r ** 2, np.ones(len(seg)), mode="valid")
    dist = energy - 2 * correlate(r, seg, mode="valid") + np.sum(seg ** 2)   # sliding squared error
    pos = int(np.argmin(dist))           # recorder index of clip sample i0
    return (pos - i0) / C.SR


@pytest.mark.parametrize("frames", [0, 7, -7, 0.3085])   # 0, +280 ms, -280 ms, fractional
def test_inserted_offset_converts_back_exactly(rng, frames):
    clip = speechlike(rng, 3.0)
    tau = C.frames_to_seconds(frames)
    rec = SH.make_recorder([clip], [tau], rng, fillers=[speechlike(rng, 2.0)])
    p = rec.placements[0]
    assert p.tau_s == round(tau * C.SR) / C.SR            # sample-exact realised label
    assert recover_tau(clip, rec.audio) == pytest.approx(p.tau_s, abs=0.5 / C.SR)
    if frames in (0, 7, -7):
        d, r = SH.tau_to_label(p.tau_s)
        assert d == frames and r == pytest.approx(0, abs=1e-9)


def test_negative_tau_trims_clip_start_and_masks_video(rng):
    clip = speechlike(rng, 3.0)
    rec = SH.make_recorder([clip], [-0.5], rng)
    p = rec.placements[0]
    assert p.dropped_samples == 8000 and p.start_sample == 0
    np.testing.assert_allclose(rec.audio[:100], clip[8000:8100], atol=1e-3)   # room tone is -40 dB
    m = SH.video_audio_mask(75, p.tau_s, rec.duration_s)
    assert not m[:12].any() and m[13:].all()     # first 0.5 s of video (12.5 frames) has no recorder audio


def test_negative_tau_beyond_overlap_is_refused(rng):
    with pytest.raises(ValueError):
        SH.make_recorder([speechlike(rng, 3.0)], [-1.5], rng)   # leaves 1.5 s < 2 s


def test_sample_tau_respects_overlap(rng):
    taus = [SH.sample_tau(rng, 3.0) for _ in range(2000)]
    assert min(taus) >= -1.0 and max(taus) <= 20.0
    assert any(t < 0 for t in taus)


def test_valid_tau_range_and_overlap():
    lo, hi = SH.valid_tau_range(10.0, 60.0)
    assert (lo, hi) == (-8.0, 58.0)
    assert SH.overlap_s(lo, 10, 60) == pytest.approx(2.0)
    assert SH.overlap_s(hi, 10, 60) == pytest.approx(2.0)
    assert SH.overlap_s(5.0, 10, 60) == pytest.approx(10.0)


def test_multi_take_file(rng):
    clips = [speechlike(rng, L) for L in (3.0, 4.0, 2.5)]
    taus = SH.sample_multi_take_taus(rng, [3.0, 4.0, 2.5], first_tau_s=2.0)
    rec = SH.make_recorder(clips, taus, rng, fillers=[speechlike(rng, 2.0)])
    for clip, p in zip(clips, rec.placements):
        assert recover_tau(clip, rec.audio) == pytest.approx(p.tau_s, abs=0.5 / C.SR)


def test_candidate_labels():
    tau = C.frames_to_seconds(100)                      # d* = 100
    assert SH.candidate_label(tau, 100) == (1, 15)      # candidate exactly right -> class 15
    assert SH.candidate_label(tau, 93) == (1, 22)       # k* = +7
    assert SH.candidate_label(tau, 107) == (1, 8)       # k* = -7
    assert SH.candidate_label(tau, 85) == (1, 30)       # k* = +15, edge
    assert SH.candidate_label(tau, 84) == (0, -1)       # k* = +16 -> wrong position
    assert SH.candidate_label(tau, 100, right_file=False) == (0, -1)


def test_rounding_to_frames():
    assert SH.tau_to_label(0.019) == (0, pytest.approx(0.475))
    assert SH.tau_to_label(-0.021)[0] == -1
    assert SH.tau_to_label(-0.28)[0] == -7


def test_window_alignment():
    # video window t starts at 40t ms; audio window t starts at MFCC frame 4t, i.e. 10*4t = 40t ms
    for t in range(0, 200, 17):
        assert t * C.MFCC_PER_FRAME * C.MFCC_HOP_S == pytest.approx(t * C.FRAME_S)
    # the overhang (audio window 215 ms vs video 200 ms) is the same for every window
    over = (C.AUDIO_WIN_MFCC - 1) * C.MFCC_HOP_S + C.MFCC_WIN_S - C.VIDEO_WIN_FRAMES * C.FRAME_S
    assert over == pytest.approx(0.015)
    # 3 s at 16 kHz -> 299 MFCC frames -> 70 audio windows; 75 frames -> 71 video windows.
    # The last video window has no complete audio window and is masked by head_input.
    assert C.n_mfcc_frames(3 * C.SR) == 299
    assert C.n_audio_windows(299) == 70 and C.n_video_windows(75) == 71
