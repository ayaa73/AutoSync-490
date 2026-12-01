"""Video augmentation keeps frame count and moves a frame by at most one index."""
import numpy as np
import pytest

from autosync import constants as C
from autosync.augment import video as V
from autosync.data import conditions as CO
from conftest import needs_ffmpeg

pytest.importorskip("cv2")


def moving_clip(T=50, H=224, W=224):
    """A bright bar whose height encodes the frame index, so timing can be read back."""
    x = np.full((T, H, W, 3), 40, np.uint8)
    for t in range(T):
        x[t, :, 4 * t % W: 4 * t % W + 8] = 220
    return x


def frame_index(frames, ref):
    """Index of the reference frame each output frame looks most like."""
    f = frames.reshape(len(frames), -1).astype(np.float32)
    r = ref.reshape(len(ref), -1).astype(np.float32)
    d = ((f[:, None, :] - r[None]) ** 2).mean(-1)
    return d.argmin(1)


def test_fps_roundtrip_moves_at_most_one_frame():
    for fps in (24.0, 29.97, 30.0):
        idx = V.fps_roundtrip_indices(250, fps)
        assert len(idx) == 250
        assert np.abs(idx - np.arange(250)).max() <= 1


def test_drop_dup_keeps_count(rng):
    idx = V.drop_dup_indices(500, rng, 0.05)
    assert len(idx) == 500 and np.abs(idx - np.arange(500)).max() <= 1


def test_flip_twice_is_identity():
    x = moving_clip(10)
    np.testing.assert_array_equal(V.hflip(V.hflip(x)), x)


def test_occlusion_fraction(rng):
    x = moving_clip(100)
    y, occ = V.occlude(x, rng, 0.3)
    assert y.shape == x.shape and 0.3 <= occ.mean() <= 0.6
    assert np.array_equal(y[~occ], x[~occ])


def test_downscale_and_blur_keep_shape():
    x = moving_clip(8)
    for y in (V.downscale_face(x, 40), V.blur(x, "motion", 7, 30), V.blur(x, "defocus", 5),
              V.affine_jitter(x, 1.05, 5, (3, -2)), V.color_jitter(x, 0.1, 1.2, 0.9)):
        assert y.shape == x.shape and y.dtype == np.uint8


@needs_ffmpeg
def test_h264_is_frame_exact():
    x = moving_clip(40)
    y = V.h264_roundtrip(x, 35)
    assert y.shape == x.shape
    np.testing.assert_array_equal(frame_index(y, x), np.arange(40))


@needs_ffmpeg
def test_train_chain(rng):
    x = moving_clip(40)
    for _ in range(5):
        y, p, occ = V.augment_video_train(x, rng)
        assert y.shape == x.shape and len(occ) == len(x)


@needs_ffmpeg
@pytest.mark.parametrize("level", C.LEVELS)
def test_video_levels(rng, level):
    x = moving_clip(30)
    y, p, occ = CO.build_video_condition(x, level, rng)
    assert y.shape == x.shape
    if level == "C0":
        np.testing.assert_array_equal(y, x)
    if level == "C2":
        assert occ.mean() >= 0.3
