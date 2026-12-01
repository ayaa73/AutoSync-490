import numpy as np
import pytest

pytest.importorskip("cv2")
from autosync import constants as C
from autosync.data.crops import crop_track, interpolate_boxes


def test_interpolate_boxes():
    ts = np.array([0.0, 1.0])
    b = np.array([[0, 0, 10, 10], [10, 10, 30, 30]], float)
    out = interpolate_boxes(ts, b, np.array([0.0, 0.5, 1.0]))
    np.testing.assert_allclose(out[1], [5, 5, 20, 20])


def test_crop_geometry_matches_syncnet():
    """A 100 px face box: the crop is 2*50*1.4 = 140 px wide, so the face is 1/1.4 of it."""
    img = np.zeros((400, 400, 3), np.uint8)
    img[150:250, 150:250] = 255                       # the 'face'
    crops = crop_track([img] * 3, np.array([[150, 150, 250, 250]] * 3, float))
    assert crops.shape == (3, 224, 224, 3)
    row = crops[0, 112, :, 0] > 128
    width = row.sum()
    assert abs(width / 224 - C.FACE_FRACTION_OF_CROP) < 0.02
