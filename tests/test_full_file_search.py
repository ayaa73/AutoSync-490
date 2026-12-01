import numpy as np
import pytest

from autosync import constants as C
from autosync.inference import search as S


def planted(rng, nv, na, delta, dim=64, noise=0.5):
    """Audio embeddings are random; video window t copies audio window t + delta plus noise."""
    a = rng.standard_normal((na, dim))
    v = rng.standard_normal((nv, dim))
    t = np.arange(nv)
    ok = (t + delta >= 0) & (t + delta < na)
    v[ok] = a[t[ok] + delta] + noise * rng.standard_normal((ok.sum(), dim))
    return v, a


@pytest.mark.parametrize("delta", [0, 7, -7, 500, -(250 - 50), 1500 - 50, 123])
def test_planted_shift_is_found(rng, delta):
    nv, na = 250, 1500                                 # 10 s clip, 60 s recorder file
    v, a = planted(rng, nv, na, delta)
    d, s = S.score_curve(v, a)
    assert d.min() == -(nv - 50) and d.max() == na - 50    # bounds -(Tv-2) .. Ta-2
    assert int(d[np.argmax(s)]) == delta
    assert S.top_candidates(d, s)[0] == delta


def test_minimum_overlap_enforced(rng):
    v, a = planted(rng, 100, 300, 0)
    d, s = S.score_curve(v, a)
    assert (S.overlap_count(d, 100, 300) >= C.MIN_OVERLAP_FRAMES).all()


def test_weights_ignore_frames(rng):
    v, a = planted(rng, 200, 800, 300, noise=0.3)
    w = np.ones(200)
    v[:100] = rng.standard_normal((100, v.shape[1]))   # first half has no face
    w[:100] = 0
    d, s = S.score_curve(v, a, w)
    assert int(d[np.argmax(s)]) == 300


def test_candidates_are_separated(rng):
    v, a = planted(rng, 200, 800, 300)
    d, s = S.score_curve(v, a)
    c = S.top_candidates(d, s, 5)
    assert len(c) == 5
    assert all(abs(x - y) > C.K_MAX for i, x in enumerate(c) for y in c[i + 1:])


def test_head_input_peak_at_true_class(rng):
    delta = 40
    v, a = planted(rng, 100, 300, delta, noise=0.3)
    for k in (-15, -7, 0, 3, 15):
        x, m = S.head_input(v, a, delta - k)
        assert x.shape == (33, 100) and m.dtype == bool
        assert int(np.argmax(x[:31, m].mean(1))) == k + 15
        assert S.syncnet_rule_offset(v, a, delta - k) == k


def test_head_input_masks_out_of_file(rng):
    v, a = planted(rng, 100, 120, 0)
    x, m = S.head_input(v, a, 60)                     # t + 60 >= 120 for t >= 60
    assert m[:60].all() and not m[60:].any()
    assert np.all(x[:, 60:] == 0)
