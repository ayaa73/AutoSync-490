"""Full-file prediction on synthetic embeddings with a known offset (signs included)."""
import numpy as np
import pytest
import torch

from autosync import constants as C
from autosync.inference.predict import chance_predict, m1_predict, mean_distance_curve, syncnet_b_predict
from autosync.models.head import MatchOffsetHead


def pair(rng, delta, nv=71, na=400, d=64, noise=0.3):
    """Audio windows a; video window t is a noisy copy of a[t + delta] (zeros where outside)."""
    a = rng.standard_normal((na, d)).astype(np.float32)
    v = rng.standard_normal((nv, d)).astype(np.float32)
    for t in range(nv):
        if 0 <= t + delta < na:
            v[t] = a[t + delta] + noise * rng.standard_normal(d)
    return v, a


@pytest.mark.parametrize("delta", [0, 37, 250, -15])
def test_syncnet_b_recovers_offset(rng, delta):
    v, a = pair(rng, delta)
    p = syncnet_b_predict(v, a)
    assert p["tau_s"] == pytest.approx(delta * C.FRAME_S, abs=0.5 * C.FRAME_S)
    assert p["conf"] > 0


def test_mean_distance_curve_matches_brute_force(rng):
    v, a = pair(rng, 20, nv=60, na=120)
    deltas, dist = mean_distance_curve(v, a)
    assert deltas[0] == -(60 - C.MIN_OVERLAP_FRAMES) and deltas[-1] == 120 - C.MIN_OVERLAP_FRAMES
    for d in (deltas[0], -3, 0, 20, deltas[-1]):
        t = np.arange(60)
        ok = (t + d >= 0) & (t + d < 120)
        brute = np.linalg.norm(v[t[ok]] - a[t[ok] + d], axis=1).mean()
        assert dist[list(deltas).index(d)] == pytest.approx(brute, rel=1e-4)


def test_m1_predict_shapes_and_candidates(rng):
    v, a = pair(rng, 123)
    torch.manual_seed(0)
    p = m1_predict(MatchOffsetHead(), v, a)
    assert 0 <= p["match_p"] <= 1 and 0 < p["offset_p"] <= 1 and -1 <= p["margin"] <= 1
    assert 123 in p["candidates"]                       # the coarse search finds the truth
    assert p["coarse_tau_s"] == pytest.approx(123 * C.FRAME_S)
    # tau_hat is always within +-15 frames of the winning candidate
    assert min(abs(p["tau_s"] / C.FRAME_S - c) for c in p["candidates"]) <= C.K_MAX + 1e-6


def test_chance_in_range(rng):
    for _ in range(50):
        t = chance_predict(rng, 71, 400)["tau_s"] / C.FRAME_S
        assert -(71 - C.MIN_OVERLAP_FRAMES) <= t <= 400 - C.MIN_OVERLAP_FRAMES


def test_m1_variants_rules_agree_with_m1_predict(rng):
    from autosync.inference.predict import m1_variants
    v, a = pair(rng, 123)
    torch.manual_seed(0)
    model = MatchOffsetHead()
    p = m1_predict(model, v, a)
    mv = m1_variants(model, v, a)
    assert mv["m1"]["tau_s"] == pytest.approx(p["tau_s"]) and mv["m1"]["match_p"] == pytest.approx(p["match_p"], abs=1e-6)
    assert mv["coarse_tau_s"] == pytest.approx(p["coarse_tau_s"])
    assert mv["eu_cands"][0] == 123                     # SyncNet's distance search finds the truth first
    for name in ("m1t1", "m1eu", "hyb"):
        assert 0 <= mv[name]["match_p"] <= 1
    # hyb refines the distance top-1, so it stays within 15 frames of it
    assert abs(mv["hyb"]["tau_s"] / C.FRAME_S - 123) <= C.K_MAX
    assert {c[0] for c in mv["cands"]} == set(mv["cos_cands"]) | set(mv["eu_cands"])
    assert syncnet_b_predict(v, a, mv["b_dist"]) == syncnet_b_predict(v, a)
    # the fused rule: w -> inf picks the candidate SyncNet's distance prefers (the truth here)
    from autosync.inference.rules import fused_select
    assert mv["cands"][fused_select(mv["cands"], 1e6)["index"]][0] == 123
    assert 0 <= mv["fused"]["match_p"] <= 1 and -1 <= mv["fused"]["margin"] <= 1


def test_fused_select_votes(rng):
    from autosync.inference.rules import fused_select
    # [delta0, cos, dist, logit, class, offset prob]: candidate 0 is nearest by distance, candidate 1 has the head's vote
    cands = [[100, 0.5, 10.0, -2.0, 15, 0.9], [300, 0.4, 10.5, 3.0, 16, 0.8], [500, 0.1, 14.0, -5.0, 15, 0.7]]
    assert fused_select(cands, 0.0)["tau_s"] == pytest.approx(301 * C.FRAME_S)      # head alone
    assert fused_select(cands, 1e6)["tau_s"] == pytest.approx(100 * C.FRAME_S)      # distance alone
    # keeps b's sub-frame value when the pick agrees within 2 frames
    assert fused_select(cands, 1e6, b_tau=101.3 * C.FRAME_S)["tau_s"] == pytest.approx(101.3 * C.FRAME_S)
    assert fused_select(cands, 1e6, b_tau=110 * C.FRAME_S)["tau_s"] == pytest.approx(100 * C.FRAME_S)
