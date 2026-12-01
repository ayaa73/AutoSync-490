"""Every metric against values worked out by hand on tiny examples (plan v6, test_metrics)."""
import numpy as np
import pytest

from autosync.eval import metrics as M
from autosync.eval.confidence import calibration_pairs, fit_logistic

# 5 clips, errors in seconds: |e| = 0, 40, 50, 100, 30 ms
E = [0.0, 0.04, -0.05, 0.10, -0.03]


def test_offset_metrics_by_hand():
    m = M.offset_metrics(E)
    assert m["n"] == 5
    assert m["acc1f"] == pytest.approx(3 / 5)        # 0, 40, 30 ms; exactly one frame counts
    assert m["acc2f"] == pytest.approx(4 / 5)        # all but 100 ms
    assert m["ebu_r37"] == pytest.approx(4 / 5)      # -60 <= e <= +40 ms: all but +100
    assert m["mae_ms"] == pytest.approx(44.0)
    assert m["median_ms"] == pytest.approx(40.0)
    assert m["p90_ms"] == pytest.approx(80.0)        # linear interpolation: 50 + 0.6 * 50
    assert m["bias_ms"] == pytest.approx(12.0)


def test_signed_error_hist():
    edges, counts = M.signed_error_hist(E, max_frames=2)
    assert list(edges) == [-2, -1, 0, 1, 2]
    assert list(counts) == [0, 2, 1, 1, 1]             # -50 and -30 ms round to -1; +100 ms clips to +2


def test_ranks_top1_mrr():
    assert list(M.ranks_of_true(np.array([[.9, .1, .2], [.3, .5, .1]]), [0, 0])) == [1, 2]
    assert list(M.ranks_of_true(np.array([[.5, .5]]), [0])) == [2]       # a tie counts against the truth
    r = M.top1_mrr([1, 2, 1, 3, 5])
    assert r["top1"] == pytest.approx(0.4)
    assert r["mrr"] == pytest.approx((1 + 1 / 2 + 1 + 1 / 3 + 1 / 5) / 5)


def test_rejection_rates():
    r = M.rejection_rates(accepted=[1, 0, 1, 0, 0], is_match=[1, 1, 0, 0, 0])
    assert r["false_rejection"] == pytest.approx(0.5)
    assert r["no_match_rejection"] == pytest.approx(2 / 3)


def test_ece_by_hand():
    # bins: [0, .1) conf .05 acc 0; [.1, .2) conf .15 acc 1; [.9, 1] conf .95 acc .5
    assert M.ece([0.05, 0.15, 0.95, 0.95], [0, 1, 1, 0]) == pytest.approx(0.25 * 0.05 + 0.25 * 0.85 + 0.5 * 0.45)
    assert M.ece([1.0, 1.0], [1, 1]) == pytest.approx(0.0)


def test_threshold_for_precision():
    conf, ok = [0.9, 0.8, 0.7, 0.6], [1, 1, 0, 1]
    assert M.threshold_for_precision(conf, ok, 0.75, min_accepted=1) == pytest.approx(0.6)
    assert M.threshold_for_precision(conf, ok, 0.9, min_accepted=1) == pytest.approx(0.8)
    assert M.threshold_for_precision(conf, ok, 0.9, min_accepted=3) == float("inf")
    # tied confidences are accepted together or not at all
    assert M.threshold_for_precision([0.9, 0.8, 0.8], [1, 1, 0], 0.9, min_accepted=1) == pytest.approx(0.9)
    p = M.precision_coverage_at(conf, ok, 0.6)
    assert p["coverage"] == 1.0 and p["precision"] == pytest.approx(0.75)


def test_mcnemar_exact():
    a = [1] * 10 + [0] * 2 + [1] * 5
    b = [0] * 10 + [1] * 2 + [1] * 5
    r = M.mcnemar(a, b)
    assert (r["a_only"], r["b_only"]) == (10, 2)
    assert r["p"] == pytest.approx(2 * (1 + 12 + 66) / 4096)
    assert M.mcnemar([1, 0], [1, 0])["p"] == 1.0


def test_cluster_bootstrap_resamples_whole_clusters():
    # two speakers, perfect vs useless: a cluster bootstrap can only give 0, 0.5 or 1
    correct = np.array([1.0] * 6 + [0.0] * 4)
    spk = ["a"] * 6 + ["b"] * 4
    ci = M.bootstrap_ci(lambda i: correct[i].mean(), len(correct), spk, n_boot=300)
    assert ci["n_clusters"] == 2 and ci["point"] == pytest.approx(0.6)
    assert ci["lo"] >= 0.0 and ci["hi"] <= 1.0
    d = M.acc_diff_ci([1, 1, 1, 0], [1, 1, 1, 0], None, n_boot=100)
    assert d["point"] == 0 and d["lo"] == 0 and d["hi"] == 0


def test_logistic_recovers_a_known_model(rng):
    x = rng.standard_normal((4000, 2))
    p = 1 / (1 + np.exp(-(0.5 + 2.0 * x[:, 0] - 1.0 * x[:, 1])))
    y = (rng.random(4000) < p).astype(float)
    mu, sd, w = fit_logistic(x, y, l2=0.0)
    coef = w[1:] / sd                      # back to the original feature scale
    assert coef == pytest.approx([2.0, -1.0], abs=0.2)


def test_calibration_pairs_one_negative_per_positive():
    rows = []
    for clip, spk in [("c1", "s1"), ("c2", "s1"), ("c3", "s2")]:
        for aud, aspk in [("c1", "s1"), ("c2", "s1"), ("c3", "s2")]:
            rows.append({"group": "0", "level": "C0", "mode": "VID", "clip": clip, "audio_clip": aud,
                         "is_match": int(clip == aud), "same_speaker": int(spk == aspk)})
    pairs = calibration_pairs(rows)
    assert sum(int(r["is_match"]) for r in pairs) == 3
    assert len(pairs) == 6
    for clip in ("c1", "c2", "c3"):
        assert sum(1 for r in pairs if r["clip"] == clip and not r["is_match"]) == 1
