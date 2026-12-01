"""Evaluation metrics (plan v6, section 06). Pure NumPy so they can be checked by hand.

Sign convention from constants.py: e = tau_hat - tau (seconds); e > 0 means the audio leads.
Every function takes plain arrays, one entry per example, so the same code scores
every method (B0, B1, B2b, M1) on every mode and level.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, Optional, Sequence

import numpy as np

from .. import constants as C


def offset_metrics(e_s: Sequence[float]) -> Dict[str, float]:
    """Offset error and sync accuracy for matching examples.

    MAE, median and P90 of |e| (ms and frames); Acc@1f (|e| <= 40 ms, primary),
    Acc@2f (|e| <= 80 ms); within EBU R37 (-60 ms <= e <= +40 ms); mean signed error (bias).
    A small tolerance (1e-6 s) keeps an error of exactly one frame inside Acc@1f.
    """
    e = np.asarray(e_s, float)
    if e.size == 0:
        return {"n": 0}
    a = np.abs(e) * 1000.0
    eps = 1e-3   # ms
    return {
        "n": int(e.size),
        "acc1f": float(np.mean(a <= C.TOL_PRIMARY_FRAMES * C.FRAME_MS + eps)),
        "acc2f": float(np.mean(a <= C.TOL_SECONDARY_FRAMES * C.FRAME_MS + eps)),
        "acc5f": float(np.mean(a <= 5 * C.FRAME_MS + eps)),          # (24 Nov) the professor's Acc@5f
        "ebu_r37": float(np.mean((e * 1000 >= C.EBU_R37_MS[0] - eps) & (e * 1000 <= C.EBU_R37_MS[1] + eps))),
        "mae_ms": float(a.mean()),
        "median_ms": float(np.median(a)),
        "p90_ms": float(np.percentile(a, 90)),
        "mae_frames": float(a.mean() / C.FRAME_MS),
        "bias_ms": float(e.mean() * 1000),
    }


def signed_error_hist(e_s: Sequence[float], max_frames: int = 5):
    """Histogram of e in whole frames from -max_frames..+max_frames; the outer bins
    collect everything beyond. Shows lead/lag bias."""
    f = np.clip(np.round(np.asarray(e_s, float) / C.FRAME_S), -max_frames, max_frames).astype(int)
    edges = np.arange(-max_frames, max_frames + 1)
    return edges, np.array([(f == k).sum() for k in edges])


def ranks_of_true(scores: np.ndarray, true_idx: Sequence[int]) -> np.ndarray:
    """scores [N, M]: each query's score for each of M candidate files (higher = better).
    Returns the 1-based rank of the true file per query. Ties count against the true file
    (rank = 1 + number of candidates scoring >= it, other than itself)."""
    s = np.asarray(scores, float)
    t = np.asarray(true_idx, int)
    st = s[np.arange(len(s)), t]
    return 1 + (s >= st[:, None]).sum(1) - 1


def top1_mrr(ranks: Sequence[int]) -> Dict[str, float]:
    r = np.asarray(ranks, float)
    return {"n": int(r.size), "top1": float(np.mean(r == 1)), "mrr": float(np.mean(1.0 / r))}


def rejection_rates(accepted: Sequence[bool], is_match: Sequence[bool]) -> Dict[str, float]:
    """No-match rejection rate (wrong-audio pairs not accepted) and false rejection rate
    (right-audio pairs not accepted)."""
    acc = np.asarray(accepted, bool)
    m = np.asarray(is_match, bool)
    return {"no_match_rejection": float(np.mean(~acc[~m])) if (~m).any() else float("nan"),
            "false_rejection": float(np.mean(~acc[m])) if m.any() else float("nan"),
            "n_match": int(m.sum()), "n_no_match": int((~m).sum())}


def reliability_bins(prob: Sequence[float], correct: Sequence[bool], n_bins: int = 10):
    """Equal-width bins on [0, 1]. Returns rows (lo, hi, count, mean_prob, accuracy)."""
    p = np.asarray(prob, float)
    y = np.asarray(correct, float)
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    rows = []
    for b in range(n_bins):
        sel = idx == b
        n = int(sel.sum())
        rows.append((b / n_bins, (b + 1) / n_bins, n, float(p[sel].mean()) if n else float("nan"),
                     float(y[sel].mean()) if n else float("nan")))
    return rows


def ece(prob: Sequence[float], correct: Sequence[bool], n_bins: int = 10) -> float:
    """Expected calibration error, 10 equal-width bins: sum_b (n_b / N) |acc_b - conf_b|."""
    p = np.asarray(prob, float)
    if p.size == 0:
        return float("nan")
    return float(sum(n / p.size * abs(acc - conf) for _, _, n, conf, acc in reliability_bins(p, correct, n_bins) if n))


def coverage_precision_curve(conf: Sequence[float], correct: Sequence[bool]):
    """Sort by confidence, highest first. For each cut-off k: threshold = conf of the k-th
    example, coverage = k / N, precision = correct among the top k / k."""
    c = np.asarray(conf, float)
    y = np.asarray(correct, float)
    order = np.argsort(-c, kind="stable")
    cs, ys = c[order], y[order]
    k = np.arange(1, len(c) + 1)
    return cs, k / len(c), np.cumsum(ys) / k


def threshold_for_precision(conf: Sequence[float], correct: Sequence[bool], target: float = 0.95,
                            min_accepted: int = 20) -> float:
    """Lowest threshold whose accepted set (conf >= threshold) reaches the target precision,
    with at least min_accepted examples. Fitted on Calib only. Returns +inf if none does
    (then everything goes to manual review, the plan's fallback)."""
    th, cov, prec = coverage_precision_curve(conf, correct)
    ok = (prec >= target) & (np.arange(1, len(th) + 1) >= min_accepted)
    # the accepted set must include every example tied at the threshold
    last_of_tie = np.r_[th[1:] != th[:-1], True]
    ok &= last_of_tie
    return float(th[np.flatnonzero(ok).max()]) if ok.any() else float("inf")


def precision_coverage_at(conf: Sequence[float], correct: Sequence[bool], threshold: float) -> Dict[str, float]:
    c = np.asarray(conf, float)
    y = np.asarray(correct, bool)
    acc = c >= threshold
    return {"threshold": float(threshold), "coverage": float(acc.mean()) if c.size else float("nan"),
            "precision": float(y[acc].mean()) if acc.any() else float("nan"), "n_auto": int(acc.sum())}


def mcnemar(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> Dict[str, float]:
    """McNemar's test on paired per-example correctness. b01 = only B right, b10 = only A right.
    Exact two-sided binomial p-value (fine for any n; equals the mid-sized chi-square for large n)."""
    a = np.asarray(a_correct, bool)
    b = np.asarray(b_correct, bool)
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    n = n10 + n01
    if n == 0:
        return {"a_only": 0, "b_only": 0, "p": 1.0}
    k = min(n10, n01)
    # P(X <= k) for X ~ Bin(n, 0.5), doubled, in log space for large n
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2) for i in range(k + 1)]
    m = max(logs)
    tail = math.exp(m) * sum(math.exp(x - m) for x in logs)
    return {"a_only": n10, "b_only": n01, "p": float(min(1.0, 2 * tail))}


def bootstrap_ci(stat: Callable[[np.ndarray], float], n: int, clusters: Optional[Sequence] = None,
                 n_boot: int = 1000, alpha: float = 0.05, seed: int = 0) -> Dict[str, float]:
    """Percentile bootstrap interval for stat(indices).

    clusters: one id per example (speaker / actor / scene). When given, whole clusters are
    resampled (the plan's cluster bootstrap over actors), so clips of one speaker are not
    treated as independent. stat receives an index array into the examples.
    """
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    point = float(stat(idx))
    if clusters is None:
        groups = [np.array([i]) for i in idx]
    else:
        cl = np.asarray(clusters)
        groups = [idx[cl == u] for u in np.unique(cl)]
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(len(groups), size=len(groups))
        vals.append(stat(np.concatenate([groups[g] for g in pick])))
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"point": point, "lo": float(lo), "hi": float(hi), "n_clusters": len(groups), "n_boot": n_boot}


def acc_diff_ci(a_correct: Sequence[bool], b_correct: Sequence[bool], clusters: Optional[Sequence] = None,
                n_boot: int = 1000, seed: int = 0) -> Dict[str, float]:
    """Bootstrap interval of Acc(A) - Acc(B) on the same examples (paired)."""
    a = np.asarray(a_correct, float)
    b = np.asarray(b_correct, float)
    return bootstrap_ci(lambda i: a[i].mean() - b[i].mean(), len(a), clusters, n_boot, seed=seed)
