"""Calibrated confidence and the auto / review / no_match decision (plan v6, sections 01 and 04).

Confidence = P(right file AND |e| <= tol_frames frames), from a logistic regression fitted on Calib only.
(tol_frames = 1, i.e. 40 ms, until 28 Nov; the professor then asked for an 80 ms window of error, tol_frames = 2.
The value is saved in the calibrator, so a file says which window its confidence refers to.)
M1 features: the head's match probability and offset-class probability (as logits), the margin to
the next candidate, clip length, face coverage, and SyncNet's distance margin (median minus minimum of
the same file's distance curve; added 30 Oct because on Val it ranked the right file better than the
head alone). M1 also gets a second logistic model, P(right file), from the same features, used for
match = yes / no. Baselines get a model of the same form on their own scores (SyncNet (b):
median-minus-min distance; GCC-PHAT: peak-to-sidelobe ratio), so every method has the same tuning
budget, as the plan requires.

Decision for one clip and one audio file:
  match_probability < theta_nomatch         -> no_match (clearly not this audio)
  match_probability >= theta_match and confidence >= theta (95 % precision on Calib) -> auto
  otherwise                                 -> review
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import metrics as M

# column holding each method's offset error in evaluate.py's CSV. (Until 31 Oct the baselines were
# looked up as "syncnet_b_err_s" / "gcc_phat_err_s", which don't exist: their target was all zeros,
# so their fitted confidence was ~0 and they never auto-synced. Found with the 31 Oct review.)
ERR_KEY = {"m1": "m1_err_s", "syncnet_b": "b_err_s", "gcc_phat": "g_err_s"}

FEATURES = {
    "m1": ("logit_match", "logit_offset", "margin", "log_len", "face_cov", "b_conf"),
    # (23 Nov, step 20h) + agreement between the face model's offset and SyncNet-alone's offset. Two different
    # estimates that land on the same offset are much more often right than either one alone.
    "m1_agree": ("logit_match", "logit_offset", "margin", "log_len", "face_cov", "b_conf", "agree1", "log_gap"),
    "syncnet_b": ("b_conf", "log_len"),
    "gcc_phat": ("g_psr", "log_len"),
}


def _logit(p, eps=1e-4):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


def _gap_frames(r) -> float:
    """|face-model offset - SyncNet-alone offset| in frames (the tool and evaluate.py both give these)."""
    if r.get("m1_tau_s") in (None, "") or r.get("b_tau_s") in (None, ""):
        raise KeyError("the m1_agree features need m1_tau_s and b_tau_s in every row")
    return abs(float(r["m1_tau_s"]) - float(r["b_tau_s"])) / 0.04


def feature_matrix(rows: Sequence[Dict], method: str, features: Optional[str] = None) -> np.ndarray:
    """rows: prediction records (dicts) from scripts/evaluate.py. features: a key of FEATURES
    (default: the method's own set)."""
    names = FEATURES[features or method]
    out = []
    for r in rows:
        f = {"logit_match": _logit(float(r["m1_match_p"])), "logit_offset": _logit(float(r["m1_offset_p"])),
             "margin": float(r["m1_margin"]), "log_len": np.log(max(1e-3, float(r["video_s"]))),
             "face_cov": float(r.get("face_cov") or 1.0), "b_conf": float(r.get("b_conf") or 0.0),
             "g_psr": float(r.get("g_psr") or 0.0)}
        if "agree1" in names:
            gap = _gap_frames(r)
            f["agree1"] = float(gap <= 1.0 + 1e-6)
            f["log_gap"] = float(np.log1p(min(gap, 50.0)))
        out.append([f[k] for k in names])
    return np.asarray(out, float)


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-2, iters: int = 50):
    """Newton / IRLS logistic regression with a small L2 penalty (not on the bias).
    Features are standardised first; returns (mean, std, weights incl. bias)."""
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    w = np.zeros(Z.shape[1])
    reg = np.full(Z.shape[1], l2)
    reg[0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Z @ w))
        g = Z.T @ (p - y) + reg * w
        H = (Z * (p * (1 - p))[:, None]).T @ Z + np.diag(reg) + 1e-9 * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return mu, sd, w


@dataclass
class Calibrator:
    method: str
    mean: List[float] = field(default_factory=list)
    std: List[float] = field(default_factory=list)
    w: List[float] = field(default_factory=list)
    theta: float = float("inf")          # confidence threshold for auto (Calib, target precision)
    theta_match: float = 0.5             # match-probability threshold for match = yes (Calib)
    theta_nomatch: Optional[float] = None  # below it: clearly no match (Calib: <= 5 % of true matches);
                                           # between it and theta_match: review. None = theta_match (old files)
    w_match: List[float] = field(default_factory=list)   # M1: logistic weights for P(right file)
    target_precision: float = 0.95
    fitted_on: str = ""
    features: str = ""                   # key of FEATURES; "" = the method's own set (files before 23 Nov)
    tol_frames: int = 1                  # (28 Nov) "right" = within this many 40 ms frames (files before 28 Nov: 1)

    def confidence(self, rows: Sequence[Dict]) -> np.ndarray:
        X = feature_matrix(rows, self.method, self.features or None)
        Z = np.c_[np.ones(len(X)), (X - np.asarray(self.mean)) / np.asarray(self.std)]
        return 1 / (1 + np.exp(-Z @ np.asarray(self.w)))

    def match_probability(self, rows: Sequence[Dict]) -> np.ndarray:
        """M1: its own P(right file) model (head outputs + SyncNet's margin), or the head's match
        output for a calibrator saved without one; baselines have no match output, so their
        calibrated confidence plays that role."""
        if self.method == "m1":
            if not self.w_match:
                return np.asarray([float(r["m1_match_p"]) for r in rows])
            X = feature_matrix(rows, self.method, self.features or None)
            Z = np.c_[np.ones(len(X)), (X - np.asarray(self.mean)) / np.asarray(self.std)]
            return 1 / (1 + np.exp(-Z @ np.asarray(self.w_match)))
        return self.confidence(rows)

    def status(self, rows: Sequence[Dict]) -> np.ndarray:
        conf, mp = self.confidence(rows), self.match_probability(rows)
        lo = self.theta_match if self.theta_nomatch is None else self.theta_nomatch
        return np.where(mp < lo, "no_match",
                        np.where((mp >= self.theta_match) & (conf >= self.theta), "auto", "review"))

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path) -> "Calibrator":
        return cls(**json.loads(Path(path).read_text()))

    @property
    def needs_offsets(self) -> bool:
        """True when the features need m1_tau_s and b_tau_s in every row (the m1_agree set)."""
        return "agree1" in FEATURES[self.features or self.method]


def best_match_threshold(match_p: np.ndarray, is_match: np.ndarray) -> float:
    """theta_match maximising balanced accuracy (mean of true-match and true-reject rates) on Calib."""
    cands = np.unique(np.r_[match_p, 0.5])
    best, best_t = -1.0, 0.5
    for t in cands:
        acc = np.asarray(match_p >= t)
        ba = 0.5 * (acc[is_match].mean() + (~acc[~is_match]).mean())
        if ba > best + 1e-12:
            best, best_t = ba, float(t)
    return best_t


def fit_calibrator(rows: Sequence[Dict], method: str, target_precision: float = 0.95,
                   fitted_on: str = "calib", features: str = "", tol_frames: int = 1) -> Calibrator:
    """rows must come from the Calib split. Target: right file and |e| <= tol_frames frames
    (1 = 40 ms, the original window; 2 = 80 ms, the window the professor asked for on 28 Nov)."""
    if any(r.get("split") not in (None, "calib") for r in rows):
        raise ValueError("the confidence model is fitted on Calib rows only")
    ek = ERR_KEY[method]
    tol_s = tol_frames * 0.04 + 1e-6
    y = np.asarray([int(r["is_match"]) == 1 and abs(float(r[ek])) <= tol_s
                    if r.get(ek) not in (None, "") else False for r in rows], float)
    if not y.any():
        print(f"warning: no correct {method} rows in Calib (column {ek}); its confidence will be ~0")
    X = feature_matrix(rows, method, features or None)
    mu, sd, w = fit_logistic(X, y)
    cal = Calibrator(method, mu.tolist(), sd.tolist(), w.tolist(), target_precision=target_precision,
                     fitted_on=fitted_on, features=features, tol_frames=int(tol_frames))
    conf = cal.confidence(rows)
    cal.theta = M.threshold_for_precision(conf, y.astype(bool), target_precision)
    is_match = np.asarray([int(r["is_match"]) == 1 for r in rows])
    if method == "m1" and is_match.any() and (~is_match).any():
        # same standardisation as the confidence model, so one mean/std serves both
        _, _, wm = fit_logistic(X, is_match.astype(float))
        cal.w_match = wm.tolist()
    cal.theta_match = best_match_threshold(cal.match_probability(rows), is_match) if (~is_match).any() else 0.0
    if method == "m1" and is_match.any() and (~is_match).any():
        # "clearly no": at most 5 % of the true matches on Calib fall below it (14 Nov)
        mp = cal.match_probability(rows)
        cal.theta_nomatch = float(min(cal.theta_match, np.quantile(mp[is_match], 0.05)))
    return cal


def calibration_pairs(rows: Sequence[Dict], neg_per_pos: int = 1, seed: int = 0) -> List[Dict]:
    """Each right-file row plus neg_per_pos wrong-file rows of the same video, level and mode
    (half of them from the same speaker when one is available). Used both to fit the confidence
    model on Calib and to score calibration on Val/test, so the share of no-match pairs is fixed
    (50 % with the default) and stated, instead of depending on the group size."""
    rng = np.random.default_rng(seed)
    by_key: Dict[tuple, List[Dict]] = {}
    for r in rows:
        by_key.setdefault((r["group"], r["level"], r["mode"], r["clip"]), []).append(r)
    out = []
    for key in sorted(by_key, key=str):
        rs = by_key[key]
        pos = [r for r in rs if int(r["is_match"]) == 1]
        neg = [r for r in rs if int(r["is_match"]) == 0]
        out += pos
        for _ in range(min(neg_per_pos, len(neg))):
            same = [r for r in neg if int(r["same_speaker"]) == 1]
            other = [r for r in neg if int(r["same_speaker"]) == 0]
            src = same if same and (not other or rng.random() < 0.5) else other
            pick = src[int(rng.integers(len(src)))]
            neg.remove(pick)
            out.append(pick)
    return out


class ModeCalibrator:
    """(24 Nov, step 20m) one calibrator per input mode: CAM (the video has its own sound) and VID (silent video).
    The thresholds of each are fitted on that mode's Calib rows only, so they follow the mode instead of one
    static value. Rows are routed by their "mode" field."""

    def __init__(self, by_mode: Dict[str, Calibrator]):
        self.by_mode = by_mode
        self.method = "m1"
        self.features = "per mode"
        any_cal = next(iter(by_mode.values()))
        self.theta, self.theta_match, self.theta_nomatch = any_cal.theta, any_cal.theta_match, any_cal.theta_nomatch

    def _apply(self, rows, fn):
        out = np.empty(len(rows), dtype=object)
        for mode, cal in self.by_mode.items():
            idx = [i for i, r in enumerate(rows) if r.get("mode") == mode]
            if idx:
                vals = getattr(cal, fn)([rows[i] for i in idx])
                for i, v in zip(idx, vals):
                    out[i] = v
        if any(v is None for v in out):
            raise KeyError(f"rows with a mode not in {sorted(self.by_mode)}")
        return out

    def confidence(self, rows):
        return self._apply(rows, "confidence").astype(float)

    def match_probability(self, rows):
        return self._apply(rows, "match_probability").astype(float)

    def status(self, rows):
        return self._apply(rows, "status").astype(str)

    @classmethod
    def from_json(cls, d: Dict) -> "ModeCalibrator":
        return cls({m: Calibrator(**c) for m, c in d.items()})


def load_face_calibrator(conf_json: Dict, mode: Optional[str] = None):
    """The face model's calibrator from a confidence file: the per-mode one when the file has it
    (with mode given: that mode's Calibrator), else the single pooled one."""
    if "m1_by_mode" in conf_json:
        by = {m: c for m, c in conf_json["m1_by_mode"].items()}
        for m in ("CAM", "VID"):
            by.setdefault(m, conf_json["m1"])          # a mode with too few Calib pairs falls back to the pooled lines
        if mode is not None:
            return Calibrator(**by[mode])
        return ModeCalibrator.from_json(by)
    return Calibrator(**conf_json["m1"])
