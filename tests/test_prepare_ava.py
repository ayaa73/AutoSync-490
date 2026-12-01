import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_ava import plan_runs, runs  # noqa: E402

S, N = "SPEAKING_AUDIBLE", "NOT_SPEAKING"


def test_runs_join_short_pause_on_tracked_face():
    ts = np.arange(0, 3.3, 0.04)
    lab = [S if not (1.5 <= t < 1.8) else N for t in ts]          # 0.3 s pause in the middle
    assert len(runs(ts, lab, 2.0)) == 0                            # without joining: two 1.5 s runs
    (a, b), = runs(ts, lab, 2.0, max_pause_s=0.5)
    assert a == 0 and abs(b - ts[-1]) < 1e-9


def test_runs_never_join_across_a_tracking_gap():
    ts = np.r_[np.arange(0, 1.5, 0.04), np.arange(1.8, 3.3, 0.04)]   # no boxes for 0.3 s (shot change)
    lab = [S] * len(ts)
    assert runs(ts, lab, 2.0, max_pause_s=0.5) == []
    assert len(runs(ts, lab, 1.0, max_pause_s=0.5)) == 2


def test_plan_runs_frames_and_face_size():
    ts = 900 + np.arange(0, 5, 0.04)
    box = [0.4, 0.3, 0.5, 0.5]                                     # 20 % of the height
    lab = {"f:1": [(t, box, S) for t in ts]}
    why = Counter()
    p, = plan_runs(lab, 1280, 720, 22500, 2.0, 10.0, 50, why)
    assert p["f0"] == 0 and p["f1"] == int(np.floor((ts[-1] - 900) * 25))
    assert len(p["sxy"][0]) == p["f1"] - p["f0"] + 1
    assert plan_runs(lab, 1280, 720, 22500, 2.0, 10.0, 200, why) == [] and why["face_too_small"] == 1


def test_label_spellings_are_the_same():
    from prepare_ava import LABEL_ALIASES
    assert LABEL_ALIASES["SPEAKING_AND_AUDIBLE"] == S
