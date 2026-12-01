"""scripts/vote_eval.py: rejoining Val pieces into long tracks, and the paired summary + the rule."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import vote_eval as VE  # noqa: E402


def _piece(vid, track, start, n=125, sid=None):
    return {"source_id": sid or f"wild_{vid}_t{track}_{start}", "speaker": f"{vid}:t{track}", "session": str(start),
            "n_frames": str(n), "group": vid, "dataset": "wild", "split": "val", "status": "ok"}


def test_join_runs_joins_consecutive_pieces_and_splits_at_gaps():
    rows = [_piece("a", 0, s) for s in (0, 125, 250, 375, 500)]              # 20 s, one run
    rows += [_piece("b", 0, 0), _piece("b", 0, 125), _piece("b", 0, 375), _piece("b", 0, 500), _piece("b", 0, 625)]  # gap at 250
    rows += [_piece("c", 1, 0), _piece("c", 1, 125)]                          # 10 s: too short
    runs = VE.join_runs(rows, 300, 750)
    got = {t: [int(p["session"]) for p in pcs] for _, t, pcs in runs}
    assert got == {"a:t0": [0, 125, 250, 375, 500], "b:t0": [375, 500, 625]}


def test_join_runs_is_cut_at_the_maximum_length_and_orders_by_session():
    rows = [_piece("a", 0, s) for s in (750, 0, 625, 125, 250, 500, 375, 875)]   # shuffled, 8 pieces = 40 s
    (rid, track, pcs), = VE.join_runs(rows, 300, 750)
    assert [int(p["session"]) for p in pcs] == [0, 125, 250, 375, 500, 625]      # 30 s


def _row(base_ok, out_ok, mode="VID", level="C2"):
    return {"mode": mode, "level": level, "run": "r", "base_err_s": 0.0 if base_ok else 5.0,
            "out_err_s": 0.0 if out_ok else 5.0, "o15_err_s": 0.0 if out_ok else 5.0, "force_review": 0}


def test_summarize_counts_fixed_and_broken_and_applies_the_rule():
    rows = [_row(1, 1)] * 90 + [_row(0, 1)] * 6 + [_row(1, 0)] * 2 + [_row(0, 0)] * 12          # 110 cases
    s = VE.summarize(rows)
    assert s["n"] == 110 and s["fixed"] == 6 and s["broken"] == 2
    assert abs(s["gain_pts"] - 100 * 4 / 110) < 1e-9
    assert s["keep"] is True


def test_the_rule_fails_on_too_few_cases_a_small_gain_or_too_many_broken():
    few = [_row(0, 1)] * 5 + [_row(1, 1)] * 20
    assert VE.summarize(few)["keep"] is False                                       # 25 < 100 cases
    small = [_row(1, 1)] * 190 + [_row(0, 1)] * 1 + [_row(0, 0)] * 9
    assert VE.summarize(small)["keep"] is False                                     # +0.5 pt
    noisy = [_row(1, 1)] * 150 + [_row(0, 1)] * 6 + [_row(1, 0)] * 4 + [_row(0, 0)] * 40
    s = VE.summarize(noisy)
    assert s["gain_pts"] >= 1.0 and s["fixed"] < 2 * s["broken"] and s["keep"] is False  # fixed 6 < 2 x 4


def test_summarize_counts_the_seconds_away_answers():
    s = VE.summarize([_row(0, 1), _row(0, 0), _row(1, 1)])
    assert s["far_base"] == 2 and s["far_out"] == 1
