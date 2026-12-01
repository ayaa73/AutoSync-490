"""Window voting (inference/vote.py): pure numpy, no SyncNet."""
import numpy as np

from autosync import constants as C
from autosync.inference import vote as V

F = C.FRAME_S


def test_piece_ranges_cover_the_track_and_end_at_its_end():
    n = 25 * 30 - 4                                   # a 30 s track
    r = V.piece_ranges(n)
    assert r[0] == (0, 250) and r[-1][1] == n
    assert all(e - s == 250 for s, e in r)
    assert [s for s, _ in r][:3] == [0, 125, 250]
    assert len(r) == len({s for s, _ in r})            # no duplicate piece


def test_short_tracks_are_not_voted():
    assert V.piece_ranges(25 * 11) == []              # 11 s < 12 s
    assert V.piece_ranges(25 * 12) != []               # 12 s: 3 pieces (10 s, step 5 s, tail moved back)
    assert V.vote_offset(lambda v, a: {"tau_s": 0.0, "match_p": 1.0}, np.zeros((100, 4)), np.zeros((500, 4))) is None


def test_tally_majority_wins_over_a_bigger_total_match_mass():
    t = [1.00, 1.04, 1.02, -9.0, -9.0]                # three pieces near 1.0 s, two at -9 s
    p = [0.5, 0.5, 0.5, 0.99, 0.99]
    r = V.tally(t, p)
    assert abs(r["tau_s"] - 1.02) < 1e-9 and r["support"] == 3 and r["n_pieces"] == 5
    assert abs(r["share"] - 0.6) < 1e-9


def test_tally_tie_goes_to_the_larger_match_mass():
    r = V.tally([2.0, 2.0, -5.0, -5.0], [0.2, 0.2, 0.9, 0.9])
    assert r["tau_s"] == -5.0 and r["support"] == 2


def test_tally_agreement_window_is_two_frames():
    assert V.tally([0.0, 2 * F], [0.5, 0.5])["support"] == 2
    assert V.tally([0.0, 3 * F], [0.5, 0.5])["support"] == 1


def test_vote_offset_converts_each_piece_to_track_time():
    true_tau = 1.2
    starts = []

    def predict(v_piece, a):
        s = int(v_piece[0, 0])                        # the test marks each embedding row with its window index
        starts.append(s)
        return {"tau_s": true_tau + s * F, "match_p": 0.9}      # tau at the piece's own first window

    n = 25 * 30 - 4
    v = np.tile(np.arange(n)[:, None], (1, 3)).astype(float)
    r = V.vote_offset(predict, v, np.zeros((3000, 3)))
    assert r["n_pieces"] == len(starts) == len(V.piece_ranges(n))
    assert abs(r["tau_s"] - true_tau) < 1e-9 and r["share"] == 1.0


def test_vote_ignores_a_minority_of_bad_pieces():
    true_tau, bad = 0.4, -7.3

    def predict(v_piece, a):
        s = int(v_piece[0, 0])
        return {"tau_s": (bad if s == 125 else true_tau) + s * F, "match_p": 0.8}

    n = 25 * 30 - 4
    v = np.tile(np.arange(n)[:, None], (1, 2)).astype(float)
    r = V.vote_offset(predict, v, np.zeros((3000, 2)))
    assert abs(r["tau_s"] - true_tau) < 1e-9 and r["support"] == r["n_pieces"] - 1


def test_combine_keeps_the_normal_answer_when_it_agrees_or_there_is_no_vote():
    voted = {"tau_s": 1.00}
    assert V.combine(1.06, voted) == (1.06, False)     # 1.5 frames apart: agree, the normal answer stays
    assert V.combine(5.0, None) == (5.0, False)


def test_combine_replaces_a_disagreeing_answer_and_forces_review():
    assert V.combine(-13.9, {"tau_s": 1.00}) == (1.0, True)
    assert V.combine(1.0 + 3 * F, {"tau_s": 1.00}) == (1.0, True)


def test_a_12_second_track_is_voted_and_an_11_second_one_is_not():
    assert V.piece_ranges(25 * 12 - 4) != []           # 300 frames = 296 windows
    assert V.piece_ranges(25 * 11 - 4) == []
