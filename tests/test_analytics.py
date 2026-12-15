"""Small checks of the analytics on made-up data, so they run without the dataset.

    python -m pytest
"""
import numpy as np
import pandas as pd
import pytest

from src.features import shot_soon, time_since_win
from src.match_stats import classify, running_totals
from src.pitch_control import pitch_control
from src.possession import possession
from src.smooth import smooth_positions
from src.threat import add_threat, momentum

FPS = 25


def make_events(*rows: tuple) -> pd.DataFrame:
    """Events from (half, frame, label, team) rows; the player is always number 1."""
    ev = pd.DataFrame(rows, columns=["half", "frame", "label", "team"])
    return ev.assign(match_id=0, player_id=1)


def track(x: np.ndarray, frames: np.ndarray) -> pd.DataFrame:
    """One player running along y = 0 in the first half."""
    return pd.DataFrame({"player_id": 1, "half": 1, "frame": frames, "x_m": x, "y_m": 0.0})


def test_smoothing_recovers_speed_from_grid_positions():
    frames = np.arange(1, 101)
    on_grid = np.round(5 * frames / FPS / 1.05) * 1.05   # 5 m/s, rounded like the dataset
    speed = smooth_positions(track(on_grid, frames), 25, 2, FPS, 12)["speed"]
    assert speed[12:-12].to_numpy() == pytest.approx(5, abs=0.6)


def test_smoothing_does_not_reach_across_a_gap():
    frames = np.r_[1:51, 101:151]
    x = np.where(frames <= 50, 0.0, 40.0)   # stands still, leaves, comes back 40 m away
    out = smooth_positions(track(x, frames), 25, 2, FPS, 12)
    assert out["speed"].to_numpy() == pytest.approx(0, abs=1e-3)
    assert out["x_m"].to_numpy() == pytest.approx(x, abs=1e-3)


def test_impossible_speed_keeps_the_row_without_a_speed():
    frames = np.arange(1, 51)
    out = smooth_positions(track(20 * frames / FPS, frames), 25, 2, FPS, 12)   # 20 m/s
    assert len(out) == 50
    assert out["speed"].isna().all() and out["x_m"].notna().all()


def test_pitch_control_splits_halfway_between_two_players():
    players = pd.DataFrame({"half": 1, "frame": 1, "team": ["A", "B"], "x_m": [-10.0, 30.0], "y_m": 0.0})
    out = pitch_control(players, 105, 68, 1)
    assert out["control_a"][0] == pytest.approx((10 + 52.5) / 105)   # the border is at x = 10
    assert out["control_a"][0] + out["control_b"][0] == pytest.approx(1)


def test_possession_changes_with_the_other_team_and_stops_when_the_ball_is_dead():
    events = make_events((1, 1, "PASS", "A"), (1, 3, "PASS", "B"), (1, 5, "OUT", "A"), (1, 7, "THROW IN", "A"))
    ball = pd.DataFrame({"half": 1, "frame": range(1, 9), "status": [1, 1, 2, 2, 2, 2, 1, 0]})
    held = possession(events, ball, pd.DataFrame(), ["OUT", "GOAL"], 0)["possession"]
    assert held.astype(object).where(held.notna(), "-").tolist() == ["A", "A", "B", "B", "-", "-", "A", "-"]


def test_expected_threat_of_each_outcome():
    events = make_events(
        (1, 10, "PASS", "A"),     # team A plays on: 0.3 - 0.1
        (1, 20, "DRIVE", "A"),    # team A shoots: 1 - 0.3
        (1, 30, "SHOT", "A"),     # no xT of its own
        (1, 40, "PASS", "B"),     # team A wins the ball: 0 - 0.2
        (1, 50, "PASS", "A"),     # nothing for 15 s: 0 - 0.1
        (1, 500, "PASS", "A"),    # the half ends: 0 - 0.4
        (2, 10, "PASS", "A"))     # the match ends: 0 - 0.5
    before = pd.Series({0: .1, 1: .3, 3: .2, 4: .1, 5: .4, 6: .5})
    out = add_threat(events, before, pd.Series({1: 600, 2: 700}), ["SHOT", "GOAL"], 15 * FPS)
    assert out["xt"].tolist() == pytest.approx([.2, .7, -.2, -.1, -.4, -.5])
    assert out["counted_frame"].tolist() == [20, 30, 50, 500, 600, 700]


def test_momentum_counts_gains_only_and_only_inside_the_window():
    threat = pd.DataFrame({"team": ["A", "A", "B"], "half": 1, "counted_frame": [3, 4, 3], "xt": [.5, -.2, .9]})
    assert momentum(threat, "A", 1, 8, 3).tolist() == pytest.approx([0, 0, .5, .5, .5, 0, 0, 0])


def test_shot_label_needs_the_same_team_half_and_ten_seconds():
    events = make_events((1, 1, "PASS", "A"), (1, 100, "PASS", "A"), (1, 110, "PASS", "B"), (1, 350, "SHOT", "A"),
                         (1, 360, "PASS", "A"), (2, 1, "SHOT", "A"))
    soon = shot_soon(events, events["label"] == "SHOT", 10 * FPS)
    assert soon[events["label"] == "PASS"].tolist() == [False, True, False, False]


def test_time_since_win_restarts_and_never_uses_later_events():
    events = make_events((1, 0, "PASS", "A"), (1, 50, "PASS", "A"), (1, 75, "PASS", "B"), (1, 100, "THROW IN", "B"),
                         (1, 125, "PASS", "B"), (1, 600, "PASS", "B"), (2, 650, "PASS", "B"))
    full = time_since_win(events, FPS, 15)
    assert full.tolist() == [0, 2, 0, 0, 1, 0, 0]
    for n in range(1, len(events)):
        assert time_since_win(events[:n], FPS, 15).tolist() == full[:n].tolist()


def test_a_pass_counts_as_completed_only_once_a_teammate_has_played_the_ball():
    events = make_events((1, 2, "PASS", "A"), (1, 5, "PASS", "A"), (1, 7, "PASS", "B"))
    ball = pd.DataFrame({"half": 1, "frame": range(1, 10), "status": 1})
    nobody = pd.DataFrame({"role": ["player"], "player_id": [1], "team": ["A"]})
    a = running_totals(classify(events, ball, nobody, 0, FPS), 1, np.arange(1, 10))["A"]
    assert a["passes"].tolist() == [0, 1, 1, 1, 2, 2, 2, 2, 2]
    assert a["pass_accuracy"].tolist() == [0, 0, 0, 0, 100, 100, 50, 50, 50]
