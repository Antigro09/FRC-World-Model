import math
from random import Random

import pytest

from frc_world_model.fuel_motion import HORIZONS, FuelTracker, Hit, rank, roll


def observed(tracker, t, x, y=0):
    return tracker.step(t, [Hit(x, y, 0.015, 0)])[0]


def test_drag_clamps_and_sign():
    assert roll(1, 2, -0.5, 0, 1, 0.5) == roll(1, 2, -0.5, 0, 1, 8) == (0.875, 2.0)
    assert roll(1, 2, 0, 0.5, 0, 3) == (1, 3.5)
    with pytest.raises(ValueError):
        roll(1, 2, 3, 4, 0.1, -1)


def test_roll_and_reacquisition():
    tracker = FuelTracker()
    for k in range(17):
        t = k * 0.04
        tr = observed(tracker, t, 2 + 1.5 * t - 0.4 * t * t)
    assert tr["vx"] == pytest.approx(1.5 - 0.8 * t, abs=0.05)
    assert tr["drag"] == pytest.approx(0.8, abs=0.08)
    assert [q[0] for q in tr["future"]] == list(HORIZONS)
    assert tr["future"][2][1] == pytest.approx(
        2 + 1.5 * (t + 0.5) - 0.4 * (t + 0.5) ** 2, abs=0.04
    )
    assert rank([tr])
    hidden = tracker.step(0.84, [])[0]
    assert (
        hidden["x"] > tr["x"]
        and hidden["sigma"] > tr["sigma"]
        and hidden["vx"] < tr["vx"]
    )
    assert hidden["index"] is None and not rank([hidden])
    recovered = observed(tracker, 0.88, 2 + 1.5 * 0.88 - 0.4 * 0.88**2)
    assert recovered["id"] == tr["id"] and not rank([recovered])
    assert tracker.step(1.4, []) == []


def test_rest_and_launch():
    rng = Random(4)
    tracker = FuelTracker()
    for k in range(25):
        tr = observed(tracker, k * 0.04, 2 + rng.uniform(-0.01, 0.01))
    assert tr["vx"] == 0 and abs(tr["x"] - 2) < 0.01
    for k in range(6):
        tr = observed(tracker, 1 + k * 0.04, 2 + k * 0.04 * 1.6)
    assert tr["vx"] > 1.2


def test_many_no_cap_unique_assignment():
    tracker = FuelTracker()
    for i in range(10):
        hits = [Hit(1 + j * 0.3, 0.2, 0.01, j) for j in range(80)]
        tracks = tracker.step(i * 0.04, hits[::-1] if i % 2 else hits)
    assert len(tracks) == 80
    assert len({t["index"] for t in tracks}) == 80
    choices = rank(tracks)
    assert sorted(i for c in choices for i in c["ids"]) == list(range(1, 81))


def test_gaps_epochs_invalid():
    f = FuelTracker()
    first = observed(f, 0, 1)
    assert not rank([first])
    with pytest.raises(ValueError):
        observed(f, 0, 1)
    with pytest.raises(ValueError):
        Hit(0, math.nan, 0.01, 0)
    f.reset()
    assert observed(f, 0, 1)["id"] != first["id"]
    with pytest.raises(ValueError):
        FuelTracker(-0.5)


def test_cluster_reward_vs_distance():
    f = FuelTracker()
    for k in range(6):
        tracks = f.step(
            k * 0.04,
            [
                Hit(x, y, 0.01, j)
                for j, (x, y) in enumerate(
                    [(1.2, 0), (2.9, 0.3), (3, 0.1), (3.1, 0.45)]
                )
            ],
        )
    assert len(rank(tracks)[0]["ids"]) == 3
    assert rank(tracks, (1.1, 0))[0]["ids"] == [1]


def test_glide_to_roll_to_rest_uses_only_past_measurements():
    tracker = FuelTracker()
    for i in range(26):
        tr = observed(tracker, i / 25, 1 + i / 25)
    assert tr["model"] == "velocity"
    assert tr["drag"] == 0
    assert tr["future"][-1][1] == pytest.approx(3.0)
    for i in range(1, 81):
        dt = i / 25
        x, _ = roll(2, 0, 1, 0, 0.5, dt)
        tr = observed(tracker, 1 + dt, x)
        if i == 30:
            assert tr["model"] == "friction"
            assert tr["drag"] == pytest.approx(0.5, abs=0.015)
            assert tr["future"][-1][1] == pytest.approx(3, abs=0.01)
    assert tr["model"] == "rest"
    assert tr["future"][-1][1] == pytest.approx(3)


def test_missed_preview_frame_and_inconsistent_return():
    tracker = FuelTracker()
    for i in range(9):
        tr = observed(tracker, i / 10, 1 + i / 10)
    assert tracker.step(0.9, [])[0]["index"] is None
    recovered = observed(tracker, 1.0, 2)
    assert recovered["id"] == tr["id"] and recovered["samples"] == 10
    assert recovered["model"] == "velocity"
    jump = observed(tracker, 1.2, 2.45)
    assert jump["samples"] == 1 and jump["model"] == "acquiring"
    assert not rank([jump])


def test_simultaneous_glide_and_braking_with_reordered_hits():
    tracker = FuelTracker()
    for i in range(26):
        t = i / 25
        hits = [Hit(1, t, 0.05, 0), Hit(2, 1 - 1.5 * t + 0.45 * t * t, 0.05, 1)]
        tracks = tracker.step(t, hits if i % 2 == 0 else hits[::-1])
    glide, braking = sorted(tracks, key=lambda tr: tr["x"])
    assert glide["id"] != braking["id"]
    assert glide["model"] == "velocity" and glide["vy"] == pytest.approx(1)
    assert braking["model"] == "friction"
    assert braking["drag"] == pytest.approx(0.9, abs=0.015)
    assert braking["vy"] == pytest.approx(-0.6, abs=0.015)


def test_reversal_forgets_previous_direction():
    tracker = FuelTracker()
    for i in range(25):
        t = i / 20
        tr = observed(tracker, t, 2 - abs(t - 1))
    assert tr["vx"] < -0.8 and tr["future"][0][1] < tr["x"]
