"""Regressions for the opt-in release-aware forecast on direct rolling observations."""

import math
from copy import deepcopy

import pytest

from frc_world_model.fuel_acceleration import accelerated_record
from frc_world_model.fuel_forecast import forecast_record
from frc_world_model.fuel_motion import HORIZONS, Hit, Track, rank

IRREGULAR = (0.0, 0.043, 0.1, 0.14, 0.2, 0.29, 0.35, 0.413, 0.47)


def pushed(t):
    return 0.3 * min(t, 0.1) + 1.3 * max(0.0, t - 0.1)


def observed(distance=pushed, n=12, direction=(1.0, 0.0), times=None):
    track = Track(9)
    for t in times if times is not None else (i / 20 for i in range(n)):
        d = distance(t)
        track.add(t, Hit(2 + direction[0] * d, -0.15 + direction[1] * d, 0.02, 1), 0.65)
    return track


@pytest.mark.parametrize(
    "n, phase", [(4, "short"), (5, "launch"), (9, "release"), (15, "release")]
)
def test_forecast_is_read_only_and_anchored_to_last_observation(n, phase):
    track = observed(n=n)
    t = track.history[-1][0]
    frozen = deepcopy(vars(track))
    initial = forecast_record(track, t)
    assert initial["phase"] == phase
    assert initial["index"] == 1 and initial["stop_prior"]
    assert [p[0] for p in initial["future"]] == list(HORIZONS)
    for dt, x, y, _ in initial["future"]:
        later = forecast_record(track, t + dt)
        assert [later["x"], later["y"]] == pytest.approx([x, y])
        assert later["stop_time"] == pytest.approx(max(0, initial["stop_time"] - dt))
        assert later["stop_xy"] == initial["stop_xy"]
        assert later["index"] is None and not rank([later])
    assert vars(track) == frozen
    assert forecast_record(track, t) == initial


@pytest.mark.parametrize(
    "n, old", [(9, "accelerating"), (14, "accelerating"), (15, "velocity")]
)
def test_release_uses_the_recent_speed_and_limits_past_launch_travel(n, old):
    track = observed(n=n)
    t = track.history[-1][0]
    before = accelerated_record(track, t)
    after = forecast_record(track, t)
    assert before["model"] == old
    assert after["phase"] == "release" and after["model"] == "friction"
    assert 0 < after["vx"] <= 1.3 + 1e-8
    assert after["acceleration"] == -after["drag"] < 0
    assert after["future"][-1][1] < before["future"][-1][1]


def test_irregular_cadence_distinguishes_release_from_continuing_acceleration():
    t = IRREGULAR[-1]
    released = observed(times=IRREGULAR)
    pushing = observed(distance=lambda s: s + 0.4 * s**2, times=IRREGULAR)
    assert forecast_record(released, t)["phase"] == "release"
    assert forecast_record(released, t)["vx"] == pytest.approx(1.3)
    assert forecast_record(pushing, t) == accelerated_record(pushing, t)
    assert forecast_record(pushing, t)["acceleration"] > 0


@pytest.mark.parametrize("direction", [(-1, 0), (0.6, -0.8), (0, 1)])
def test_surface_stop_rotates_with_motion_and_never_reverses(direction):
    track = observed(n=12, direction=direction)
    t = track.history[-1][0]
    r = forecast_record(track, t, default_drag=1.0)
    speed = math.hypot(r["vx"], r["vy"])
    assert r["stop_prior"] and r["acceleration_sigma"] is None
    assert r["stop_time"] == pytest.approx(speed / r["drag"])
    distance = speed * r["stop_time"] / 2
    assert r["stop_xy"] == pytest.approx(
        (r["x"] + direction[0] * distance, r["y"] + direction[1] * distance)
    )
    stopped = forecast_record(track, t + r["stop_time"] + 1, default_drag=1.0)
    assert stopped["model"] == "rest"
    assert (
        stopped["vx"]
        == stopped["vy"]
        == stopped["acceleration"]
        == stopped["stop_time"]
        == 0
    )
    assert all(p[1:3] == r["stop_xy"] for p in stopped["future"])


def test_zero_surface_resistance_gives_an_unbounded_glide_after_release():
    track = observed()
    t = track.history[-1][0]
    r = forecast_record(track, t, default_drag=0)
    assert r["phase"] == "release" and r["model"] == "velocity"
    assert not r["stop_prior"] and r["stop_time"] is r["stop_xy"] is None
    for dt, x, y, _ in r["future"]:
        assert x == pytest.approx(r["x"] + r["vx"] * dt)
        assert y == pytest.approx(r["y"] + r["vy"] * dt)


@pytest.mark.parametrize(
    "distance, model",
    [
        (lambda t: 0.0, "rest"),
        (lambda t: t, "velocity"),
        (lambda t: 1.7 * t - 0.6 * t**2, "braking"),
    ],
)
def test_established_rest_glide_and_braking_preserve_current_fit(distance, model):
    track = observed(distance=distance, n=15)
    assert accelerated_record(track, 0.7)["model"] == model
    for t in (0.7, 0.85):
        assert forecast_record(track, t) == accelerated_record(track, t)


def test_timestamp_history_and_drag_validation():
    track = observed()
    with pytest.raises(ValueError):
        forecast_record(Track(1), 0)
    for t in (0.1, math.inf, math.nan):
        with pytest.raises(ValueError):
            forecast_record(track, t)
    for drag in (-0.1, 3.1, math.nan, math.inf):
        with pytest.raises(ValueError):
            forecast_record(track, 0.6, default_drag=drag)
