import math

import pytest

from frc_world_model.fuel_acceleration import accelerated_record
from frc_world_model.fuel_motion import HORIZONS, Hit, Track, rank, roll


def observed(distance, count=15, direction=(1.0, 0.0), times=None):
    track = Track(1)
    for t in times if times is not None else [i / 20 for i in range(count)]:
        d = distance(t)
        track.add(t, Hit(2 + direction[0] * d, direction[1] * d, 0.012, 1), 0.65)
    return track


@pytest.mark.parametrize("direction", [(1.0, 0.0), (-1.0, 0.0), (0.6, -0.8)])
def test_signed_braking_stops_without_reversal_in_every_direction(direction):
    track = observed(lambda t: t - 0.5 * t * t, direction=direction)
    before = track.record(0.7)
    r = accelerated_record(track, 0.7)
    assert track.record(0.7) == before
    assert r["model"] == "braking"
    assert r["acceleration"] == pytest.approx(-1, abs=0.01)
    assert r["acceleration_sigma"] > 0
    assert r["stop_time"] == pytest.approx(0.3, abs=0.01)
    assert r["stop_xy"] == pytest.approx(
        (2 + 0.5 * direction[0], 0.5 * direction[1]), abs=0.005
    )
    assert not r["stop_prior"]
    assert [p[0] for p in r["future"]] == list(HORIZONS)
    assert all(p[1:3] == r["stop_xy"] for p in r["future"][1:])
    hidden = accelerated_record(track, 0.86)
    assert hidden["stop_time"] == pytest.approx(r["stop_time"] - 0.16)
    assert hidden["stop_xy"] == r["stop_xy"]
    assert hidden["index"] is None and not rank([hidden])
    stopped = accelerated_record(track, 1.08)
    assert stopped["stop_time"] == 0 and stopped["vx"] == stopped["vy"] == 0
    assert [stopped["x"], stopped["y"]] == r["stop_xy"]


def test_positive_impulse_is_brief_then_rolls_with_surface_drag():
    track = observed(lambda t: t + 0.25 * t * t)
    t = 0.7
    r = accelerated_record(track, t)
    assert r["model"] == "accelerating"
    assert r["acceleration"] == pytest.approx(0.5, abs=0.02)
    assert r["stop_prior"]
    at_release = r["vx"] + 0.05 * r["acceleration"]
    assert r["stop_time"] == pytest.approx(0.05 + at_release / 0.65)
    displacement = (
        0.025 * (r["vx"] + at_release) + 0.95 * at_release - 0.5 * 0.65 * 0.95**2
    )
    assert r["future"][-1][1] == pytest.approx(r["x"] + displacement)
    coast = accelerated_record(track, t + 0.16)
    assert coast["model"] == "friction"
    assert coast["vx"] == pytest.approx(at_release - 0.11 * 0.65)
    assert coast["x"] == pytest.approx(r["future"][0][1])
    assert coast["stop_xy"] == r["stop_xy"]
    glide = accelerated_record(track, t, default_drag=0)
    assert glide["stop_time"] is glide["stop_xy"] is None
    assert glide["future"][-1][1] > r["future"][-1][1]


def test_unknown_and_constant_speed_do_not_invent_stopping_points():
    short = observed(lambda t: t, count=4)
    r = accelerated_record(short, 0.15 + 1e-8)
    assert r["acceleration"] is r["stop_time"] is r["stop_xy"] is None
    assert r["future"] == short.record(0.15 + 1e-8)["future"]
    tr = observed(lambda t: t)
    r = accelerated_record(tr, 0.7)
    assert r["model"] == "velocity"
    assert r["stop_time"] is None and r["future"] == tr.record(0.7)["future"]
    still = observed(lambda t: 0.002 * math.sin(t * 20))
    r = accelerated_record(still, 0.7)
    assert r["model"] == "rest" and r["stop_time"] == r["acceleration"] == 0


def test_damping_does_not_reverse_and_improves_a_known_variable_drag_roll():
    k, c, v = 0.65, 0.4, 2.0
    stop = math.log1p(k * v / c) / k

    def physical(t):
        dt = min(stop, t)
        return -(v + c / k) * math.expm1(-k * dt) / k - c * dt / k

    tr = observed(physical, count=21)
    r = accelerated_record(tr, 1)
    assert r["damping"] > 0 and r["acceleration"] < 0
    truth = 2 + physical(2)
    assert abs(r["future"][-1][1] - truth) < abs(tr.record(1)["future"][-1][1] - truth)
    xs = [r["x"], *[p[1] for p in r["future"]], r["stop_xy"][0]]
    assert xs == sorted(xs)
    later = accelerated_record(tr, 1.16)
    assert later["x"] == pytest.approx(xs[1])
    assert later["stop_xy"] == r["stop_xy"]
    assert later["acceleration"] > r["acceleration"]


def test_recent_braking_after_glide_and_irregular_samples():
    start = 0.8

    def distance(t):
        return t if t < start else roll(start, 0, 1, 0, 1.3, t - start)[0]

    times = [i / 20 for i in range(27) if i not in (5, 10, 21)]
    tr = observed(distance, times=times)
    r = accelerated_record(tr, 1.3)
    target = 2 + distance(2.3)
    assert r["acceleration"] < 0
    assert abs(r["future"][-1][1] - target) < abs(
        tr.record(1.3)["future"][-1][1] - target
    )


def test_gap_resets_and_invalid_arguments():
    tr = observed(lambda t: t + 0.25 * t * t)
    tr.add(1.1, Hit(2, 0, 0.01, 0), 0.65)
    assert accelerated_record(tr, 1.1)["acceleration"] is None
    for t in (0.0, math.inf, math.nan):
        with pytest.raises(ValueError):
            accelerated_record(tr, t)
    with pytest.raises(ValueError):
        accelerated_record(Track(4), 0.0)
    with pytest.raises(ValueError):
        accelerated_record(tr, 1.1, -1)
