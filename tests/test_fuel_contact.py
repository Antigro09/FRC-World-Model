"""No hardware or camera files. Ground truth generated independently of tracking."""

import math

import pytest

from frc_world_model.fuel_contact import ContactTracker, Motion, Surface, collision
from frc_world_model.fuel_motion import FuelTracker, Hit


def test_head_on_momentum_and_time_between_frames():
    t, a, b = collision(Motion(0, 0, 2, 0, 0), Motion(0.4, 0, 0, 0, 0))
    assert t == pytest.approx(0.125)
    assert a.vx + b.vx == pytest.approx(2)
    assert b.vx - a.vx == pytest.approx(0.9)
    assert a.vy == b.vy == 0
    assert math.hypot(a.x - b.x, a.y - b.y) == pytest.approx(0.15)


@pytest.mark.parametrize("offset", [0.04, 0.11, -0.09])
def test_glance_changes_normal_velocity_only(offset):
    a = Motion(0, 0, 1.5, 0, 0)
    b = Motion(0.30, offset, 0, 0, 0)
    _, u, v = collision(a, b)
    assert u.vx + v.vx == pytest.approx(a.vx)
    assert u.vy + v.vy == pytest.approx(0)
    assert v.vy * offset > 0
    assert v.vx * (v.y - u.y) == pytest.approx(v.vy * (v.x - u.x))
    assert u.vx**2 + u.vy**2 + v.vx**2 + v.vy**2 <= a.vx**2


def test_no_hit_for_separated_departing_or_stopped_balls():
    a = Motion(0, 0, 2, 0, 0)
    for b in (
        Motion(0.3, 0.16, 0, 0, 0),
        Motion(-0.22, 0, 0, 0, 0),
        Motion(1, 0, 0, 0, 0),
        a,
    ):
        assert collision(a, b) is None
    assert collision(Motion(0, 0, 0.3, 0, 2), Motion(0.20, 0, 0, 0, 0)) is None
    with pytest.raises(ValueError):
        collision(a, a, restitution=1.1)


def test_fit_on_noiseless_calibration_and_identifiability():
    runs = []
    for speed in (0.6, 1.0, 1.5):
        drag = 0.15 + 0.2 * speed
        runs.append(
            [
                (
                    i / 20,
                    Hit(
                        speed * (i / 20 - 0.5) - drag * (i / 20 - 0.5) ** 2 / 2,
                        0,
                        0.01,
                        1,
                    ),
                )
                for i in range(21)
            ]
        )
    model = Surface.fit(runs)
    assert model.c == pytest.approx(0.15)
    assert model.k == pytest.approx(0.2)
    with pytest.raises(ValueError):
        Surface.fit([runs[0]] * 3)
    with pytest.raises(ValueError):
        Surface(-0.1, 0)


def test_drag_integration_is_composable_and_cannot_reverse():
    m = Motion(0, 0, 0.8, -0.6, 0.15, 0.2)
    p = m.at(0.16).at(0.34)
    assert p.x == pytest.approx(m.at(0.5).x)
    assert p.vy == pytest.approx(m.at(0.5).vy)
    assert m.at(m.stop()) == m.at(50)
    assert m.at(50).vx == m.at(50).vy == 0
    with pytest.raises(ValueError):
        m.at(-1)


def test_hidden_deflection_preserves_identity_and_does_not_add_hits():
    # Head-on with known restitution, both centers disappear for 100 ms.
    tracker = ContactTracker(0)
    for i in range(9):
        t = i * 0.05
        rows = tracker.step(t, [Hit(1 + t, 0, 0.015, 0), Hit(1.60, 0, 0.015, 1)])
    assert rows[0]["contact"][0] == pytest.approx(0.05)
    assert rows[1]["future"][0][1] == pytest.approx(1.60 + 0.725 * 0.11)
    for t in (0.45, 0.50):
        hidden = tracker.step(t, [])
        assert all(r["index"] is None and r["samples"] == 9 for r in hidden)
    for i in range(3):
        t = 0.55 + i * 0.05
        rows = tracker.step(
            t,
            [
                Hit(1.60 + 0.725 * (t - 0.45), 0, 0.015, 0),
                Hit(1.45 + 0.275 * (t - 0.45), 0, 0.015, 1),
            ],
        )
        assert [(r["id"], r["index"]) for r in rows] == [(1, 1), (2, 0)]
    assert rows[0]["vx"] == pytest.approx(0.275)
    assert rows[1]["vx"] == pytest.approx(0.725)
    tracker.reset()
    assert not tracker.pending and not tracker.observed
    assert not tracker.step(0.0, [])


def test_clear_parallel_pass_is_not_a_collision_and_no_magic_recovery():
    old = FuelTracker(0)
    new = ContactTracker(0)
    for i in range(20):
        t = i / 20
        hits = [Hit(t, 0, 0.01, 0), Hit(1 - t, 0.24, 0.01, 1)]
        direct = old.step(t, hits)
        trial = new.step(t, hits)
        assert all("contact" not in r for r in trial)
        assert [r["index"] for r in trial] == [r["index"] for r in direct]
    assert not new.step(2, [])


def test_no_second_impulse_for_same_ball_in_three_ball_approach():
    tracker = ContactTracker(0)
    for i in range(9):
        t = i / 20
        rows = tracker.step(
            t, [Hit(1 + t, 0, 0.01, 0), Hit(1.6, 0, 0.01, 1), Hit(1.77, 0, 0.01, 2)]
        )
    assert [r["id"] for r in rows if "contact" in r] == [1, 2]
