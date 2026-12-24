"""Offline release-aware FUEL forecasts in the stationary track frame."""

import itertools
import math

from .fuel_acceleration import accelerated_record
from .fuel_motion import MAX_SPEED, Track, regression, roll


def _release(track, current, default_drag):
    """Choose a free-roll speed and resistance, or keep the signed fit."""
    h = track.history
    speed = math.hypot(track.vx, track.vy)
    if len(h) < 3 or speed < 0.2 or current["model"] in ("braking", "rest"):
        return None
    dx, dy = track.vx / speed, track.vy / speed
    times = [t - h[-1][0] for t, _ in h]
    dist = [(hit.x - track.x) * dx + (hit.y - track.y) * dy for _, hit in h]

    def slope(start, end=None):
        return regression(times[start:end], dist[start:end])[1]

    early = slope(0, max(2, min(3, len(h) - 2)))
    recent = slope(-3)
    tail = track.cv[0] * dx + track.cv[1] * dy
    if tail <= 0 or any(b <= a for a, b in itertools.pairwise(times)):
        return None
    # Require displacement above jitter in addition to a speed ratio.
    jump = (
        len(h) >= 4
        and recent > 0.6
        and 0 <= early < recent * 0.55
        and (recent - early) * -times[-3] > 0.04
        and min((dist[j] - dist[j - 1]) / (times[j] - times[j - 1]) for j in (-2, -1))
        > 0.4 * recent
    )
    if jump and -times[0] < 0.35 and -times[-3] >= 0.04:
        # The last slope still averages across the launch. Advance to the last
        # sample, at most 50 ms, bounding the inferred push to 3 m/s².
        gain = min(3.0, (recent - early) / (-times[0] * 0.5)) * min(
            0.05, -times[-3] * 0.5
        )
        return max(tail, recent) + gain, default_drag, "launch"
    # Short windows have no measured curvature yet. Allow a modest
    # speed-dependent component of the surface prior (up to a quarter).
    if -times[0] < 0.32 and current["model"] == "friction" and speed > 0.4:
        drag = default_drag * min(1.0, max(0.75, tail / 1.5))
        if drag < default_drag:
            return (
                speed + (default_drag - drag) * min(0.11, -times[0] / 2),
                drag,
                "short",
            )
    if len(h) < 7 or -times[0] < 0.32:
        return None
    third = max(2, round((len(h) - 1) / 3))
    initial = slope(0, third + 1)
    middle = slope(third, -third)
    late = slope(-third - 1)
    rise = middle - initial
    # A continuing push should still be gaining speed near the end.
    # Linear-fit velocities refer to the interval midpoints for uniform
    # sampling. Compare rates so a dropped frame does not mimic release.
    early_dt = (times[-third - 1] - times[0]) / 2
    late_dt = -times[third] / 2
    if rise <= 0 or (late - middle) * early_dt >= 0.5 * rise * late_dt:
        return None
    if current["model"] == "accelerating":
        return tail, default_drag * 0.7, "release"
    if current["model"] == "velocity" and rise > max(0.2, 0.12 * speed):
        # Require support for a change of slope over a single straight glide.
        hinge = [min(0.0, s - times[third]) for s in times]
        intercept, trend = regression(times, hinge)
        basis = [z - intercept - trend * s for z, s in zip(hinge, times)]
        power = sum(z * z for z in basis)
        if power < 1e-8:
            return None
        amp = sum(z * v for z, v in zip(basis, dist)) / power
        x, v = regression(times, dist)
        rss = sum((y - x - v * s - amp * z) ** 2 for y, s, z in zip(dist, times, basis))
        noise = max(0.004, math.sqrt(rss / (len(h) - 3)))
        # Blend in the release correction between one and two noise
        # scales instead of abruptly switching the forecast on one hit.
        weight = min(1.0, -amp * math.sqrt(power) / noise - 1.0)
        # Very small weights imply arbitrarily distant stops. Keep
        # the velocity forecast while the evidence is that weak.
        if weight >= 0.25:
            return (
                speed + 0.5 * weight * (tail - speed),
                default_drag * 0.8 * weight,
                "release",
            )
    return None


def forecast_record(track: Track, t: float, default_drag: float = 0.65) -> dict:
    """Read-only paired replay candidate. Coasts always share the same time origin."""
    if not track.history or not math.isfinite(t) or t < track.history[-1][0]:
        raise ValueError("Require a current timestamp and a nonempty track")
    last = track.history[-1][0]
    r = accelerated_record(track, last, default_drag)
    change = _release(track, r, default_drag)
    if change is None or not 0 < change[0] <= MAX_SPEED:
        return r if last == t else accelerated_record(track, t, default_drag)
    speed, drag, phase = change
    factor = speed / math.hypot(track.vx, track.vy)
    vx, vy = track.vx * factor, track.vy * factor
    age = t - last

    def at(dt):
        return roll(track.x, track.y, vx, vy, drag, dt)

    stop = speed / drag if drag else None
    x, y = at(age)
    scale = (
        0.0 if stop is not None and age >= stop else max(0.0, 1 - drag * age / speed)
    )
    out = track.record(t)
    out.update(
        x=x,
        y=y,
        vx=vx * scale,
        vy=vy * scale,
        phase=phase,
        model=("rest" if not scale else "friction" if drag else "velocity"),
        acceleration=-drag if scale else 0.0,
        acceleration_sigma=None,
        drag=drag if scale else 0.0,
        stop_time=max(0.0, stop - age) if stop is not None else None,
        stop_xy=list(at(stop)) if stop is not None else None,
        stop_prior=stop is not None,
        damping=0.0,
    )
    for p in out["future"]:
        p[1:3] = at(age + p[0])
    return out
