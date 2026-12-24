"""Opt-in signed acceleration for stationary FUEL replay. No tracker mutation."""

import math
from dataclasses import dataclass
from statistics import median

from .fuel_motion import MAX_SPEED, Track, regression


@dataclass(frozen=True)
class _Fit:
    dx: float
    dy: float
    speed: float
    acceleration: float
    error: float
    span: float
    damping: float


def _fit(window):
    """Estimate curvature along the path, downweighting individual bad centers."""
    if len(window) < 6 or window[-1][0] - window[0][0] < 0.32:
        return None
    times = [t - window[-1][0] for t, _ in window]
    xs = [h.x for _, h in window]
    ys = [h.y for _, h in window]
    x, vx = regression(times, xs)
    y, vy = regression(times, ys)
    speed = math.hypot(vx, vy)
    if speed < 0.09:
        return None
    dx, dy = vx / speed, vy / speed
    # Reject turns before interpreting a change of heading as slowing.
    lateral = [dy * (u - x) - dx * (v - y) for u, v in zip(xs, ys)]
    if math.sqrt(sum(r * r for r in lateral) / len(times)) > 0.04:
        return None
    distance = [(u - x) * dx + (v - y) * dy for u, v in zip(xs, ys)]
    square = [s * s for s in times]
    q0, q1 = regression(times, square)
    q = [z - q0 - q1 * s for s, z in zip(times, square)]
    norm = sum(z * z for z in q)
    if norm < 1e-10:
        return None
    half_a = sum(z * v for z, v in zip(q, distance)) / norm
    residuals = [v - speed * s - half_a * z for v, s, z in zip(distance, times, q)]
    # Calibration contributes a shared spatial offset. Estimate frame jitter
    # from the fit instead, with a 4 mm floor even for a nearly perfect line.
    limit = max(0.012, 3 * 1.4826 * median(map(abs, residuals)))
    if max(map(abs, residuals)) > limit:
        clipped = [max(-limit, min(limit, r)) - r for r in residuals]
        speed += regression(times, clipped)[1]
        half_a += sum(z * c for z, c in zip(q, clipped)) / norm
    noise = max(0.004, math.sqrt(sum(r * r for r in residuals) / (len(times) - 3)))
    error = 2 * noise / math.sqrt(norm)
    # Is the ball slowing less as speed decreases? Compare the cubic
    # residual with the noise after removing position, velocity and curvature.
    damping = 0.0
    if half_a < -error and len(window) >= 7:
        cube = [s**3 for s in times]
        c0, c1 = regression(times, cube)
        c2 = sum(z * v for z, v in zip(q, cube)) / norm
        basis = [v - c0 - c1 * s - c2 * z for v, s, z in zip(cube, times, q)]
        power = sum(b * b for b in basis)
        if power > 1e-12:
            signal = sum(b * r for b, r in zip(basis, residuals))
            evidence = signal / (noise * math.sqrt(power))
            # Leave at least one quarter of braking as rolling resistance.
            # A short, noisy clip cannot identify a terminal speed reliably.
            if evidence > 0:
                k = 6 * signal / power / (-2 * half_a)
                damping = (
                    min(k, -1.5 * half_a / speed, 2.0)
                    * evidence**2
                    / (1.0 + evidence**2)
                )
    return _Fit(dx, dy, speed - half_a * q1, 2 * half_a, error, -times[0], damping)


def accelerated_record(track: Track, t: float, default_drag: float = 0.65) -> dict:
    """Return a Track-compatible record. Stop coordinates are in the track frame.

    Limit a push to one additional capture interval (at most 50 ms).
    The ball then rolls with the surface prior. A stop
    obtained from this prior is identified separately from measured braking.
    """
    if not 0 <= default_drag <= 3:
        raise ValueError("deceleration must be in [0, 3] m/s²")
    if not track.history or not math.isfinite(t) or t < track.history[-1][0]:
        raise ValueError("Require a current timestamp and a nonempty track")
    r = track.record(t)
    r.update(
        acceleration=None,
        acceleration_sigma=None,
        stop_time=None,
        stop_xy=None,
        stop_prior=False,
        damping=0.0,
    )
    if r["model"] == "rest" and not (track.vx or track.vy):
        r.update(acceleration=0.0, stop_time=0.0, stop_xy=[r["x"], r["y"]])
        return r
    fit = _fit(track.history)
    if fit is None:
        return r
    # A long window wins on steady motion. Prefer the latest half-second
    # only if the new trend differs by more than the estimated noise.
    shifted = False
    if fit.span > 0.65:
        recent = _fit(
            [(s, h) for s, h in track.history if track.history[-1][0] - s <= 0.55]
        )
        if recent and abs(recent.acceleration - fit.acceleration) > 2.8 * math.hypot(
            fit.error, recent.error
        ):
            fit = recent
            shifted = True
    a = fit.acceleration
    r["acceleration_sigma"] = fit.error
    if abs(a) < max(0.08, (3.25 if a > 0 else 1.85) * fit.error) or abs(a) > 3.0:
        return r
    # Derivative of a parabola at its endpoint can be noisy. Check it
    # against the short linear fit before extending a launch or a slowdown.
    vx, vy = track.cv
    along = vx * fit.dx + vy * fit.dy
    if (
        not 0 < fit.speed <= MAX_SPEED
        or along < 0
        or abs(vx * fit.dy - vy * fit.dx) > max(0.3, along * 0.45)
        or abs(along - (fit.speed - 0.1 * a)) > 0.45
    ):
        return r
    # Blend noisy acceleration estimates with the existing motion estimate.
    if not shifted and a < 0 and track.drag > 0:
        # Retain existing evidence-weighted drag on steady slowing.
        w = 0.0
    else:
        w = 1 / (1 + (fit.error / 0.45) ** 2)
    a = w * a + (1 - w) * (-track.drag if a < 0 else 0)
    # A noisy positive derivative should rely on the recent velocity,
    # not extrapolate a long fit through a possible release.
    prior_speed = along if a > 0 else math.hypot(track.vx, track.vy)
    speed = w * fit.speed + (1 - w) * prior_speed
    if not 0 < speed <= MAX_SPEED:
        return r
    k = fit.damping if a < 0 else 0.0
    if k > 1e-4:
        # Convert midpoint slowing to current speed and acceleration. Model
        # dv/dt = -c - k*v only while v is positive.
        half = fit.span / 2
        d = -math.expm1(-k * half)
        speed = min(MAX_SPEED, speed + a * (d / k - half))
        a *= 1 - d
        k = min(k, -0.75 * a / speed)
        duration = -math.log1p(k * speed / a) / k
    else:
        k = 0.0
        interval = track.history[-1][0] - track.history[-2][0]
        duration = speed / -a if a < 0 else min(0.05, interval, (MAX_SPEED - speed) / a)

    # At release the push ends. Never extend a push through a missing frame.
    # An estimated stop after a push depends on the configured surface.
    stop = (
        duration
        if a < 0
        else (
            duration + (speed + a * duration) / default_drag if default_drag else None
        )
    )

    def at(dt):
        active = min(duration, dt)
        if k:
            fraction = -math.expm1(-k * active) / k
            advance = speed * active + a * (active - fraction) / k
            final = 0.0 if dt >= duration else max(0.0, speed + a * fraction)
        else:
            final = 0.0 if a < 0 and dt >= duration else max(0.0, speed + a * active)
            advance = active * (speed + final) / 2
            if a > 0 and dt > active:
                elapsed = (min(dt, stop) if stop is not None else dt) - active
                advance += elapsed * (final - 0.5 * default_drag * elapsed)
                final = max(0.0, final - default_drag * elapsed)
        return track.x + fit.dx * advance, track.y + fit.dy * advance, final

    age = r["age"]
    x, y, current = at(age)
    r.update(
        x=x,
        y=y,
        vx=current * fit.dx,
        vy=current * fit.dy,
        model="braking" if a < 0 else "accelerating",
        drag=max(0.0, -a * math.exp(-k * age)),
        acceleration=a * math.exp(-k * age),
        damping=k,
    )
    if a > 0 and age >= duration:
        r.update(
            model="friction" if default_drag else "velocity",
            drag=default_drag,
            acceleration=None,
        )
    if stop is not None:
        r.update(
            stop_time=max(0.0, stop - age), stop_xy=list(at(stop)[:2]), stop_prior=a > 0
        )
        if age >= stop:
            r.update(model="rest", vx=0.0, vy=0.0, acceleration=0.0, drag=0.0)
    for item in r["future"]:
        dt = age + item[0]
        item[1], item[2], _ = at(dt)
        item[3] = math.hypot(item[3], 0.5 * fit.error * min(duration, dt) ** 2)
    return r
