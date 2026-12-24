"""Causal, passive FUEL motion estimates. Meters, seconds, fixed local NWU frame.

Inputs are observations of individual balls. No decisions or tracks are published.
"""

import math
from dataclasses import dataclass, field

HORIZONS = (0.16, 0.32, 0.5, 1.0)
MAX_MISS = 0.40
MAX_SPEED = 6.0


@dataclass(frozen=True)
class Hit:
    x: float
    y: float
    sigma: float
    index: int

    def __post_init__(self):
        if (
            not all(map(math.isfinite, (self.x, self.y, self.sigma)))
            or not 0 < self.sigma <= 0.25
        ):
            raise ValueError("invalid observation")


def roll(x, y, vx, vy, drag, dt):
    """Constant opposing acceleration through rest. No negative travel after stopping."""
    speed = math.hypot(vx, vy)
    if dt < 0 or drag < 0:
        raise ValueError("nonnegative time and drag required")
    if speed == 0:
        return x, y
    t = min(dt, speed / drag) if drag else dt
    k = t * (1 - 0.5 * drag * t / speed)
    return x + vx * k, y + vy * k


def regression(times, values):
    avg = sum(times) / len(times)
    mean = sum(values) / len(values)
    spread = sum((t - avg) ** 2 for t in times)
    slope = sum((t - avg) * (v - mean) for t, v in zip(times, values)) / max(
        spread, 1e-10
    )
    return mean - slope * avg, slope


@dataclass
class Track:
    key: int
    history: list = field(default_factory=list)
    vx: float = 0.0
    vy: float = 0.0
    drag: float = 0.0
    sigma: float = 0.0
    velocity_error: float = 0.0
    cv: tuple = (0.0, 0.0)

    def add(self, t, hit, default_drag):
        was_rolling = self.drag > 0
        if self.history:
            gap = t - self.history[-1][0]
            # At 10 Hz one missing observation is a 200 ms gap. Bridge it
            # only on an established, slow-cadence, position-consistent track.
            if gap > 0.18 and not (
                gap <= 0.23
                and len(self.history) >= 3
                and self.history[-1][0] - self.history[-3][0] >= 0.16
                and math.dist(self.estimate(t), (hit.x, hit.y)) <= 0.12
            ):
                self.history.clear()
                was_rolling = False
        self.history = [(s, h) for s, h in self.history if t - s <= 1.10]
        self.history.append((t, hit))
        self.x, self.y = hit.x, hit.y
        self.sigma = hit.sigma
        self.velocity_error = 1.5
        self.vx = self.vy = self.drag = 0.0
        self.cv = (0.0, 0.0)
        n = len(self.history)
        span = t - self.history[0][0]
        if n < 3 or span < 0.045:
            return

        recent = [(s - t, h) for s, h in self.history if t - s <= 0.22]
        if len(recent) < 3:
            recent = [(s - t, h) for s, h in self.history[-3:]]
        ts = [s for s, _ in recent]
        x, vx = regression(ts, [h.x for _, h in recent])
        y, vy = regression(ts, [h.y for _, h in recent])
        speed = math.hypot(vx, vy)
        if speed > MAX_SPEED:
            self.history = [(t, hit)]
            self.velocity_error = MAX_SPEED
            return
        self.cv = (vx, vy)
        times = [s - t for s, _ in self.history]
        xs = [h.x for _, h in self.history]
        ys = [h.y for _, h in self.history]
        lx, ux = regression(times, xs)
        ly, uy = regression(times, ys)
        length = math.hypot(ux, uy)
        # Rest is a separate state. Keep spatial calibration error in the
        # reported radius, but don't treat it all as frame-to-frame jitter.
        jitter = min(hit.sigma, 0.035)
        if (
            length * span < max(0.018, 4.5 * jitter / math.sqrt(n))
            and speed * -ts[0] < max(0.03, 4 * jitter)
            and math.hypot(hit.x - lx, hit.y - ly) < max(0.035, 3 * jitter)
        ):
            self.x, self.y = sum(xs) / n, sum(ys) / n
            self.velocity_error = 0.04 + hit.sigma
            return

        if length > 0.02 and span >= 0.32 and n >= 5:
            # Project t² away from the line to measure *additional* curvature.
            # Only the component along the direction of travel is friction.
            dx, dy = ux / length, uy / length
            q0, q1 = regression(times, [s * s for s in times])
            q = [s * s - q0 - s * q1 for s in times]
            norm = sum(v * v for v in q)
            decel = -2 * sum(z * (a * dx + b * dy) for z, a, b in zip(q, xs, ys)) / norm
            rss = sum(
                ((a - lx - ux * s) * dx + (b - ly - uy * s) * dy + decel * z / 2) ** 2
                for a, b, s, z in zip(xs, ys, times, q)
            )
            noise = max(0.004, math.sqrt(rss / (n - 3)))
            error = 2 * noise / math.sqrt(norm)
            # Hysteresis avoids flicker between coasting and braking.
            threshold = 0.85 if was_rolling else 1.65
            drag = 0.0
            if decel > max(0.06, threshold * error):
                weight = 1 / (1 + (error / 0.45) ** 2)
                drag = min(3.0, weight * decel + (1 - weight) * default_drag)
            elif span < 0.55 and decel > 0 and error > 0.35:
                drag = default_drag
            xi, yi = lx + dx * q0 * drag / 2, ly + dy * q0 * drag / 2
            forward = max(0.0, length + drag * q1 / 2)
            residual = math.sqrt(
                sum(
                    (a - lx - ux * s + dx * drag * z / 2) ** 2
                    + (b - ly - uy * s + dy * drag * z / 2) ** 2
                    for a, b, s, z in zip(xs, ys, times, q)
                )
                / n
            )
            if (
                residual < max(0.019, 2.15 * jitter)
                and math.hypot(hit.x - xi, hit.y - yi) < max(0.035, 3 * jitter)
                and math.hypot(forward * dx - vx, forward * dy - vy)
                < max(0.35, 4 * jitter / -ts[0])
                and forward <= MAX_SPEED
            ):
                self.x, self.y = xi, yi
                self.sigma = max(hit.sigma, residual)
                self.velocity_error = 0.065 + 5 * self.sigma / (span * math.sqrt(n))
                if forward > max(0.05, 2 * jitter):
                    self.vx, self.vy = forward * dx, forward * dy
                    self.drag = drag
                return
            # Forget the pre-impact direction instead of averaging through it.
            self.history = self.history[-len(recent) :]

        self.x, self.y = x, y
        self.velocity_error = min(
            1.5, 0.035 + 3 * self.sigma / (-ts[0] * math.sqrt(len(ts)))
        )
        if speed < max(0.065, min(0.28, self.velocity_error * 0.85)):
            self.x = sum(h.x for _, h in recent) / len(ts)
            self.y = sum(h.y for _, h in recent) / len(ts)
            return
        self.drag = default_drag
        scale = max(0.0, 1.0 - self.drag * -ts[0] / (2 * speed))
        self.vx, self.vy = vx * scale, vy * scale

    def estimate(self, t):
        dt = t - self.history[-1][0]
        return roll(self.x, self.y, self.vx, self.vy, self.drag, dt)

    def record(self, t):
        last, hit = self.history[-1]
        age = t - last
        x, y = self.estimate(t)
        speed = math.hypot(self.vx, self.vy)
        scale = max(0.0, 1 - self.drag * age / speed) if speed else 0.0

        # Model-based error radius, not a calibrated confidence interval.
        def radius(dt):
            return math.hypot(self.sigma, self.velocity_error * dt, 0.28 * dt * dt)

        future = []
        for horizon in HORIZONS:
            a, b = self.estimate(t + horizon)
            future.append([horizon, a, b, radius(age + horizon)])
        return {
            "id": self.key,
            "x": x,
            "y": y,
            "vx": self.vx * scale,
            "vy": self.vy * scale,
            "drag": self.drag,
            "model": (
                "acquiring"
                if len(self.history) < 3
                else "rest"
                if speed * scale == 0
                else "friction"
                if self.drag
                else "velocity"
            ),
            "age": age,
            "index": hit.index if age == 0 else None,
            "sigma": radius(age),
            "samples": len(self.history),
            "future": future,
            "cv": list(self.cv),
            "last": [hit.x, hit.y],
            "trail": [[h.x, h.y] for _, h in self.history],
        }


class FuelTracker:
    def __init__(self, default_drag=0.65):
        if not 0 <= default_drag <= 3:
            raise ValueError("deceleration must be in [0, 3] m/s²")
        self.default_drag = default_drag
        self.tracks = {}
        self.next_id = 1
        self.time = None

    def reset(self):
        self.tracks.clear()
        self.time = None

    def _association_center(self, track, t):
        return track.estimate(t)

    def step(self, t, hits):
        if not math.isfinite(t) or (self.time is not None and t <= self.time):
            raise ValueError("timestamps must strictly increase")
        self.time = t
        self.tracks = {
            k: v
            for k, v in self.tracks.items()
            if t - v.history[-1][0] <= MAX_MISS
            and (len(v.history) >= 3 or t - v.history[-1][0] <= 0.13)
        }
        # Sparse spatial hash avoids an all-pairs matrix on dense scenes.
        cells = {}
        for i, h in enumerate(hits):
            cells.setdefault((math.floor(h.x * 2), math.floor(h.y * 2)), []).append(i)
        edges = []
        for k, v in self.tracks.items():
            x, y = self._association_center(v, t)
            dt = t - v.history[-1][0]
            margin = min(
                0.75,
                0.06 + (MAX_SPEED if len(v.history) < 3 else 1.8) * dt + 2 * v.sigma,
            )
            for a in range(
                math.floor((x - margin) * 2), math.floor((x + margin) * 2) + 1
            ):
                for b in range(
                    math.floor((y - margin) * 2), math.floor((y + margin) * 2) + 1
                ):
                    for i in cells.get((a, b), ()):
                        dist = math.hypot(hits[i].x - x, hits[i].y - y)
                        if dist <= margin:
                            edges.append((dist, k, i))
        matched, used = set(), set()
        for _, k, i in sorted(edges):
            if i not in used and k not in matched:
                self.tracks[k].add(t, hits[i], self.default_drag)
                matched.add(k)
                used.add(i)
        for i, h in enumerate(hits):
            if i not in used:
                track = Track(self.next_id)
                track.add(t, h, self.default_drag)
                self.tracks[self.next_id] = track
                self.next_id += 1
        return [
            v.record(t)
            for v in self.tracks.values()
            if v.history[-1][0] == t or len(v.history) >= 3
        ]


def rank(tracks, origin=(0.0, 0.0), horizon=0.5):
    """Compare prospective pickup areas. No path, collision or intake guarantee."""
    step = HORIZONS.index(horizon)
    candidates = []
    for tr in tracks:
        _, x, y, r = tr["future"][step]
        if tr["age"] or tr["samples"] < 3 or r > 0.5:
            continue
        distance = math.hypot(x - origin[0], y - origin[1])
        candidates.append((tr["id"], x, y, r, distance))
    # Greedy grouping around actual predicted positions. Never aim at the
    # middle of a group bounding box. Distinct alternatives share no members.
    choices = []
    taken = set()
    areas = {}
    for item in candidates:
        _, x, y, _, _ = item
        areas.setdefault((math.floor(x / 0.55), math.floor(y / 0.55)), []).append(item)
    for k, x, y, r, d in sorted(candidates, key=lambda c: (c[4], c[0])):
        if k in taken:
            continue
        a, b = math.floor(x / 0.55), math.floor(y / 0.55)
        group = [
            item
            for i in range(a - 1, a + 2)
            for j in range(b - 1, b + 2)
            for item in areas.get((i, j), ())
            if item[0] not in taken and math.hypot(item[1] - x, item[2] - y) <= 0.55
        ]
        ids = [row[0] for row in group]
        taken.update(ids)
        quality = sum(1 / (1 + 4 * row[3]) for row in group)
        choices.append(
            {
                "id": k,
                "x": x,
                "y": y,
                "ids": ids,
                "distance": d,
                "risk": r,
                "score": quality / (0.75 + d),
            }
        )
    return sorted(choices, key=lambda c: (-c["score"], c["id"]))
