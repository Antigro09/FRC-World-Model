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
        self.history = [(s, h) for s, h in self.history if t - s <= 0.60]
        self.history.append((t, hit))
        if len(self.history) > 1 and t - self.history[-2][0] > 0.18:
            self.history = self.history[-1:]
        times = [s - t for s, _ in self.history]
        self.x, self.y = hit.x, hit.y
        self.sigma = hit.sigma
        self.velocity_error = 1.5
        self.vx = self.vy = self.drag = 0.0
        self.cv = (0.0, 0.0)
        if len(times) < 3 or -times[0] < 0.045:
            return
        # A short fit follows changes of direction. The older samples only
        # inform deceleration when the two velocity estimates agree on direction.
        recent = [(s - t, h) for s, h in self.history if t - s <= 0.22]
        if len(recent) < 3:
            return
        ts = [s for s, _ in recent]
        x, vx = regression(ts, [h.x for _, h in recent])
        y, vy = regression(ts, [h.y for _, h in recent])
        speed = math.hypot(vx, vy)
        scatter = math.sqrt(
            sum((h.x - x - s * vx) ** 2 + (h.y - y - s * vy) ** 2 for s, h in recent)
            / len(ts)
        )
        self.sigma = max(hit.sigma, scatter)
        span = -ts[0]
        self.velocity_error = min(
            1.5, 0.035 + 3 * self.sigma / (span * math.sqrt(len(ts)))
        )
        self.x, self.y = x, y
        if speed > MAX_SPEED:
            self.history = [(t, hit)]
            self.x, self.y = hit.x, hit.y
            self.velocity_error = MAX_SPEED
            return
        self.cv = (vx, vy)
        # Compare the long fit with recent motion so a launch or impact
        # cannot be hidden by a previously stationary history.
        xs = [h.x for _, h in self.history]
        ys = [h.y for _, h in self.history]
        lx, ux = regression(times, xs)
        ly, uy = regression(times, ys)
        n = len(times)
        displacement = math.hypot(ux, uy) * (-times[0])
        if (
            displacement < max(0.018, 4.5 * hit.sigma / math.sqrt(n))
            and speed * span < max(0.03, 4 * hit.sigma)
            and math.hypot(hit.x - lx, hit.y - ly) < max(0.035, 3 * hit.sigma)
        ):
            self.x = sum(xs) / n
            self.y = sum(ys) / n
            self.velocity_error = 0.04 + hit.sigma
            self.sigma = max(hit.sigma, self.sigma / math.sqrt(n))
            return
        self.drag = default_drag
        if n >= 6 and -times[0] >= 0.32 and displacement > 0.03:
            # Regress residuals on the part of t² perpendicular to (1,t).
            # This gives the quadratic coefficient without a matrix inverse.
            q0, q1 = regression(times, [t * t for t in times])
            q = [t * t - q0 - t * q1 for t in times]
            norm = sum(v * v for v in q)
            length = math.hypot(ux, uy)
            dx, dy = ux / length, uy / length
            drag = -2 * sum(v * (a * dx + b * dy) for v, a, b in zip(q, xs, ys)) / norm
            # Blend weak acceleration evidence with the surface prior.
            weight = 1 / (1 + (2 * hit.sigma / (math.sqrt(norm) * 1.2)) ** 2)
            drag = max(0.0, min(3.0, weight * drag + (1 - weight) * default_drag))
            if drag < 0.12:
                drag = 0.0
            ax, ay = -0.5 * drag * dx, -0.5 * drag * dy
            xi, yi = lx - ax * q0, ly - ay * q0
            u, v = ux - ax * q1, uy - ay * q1
            residual = math.sqrt(
                sum(
                    (a - xi - u * z - ax * z * z) ** 2
                    + (b - yi - v * z - ay * z * z) ** 2
                    for z, a, b in zip(times, xs, ys)
                )
                / n
            )
            if (
                residual < max(0.018, 2.15 * hit.sigma)
                and math.hypot(hit.x - xi, hit.y - yi) < max(0.03, 3 * hit.sigma)
                and math.hypot(u - vx, v - vy) < max(0.35, 4 * hit.sigma / span)
            ):
                self.x, self.y = xi, yi
                self.drag = drag
                self.sigma = max(hit.sigma, residual)
                self.velocity_error = 0.065 + 5 * self.sigma / (
                    -times[0] * math.sqrt(n)
                )
                # Never extrapolate a reversal caused by fitting through rest.
                forward = max(0.0, u * dx + v * dy)
                if forward > max(0.05, 2 * hit.sigma):
                    self.vx, self.vy = forward * dx, forward * dy
                else:
                    self.drag = 0.0
                return
        if speed < max(0.065, min(0.28, self.velocity_error * 0.85)):
            self.x = sum(h.x for _, h in recent) / len(ts)
            self.y = sum(h.y for _, h in recent) / len(ts)
            self.drag = 0.0
            return
        scale = max(0.0, 1.0 - self.drag * span / (2 * speed))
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
            x, y = v.estimate(t)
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
