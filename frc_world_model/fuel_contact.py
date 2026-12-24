"""Stationary replay experiment. Forecast the first near-term FUEL contact per ball."""

import math
from dataclasses import dataclass
from itertools import combinations

from .fuel_acceleration import _fit
from .fuel_forecast import forecast_record
from .fuel_motion import MAX_SPEED, FuelTracker, regression, roll


@dataclass(frozen=True)
class Surface:
    """Rolling resistance c + k * speed, learned separately on free rolls."""

    c: float
    k: float

    def __post_init__(self):
        if not 0 < self.c <= 3 or not 0 <= self.k <= 2:
            raise ValueError("invalid surface model")

    def drag(self, speed):
        return min(3.0, self.c + self.k * speed)

    @classmethod
    def fit(cls, runs):
        speeds, losses = [], []
        for run in runs:
            fit = _fit(run)
            if (
                fit
                and fit.span >= 0.6
                and -fit.acceleration > 2 * fit.error
                and fit.speed > 0
            ):
                speeds.append(fit.speed - fit.acceleration * fit.span / 2)
                losses.append(-fit.acceleration)
        if len(speeds) < 3 or max(speeds) - min(speeds) < 0.25:
            raise ValueError("Need three clear free rolls at different speeds")
        c, k = regression(speeds, losses)
        return cls(c, k)


@dataclass(frozen=True)
class Motion:
    x: float
    y: float
    vx: float
    vy: float
    drag: float
    damping: float = 0.0

    def __post_init__(self):
        if (
            not all(
                map(
                    math.isfinite,
                    (self.x, self.y, self.vx, self.vy, self.drag, self.damping),
                )
            )
            or self.drag < 0
            or self.damping < 0
            or (self.damping and not self.drag)
        ):
            raise ValueError("invalid motion")

    def stop(self):
        speed = math.hypot(self.vx, self.vy)
        if speed == 0:
            return 0.0
        if self.damping:
            return math.log1p(self.damping * speed / self.drag) / self.damping
        return speed / self.drag if self.drag else None

    def at(self, dt):
        if not math.isfinite(dt) or dt < 0:
            raise ValueError("nonnegative finite time required")
        if self.damping:
            k = self.damping
            end = self.stop()
            active = min(dt, end)
            speed = math.hypot(self.vx, self.vy)
            travel = (speed + self.drag / k) * (
                -math.expm1(-k * active)
            ) / k - self.drag * active / k
            final = (
                0.0
                if dt >= end
                else max(
                    0.0, (speed + self.drag / k) * math.exp(-k * active) - self.drag / k
                )
            )
            return Motion(
                self.x + travel * self.vx / (speed or 1),
                self.y + travel * self.vy / (speed or 1),
                self.vx * final / (speed or 1),
                self.vy * final / (speed or 1),
                self.drag,
                k,
            )
        x, y = roll(self.x, self.y, self.vx, self.vy, self.drag, dt)
        speed = math.hypot(self.vx, self.vy)
        scale = max(0, 1 - self.drag * dt / speed) if speed else 0.0
        return Motion(x, y, self.vx * scale, self.vy * scale, self.drag)


@dataclass(frozen=True)
class Impact:
    time: float
    other: int
    outgoing: Motion


def collision(a, b, *, diameter=0.15, restitution=0.45, limit=0.25, drag=0.65):
    """Continuous approach test and equal-mass normal impulse. No spin or walls."""
    if (
        not 0 <= restitution <= 1
        or not diameter > 0
        or not limit > 0
        or not 0 <= drag <= 3
    ):
        raise ValueError("invalid contact parameters")
    # Conservative advancement under opposing drag. Recompute the relative
    # direction at each candidate time rather than tunnelling between frames.
    dt = 0.0
    for _ in range(6):
        u, v = a.at(dt), b.at(dt)
        x, y = v.x - u.x, v.y - u.y
        distance = math.hypot(x, y)
        if distance < 0.45 * diameter:
            return None
        nx, ny = x / distance, y / distance
        dx, dy = u.vx - v.vx, u.vy - v.vy
        closing = dx * nx + dy * ny
        if closing < 0.2:
            return None
        if distance <= diameter + 0.001:
            impulse = (1 + restitution) * closing / 2
            return (
                dt,
                Motion(u.x, u.y, u.vx - impulse * nx, u.vy - impulse * ny, drag),
                Motion(v.x, v.y, v.vx + impulse * nx, v.vy + impulse * ny, drag),
            )
        disc = diameter**2 * (dx * dx + dy * dy) - (x * dy - y * dx) ** 2
        if disc <= 0:
            return None
        dt += (distance**2 - diameter**2) / (distance * closing + math.sqrt(disc))
        if dt > limit:
            return None
    return None


def _project(r, motion, delay=0.0):
    stop = motion.stop()
    dest = motion.at(stop) if stop is not None else None
    r.update(
        stop_time=delay + stop if dest else None,
        stop_xy=[dest.x, dest.y] if dest else None,
        stop_prior=dest is not None,
    )
    for p in r["future"]:
        if p[0] >= delay:
            pos = motion.at(p[0] - delay)
            p[1:3] = [pos.x, pos.y]
            p[3] = math.hypot(p[3], 0.2 * (p[0] - delay))


def _slope(obs):
    times = [s - obs[-1][0] for s, _, _ in obs]
    x, vx = regression(times, [x for _, x, _ in obs])
    y, vy = regression(times, [y for _, _, y in obs])
    return x, y, vx, vy


class ContactTracker(FuelTracker):
    """Opt-in tracker. A possible impact is never counted as an observation."""

    def __init__(self, default_drag=0.65, surface=None):
        self.surface = surface
        super().__init__(default_drag)
        self.reset()

    def reset(self):
        super().reset()
        self.pending = {}
        self.observed = {}

    def _association_center(self, track, t):
        event = self.pending.get(track.key)
        if (
            event
            and 0 <= t - event.time <= 0.22
            and sum(s >= event.time for s, _, _ in self.observed[track.key]) < 2
        ):
            # During overlap the original motion can run through the struck
            # ball. Match against the outgoing paths until two hits return.
            m = event.outgoing.at(t - event.time)
            return m.x, m.y
        return super()._association_center(track, t)

    def _rolling(self, x, y, vx, vy):
        if self.surface:
            return Motion(x, y, vx, vy, self.surface.c, self.surface.k)
        return Motion(x, y, vx, vy, self.default_drag)

    def _smooth(self, r, t, obs):
        # The surface fit describes a rolling ball, not a current push.
        if (
            not self.surface
            or len(obs) < 3
            or r["model"] not in ("braking", "friction")
            or r.get("phase") in ("launch", "release")
        ):
            return
        tr = self.tracks[r["id"]]
        span = tr.history[-1][0] - tr.history[0][0]
        if span < 0.08 or math.hypot(tr.vx, tr.vy) < 0.2:
            return
        speed = math.hypot(tr.vx, tr.vy)
        # Early slope estimates refer to the middle of the observations.
        # Later estimates have already subtracted measured braking.
        if span < 0.32:
            speed = max(
                0.0, math.hypot(*tr.cv) - self.surface.drag(speed) * min(span, 0.22) / 2
            )
        elif r["model"] == "braking" and (r["acceleration_sigma"] or 0) < 0.08:
            return
        scale = speed / math.hypot(tr.vx, tr.vy)
        m = self._rolling(tr.x, tr.y, tr.vx * scale, tr.vy * scale).at(t - obs[-1][0])
        self._update(r, m, "surface")

    @staticmethod
    def _update(r, m, phase):
        speed = math.hypot(m.vx, m.vy)
        drag = m.drag + m.damping * speed if speed else 0.0
        r.update(
            x=m.x,
            y=m.y,
            vx=m.vx,
            vy=m.vy,
            drag=drag,
            phase=phase,
            model="friction" if speed else "rest",
            acceleration=-drag,
            acceleration_sigma=None,
            damping=m.damping,
        )
        _project(r, m)

    def _recover(self, r, t):
        k = r["id"]
        obs = self.observed[k]
        event = self.pending.get(k)
        elapsed = t - event.time if event else math.inf
        phase = None
        if elapsed < 0:
            m = event.outgoing
            r["contact"] = [-elapsed, event.other, m.x, m.y, m.vx, m.vy]
            _project(r, m, -elapsed)
            return
        if 0 <= elapsed <= 0.35:
            fresh = [o for o in obs if o[0] >= event.time]
            if len(fresh) < 2:
                m = event.outgoing.at(elapsed)
                if fresh:
                    _, x, y = fresh[-1]
                    v = event.outgoing.at(fresh[-1][0] - event.time)
                    m = self._rolling(x, y, v.vx, v.vy).at(t - fresh[-1][0])
                phase = "impulse"
            else:
                phase = "rebound"
                obs = fresh[-5:]
        elif len(obs) >= 5:
            # Unmodelled impact, wall, or a ball being struck from out of view.
            # Require two agreeing steps, not a single displaced center.
            _, _, ux, uy = _slope(obs[:-2])
            _, _, vx, vy = _slope(obs[-3:])
            change = math.hypot(ux - vx, uy - vy)
            if (
                change > 0.75
                and change * (obs[-1][0] - obs[-3][0]) > 0.075
                and all(
                    (x1 - x0 - ux * (s1 - s0)) * (vx - ux)
                    + (y1 - y0 - uy * (s1 - s0)) * (vy - uy)
                    > 0.2 * change**2 * (s1 - s0)
                    for (s0, x0, y0), (s1, x1, y1) in zip(obs[-3:-1], obs[-2:])
                )
            ):
                phase = "redirect"
                obs = obs[-3:]
        if not phase:
            self._smooth(r, t, obs)
            return
        if phase != "impulse":
            if obs[-1][0] - obs[0][0] < 0.035:
                return
            x, y, vx, vy = _slope(obs)
            speed = math.hypot(vx, vy)
            if speed > MAX_SPEED:
                return
            drag = self.surface.drag(speed) if self.surface else self.default_drag
            scale = (
                max(0.0, 1 - drag * (obs[-1][0] - obs[0][0]) / 2 / speed)
                if speed > 0.12
                else 0
            )
            vx, vy = vx * scale, vy * scale
            if phase == "rebound":
                # Two early hits can be badly distorted by a merged silhouette.
                # Blend their derivative with the normal impulse until separated.
                prior = event.outgoing.at(obs[-1][0] - event.time)
                weight = 1 / (1 + ((obs[-1][0] - obs[0][0]) / 0.055) ** 2)
                vx += weight * (prior.vx - vx)
                vy += weight * (prior.vy - vy)
            m = self._rolling(x, y, vx, vy).at(t - obs[-1][0])
        self._update(r, m, phase)

    def step(self, t, hits):
        records = super().step(t, hits)
        self.pending = {
            k: e
            for k, e in self.pending.items()
            if k in self.tracks and t - e.time <= 0.35
        }
        self.observed = {k: self.observed.get(k, []) for k in self.tracks}
        output = {}
        for k, tr in self.tracks.items():
            if tr.history[-1][0] == t:
                _, hit = tr.history[-1]
                obs = self.observed[k]
                if obs and t - obs[-1][0] > 0.23:
                    obs.clear()
                    self.pending.pop(k, None)
                obs.append((t, hit.x, hit.y))
                del obs[:-7]
        for record in records:
            k = record["id"]
            r = forecast_record(self.tracks[k], t, self.default_drag)
            self._recover(r, t)
            output[k] = r
        motions = {
            k: Motion(
                r["x"],
                r["y"],
                r["vx"],
                r["vy"],
                max(1e-6, r["drag"] - r["damping"] * math.hypot(r["vx"], r["vy"]))
                if r["damping"]
                else r["drag"],
                r["damping"],
            )
            for k, r in output.items()
            if r["samples"] >= 3 and r["age"] <= 0.10 and k not in self.pending
        }
        candidates = []
        for a, b in combinations(motions, 2):
            # Reject pairs beyond their maximum closing distance before
            # solving. Each ball can participate in one first contact.
            left, right = motions[a], motions[b]
            if math.hypot(left.x - right.x, left.y - right.y) > 0.151 + 0.25 * (
                math.hypot(left.vx, left.vy) + math.hypot(right.vx, right.vy)
            ):
                continue
            result = collision(left, right, drag=self.default_drag)
            if result:
                dt, u, v = result
                candidates.append((dt, a, b, u, v))
        used = set()
        for dt, a, b, u, v in sorted(candidates):
            if a in used or b in used:
                continue
            used.update((a, b))
            for k, other, m in [(a, b, u), (b, a, v)]:
                m = self._rolling(m.x, m.y, m.vx, m.vy)
                if dt <= 0.075:
                    self.pending[k] = Impact(t + dt, other, m)
                r = output[k]
                r["contact"] = [dt, other, m.x, m.y, m.vx, m.vy]
                _project(r, m, dt)
        return list(output.values())
