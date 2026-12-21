"""Optional comparative traffic forecast. This module has no actuator or network client."""

import math
from dataclasses import dataclass

from .vision_inbox import VisionSource

FRAME = "robot_relative_at_capture_wpilib_nwu"
MAX_GAP_US = 150_000
WINDOW_US = 400_000
SPEED_LIMIT = 7.0
ACCEL_LIMIT = 9.0
ACCEL_TIME = 0.35


def pose_at(history, stamp):
    """Interpolate in field coordinates across two consecutive valid ego samples."""
    previous = None
    for row in history:
        ego = row["snapshot"]["ego"]
        if not row["valid_mask"] or not ego["localization_valid"]:
            previous = None
            continue
        pose = ego["field_pose"]
        x, y = (pose["position_m"][k] for k in ("x", "y"))
        h = pose["heading_rad"]
        t = ego["time_us"]
        if stamp == t:
            return x, y, h
        if previous:
            a, b, c, d = previous
            if d < stamp < t and t - d <= MAX_GAP_US:
                u = (stamp - d) / (t - d)
                return (
                    a + (x - a) * u,
                    b + (y - b) * u,
                    c + math.remainder(h - c, math.tau) * u,
                )
        previous = x, y, h, t
    return None


def motion(samples):
    """Fit current velocity and acceleration using time centered least squares."""
    last = samples[-1][0]
    span = (last - samples[0][0]) / 1e6
    n = len(samples)
    if n < 3 or span < 0.06:
        return None, None
    ts = [(p[0] - last) / 1e6 for p in samples]
    mean = sum(ts) / n
    u = [t - mean for t in ts]
    norm = sum(t * t for t in u)
    skew = sum(t**3 for t in u) / norm
    # Orthogonalize the quadratic term against the intercept and slope.
    q = [t * t - norm / n - skew * t for t in u]
    den = sum(t * t for t in q)
    quadratic = n >= 7 and span >= 0.24 and den > 1e-8
    acc = []
    linear = []
    residual = 0.0
    for axis in (1, 2):
        v = sum(t * p[axis] for t, p in zip(u, samples)) / norm
        a = 2 * sum(t * p[axis] for t, p in zip(q, samples)) / den if quadratic else 0.0
        linear.append(v)
        center = sum(p[axis] for p in samples) / n
        residual += sum(
            (p[axis] - center - v * t - a * z / 2) ** 2
            for p, t, z in zip(samples, u, q)
        )
        acc.append(a)
    if quadratic:
        # A second derivative magnifies disparity jitter. Shrink the quadratic
        # when little of the signal can be distinguished from fit residuals.
        variance = residual / (n - 3) if residual > 1e-18 else 0.0
        if (
            math.hypot(*linear) < 0.19
            and variance < 0.01
            and math.hypot(*acc) ** 2 * den < 16 * variance
        ):
            return (0.0, 0.0), None
        power = sum(a * a for a in acc)
        support = max(0.0, 1 - 4 * variance / (den * power)) if power else 1.0
        acc = [a * support for a in acc]
        quadratic = support > 0.0
    vel = [v - a * (mean + skew * 0.5) for v, a in zip(linear, acc)]
    if math.hypot(*vel) > SPEED_LIMIT or math.hypot(*acc) > ACCEL_LIMIT:
        return None, None
    return tuple(vel), tuple(acc) if quadratic else None


@dataclass(frozen=True)
class Forecast:
    track_id: int
    stamp: int
    face: tuple
    radius: float
    velocity: tuple | None
    acceleration: tuple | None

    def center(self, t):
        # Integrate acceleration briefly, then continue at the resulting speed.
        a = self.acceleration or (0.0, 0.0)
        v = self.velocity or (0.0, 0.0)
        ramp = min(t, ACCEL_TIME)
        dv = math.hypot(*a)
        if dv:
            ramp = min(ramp, max(0.0, SPEED_LIMIT - math.hypot(*v)) / dv)
        return tuple(
            x + y * t + z * ramp * (t - 0.5 * ramp) for x, y, z in zip(self.face, v, a)
        )

    def envelope(self, t):
        # Observed face, with extra depth for unseen robot body. Heuristic, not certified.
        growth = (
            SPEED_LIMIT
            if self.velocity is None
            else (1.3 if self.acceleration is None else 0.85)
        )
        return self.radius + 0.55 + growth * t + 0.75 * t * t

    def describe(self, cutoff):
        v = self.velocity
        course = math.atan2(v[1], v[0]) if v and math.hypot(*v) > 0.2 else None
        age = (cutoff - self.stamp) / 1e6
        return dict(
            track_id=self.track_id,
            capture_us=self.stamp,
            age_s=age,
            field_face_m=self.face,
            velocity_mps=v,
            acceleration_mps2=self.acceleration,
            course_rad=course,
            chassis_yaw_rad=None,
            prediction=[
                dict(
                    offset_s=d,
                    face_m=self.center(age + d),
                    radius_m=self.envelope(age + d),
                )
                for d in (0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)
            ],
        )

    def clearance(self, samples, cutoff, own_radius, max_speed):
        """Swept closest approach between each pair of simultaneous samples."""
        best = math.inf
        for left, right in zip(samples, samples[1:]):
            dt = (right["offset_us"] - left["offset_us"]) / 1e6
            if dt <= 0:
                raise ValueError("non-advancing candidate")

            def relative(sample):
                t = (cutoff - self.stamp + sample["offset_us"]) / 1e6
                x, y = self.center(t)
                return sample["x_m"] - x, sample["y_m"] - y, t

            x, y, _ = relative(left)
            x2, y2, t = relative(right)
            dx, dy = x2 - x, y2 - y
            length = dx * dx + dy * dy
            u = max(0.0, min(1.0, -(x * dx + y * dy) / length)) if length else 0.0
            padding = max_speed * dt / 2 + ACCEL_LIMIT * dt * dt / 8
            best = min(
                best,
                math.hypot(x + u * dx, y + u * dy)
                - own_radius
                - self.envelope(t)
                - padding,
            )
        if not math.isfinite(best):
            raise ValueError("incomplete candidate")
        return best


def measurement(d, pose):
    if (
        type(d.get("robot_track_id")) is not int
        or not 0 < d["robot_track_id"] < 2**53
        or d.get("temporal_recovery") is not False
        or d.get("class_id") != 1
        or not 0.25 <= d["confidence"] <= 1
    ):
        raise ValueError("weak or missing robot ID")
    face = d["robot_observation"]
    if face["source"] != "stereo_face_v1" or face["frame"] != FRAME:
        raise ValueError("wrong frame")
    f, l = face["face_xy_m"]
    radius = face["radius_m"]
    if (
        not all(
            type(v) in (float, int) and math.isfinite(v)
            for v in (f, l, radius, d["confidence"])
        )
        or f <= 0
        or math.hypot(f, l) > 15
        or not 0.16 <= radius <= 1.6
    ):
        raise ValueError("bad face")
    x, y, h = pose
    return (
        d["robot_track_id"],
        x + math.cos(h) * f - math.sin(h) * l,
        y + math.sin(h) * f + math.cos(h) * l,
        radius,
    )


class TrafficShadow:
    """One independent time history per camera-local track. Requires a validated inbox trace."""

    def __init__(self, source):
        if type(source) is not VisionSource or source.kind != "object":
            raise ValueError("object source required")
        self.source = source
        self.reset()

    def reset(self):
        self.history = {}
        self.unranged = 0
        self.last = None
        self.epoch = None

    def evaluate(self, request, reply, trace, policy):
        baseline = reply["selected_task_id"]
        try:
            entry = next(
                e for e in trace["observations"] if e["source"] == self.source.identity
            )
            tracks = self.update(request["prediction_request"], entry)
            cutoff = trace["robot_cutoff_us"]
            eligible = []
            veto = []
            clearances = {}
            for task in reply["rankings"]:
                if not task["eligible"]:
                    continue
                if task["kind"] != "HOLD":
                    outcome = task["outcome"]
                    radius = (
                        policy.footprint_radius_m
                        + policy.clearance_margin_m
                        + outcome["uncertainty_radius_m"]
                    )
                    margins = [
                        t.clearance(
                            outcome["samples"],
                            cutoff,
                            radius,
                            policy.wire_policy.max_speed_mps,
                        )
                        for t in tracks
                    ]
                    if margins:
                        clearances[task["task_id"]] = min(margins)
                        if min(margins) <= 0:
                            veto.append(task["task_id"])
                            continue
                eligible.append(task["task_id"])
            # Missing range cannot clear a lane. Keep other robots visible for analysis.
            partial = self.unranged > 0
            return dict(
                status="incomplete" if partial else "shadow",
                baseline=baseline,
                proposed=eligible[0] if eligible and not partial else None,
                unranged_robots=self.unranged,
                vetoed=veto,
                clearance_m=clearances,
                tracks=[t.describe(cutoff) for t in tracks],
                influences_commands=False,
            )
        except (ValueError, KeyError, StopIteration, TypeError, OverflowError) as err:
            self.reset()
            return dict(
                status="unavailable",
                baseline=baseline,
                proposed=None,
                tracks=[],
                reason=str(err)[:96],
                influences_commands=False,
            )

    def update(self, r, e):
        if not e["eligible_at_robot_cutoff"]:
            raise ValueError("no fresh mapped camera frame")
        stamp = e["capture_robot_us"]
        cutoff = r["history_cutoff_us"]
        if not 0 <= cutoff - stamp <= MAX_GAP_US:
            raise ValueError("capture age")
        epoch = (r["epoch"], r["source"], e["boot_id"], e["connection_epoch"])
        if self.epoch != epoch:
            self.reset()
            self.epoch = epoch
        if self.last is not None:
            seq, old = self.last
            if (seq, old) == (e["packet_seq"], stamp):
                return self.forecasts(cutoff)
            if stamp <= old or e["packet_seq"] <= seq:
                raise ValueError("out of order")
        pose = pose_at(r["history"], stamp)
        if pose is None:
            raise ValueError("no pose at capture")
        if not e["traffic_timing_verified"]:
            raise ValueError("camera delay unverified")
        self.history = {
            k: v for k, v in self.history.items() if stamp - v[-1][0] <= MAX_GAP_US
        }
        seen = set()
        self.unranged = 0
        for d in e["traffic_detections"]:
            key = d.get("robot_track_id")
            if type(key) is not int or key <= 0 or key in seen:
                raise ValueError("duplicate or invalid track")
            seen.add(key)
            if "robot_observation" not in d:
                self.unranged += 1
                continue
            k, x, y, radius = measurement(d, pose)
            series = self.history.get(k, [])
            if series:
                old, a, b, _ = series[-1]
                if math.hypot(x - a, y - b) > 0.18 + SPEED_LIMIT * (stamp - old) / 1e6:
                    raise ValueError("track jump")
            self.history[k] = [s for s in series if stamp - s[0] <= WINDOW_US][-31:] + [
                (stamp, x, y, radius)
            ]
        # The coherent inbox already bounds the observations per packet. Fail
        # closed on sustained ID churn instead of discarding a nearby track.
        if len(self.history) > 256:
            raise ValueError("track churn")
        self.last = e["packet_seq"], stamp
        return self.forecasts(cutoff)

    def forecasts(self, cutoff):
        results = []
        for k, series in self.history.items():
            stamp, x, y, _ = series[-1]
            if cutoff - stamp <= MAX_GAP_US:
                results.append(
                    Forecast(
                        k, stamp, (x, y), max(s[3] for s in series), *motion(series)
                    )
                )
        return results
