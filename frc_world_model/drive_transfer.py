"""Read-only XY transfer head for continued driving, never a control request."""

import json
from pathlib import Path

import numpy as np

DT = np.arange(1, 9) * 0.02


def features(rows, original_xy):
    """Return body-twist baseline and rotation-equivariant residual basis in field axes."""
    a = np.asarray(rows, dtype=float)
    original = np.asarray(original_xy, dtype=float)
    if (
        a.shape != (16, 17)
        or original.shape != (8, 2)
        or not np.isfinite(a).all()
        or not np.isfinite(original).all()
    ):
        raise ValueError("Invalid motion history or forecast")
    x, y, q, vx, vy, omega, ux, uy = a[-1, 7:15]
    half = omega * DT / 2
    c, s = np.cos(q + half), np.sin(q + half)
    scale = DT * np.sinc(half / np.pi)

    def travel(v, w):
        return scale[:, None] * np.column_stack((c * v - s * w, s * v + c * w))

    motion = travel(vx, vy)
    base = motion + [x, y]
    gap = np.array([ux - vx, uy - vy])
    trend = a[-1, 10:12] - a[-4:-1, 10:12].mean(axis=0)
    basis = np.stack((original - base, motion, travel(*gap), travel(*trend)), axis=-1)
    # No future requests or measured future labels are available to the selector.
    regime = int(np.linalg.norm(gap) >= 0.12)
    return base, basis, regime


def fit(samples):
    """Fit one ridge readout per horizon, sharing parameters across x and y."""
    if not samples:
        raise ValueError("No valid training histories")
    x = np.stack([r["basis"] for r in samples]) / DT[None, :, None, None]
    y = np.stack([r["target"] - r["base"] for r in samples]) / DT[None, :, None]
    # Unknown future input changes can dominate least squares. Huber IRLS
    # bounds their influence. The zero coefficient prior means constant twist.
    w = np.zeros((8, 4))
    for _ in range(24):
        err = np.linalg.norm(y - np.einsum("ntij,tj->nti", x, w), axis=-1)
        importance = 0.03 / np.maximum(0.03, err)
        gram = np.einsum("nt,ntij,ntik->tjk", importance, x, x)
        rhs = np.einsum("nt,ntij,nti->tj", importance, x, y)
        w = np.linalg.solve(gram + np.eye(4) * 0.1, rhs[..., None])[..., 0]
    return w


def predict(base, basis, weights):
    return base + np.einsum("tij,tj->ti", basis, weights)


def train(samples):
    """Select regimes using inner whole-log validation only."""
    logs = sorted({r["log"] for r in samples})
    scores = [[], []]
    if len(logs) >= 3:
        for log in logs:
            weights = fit([r for r in samples if r["log"] != log])
            for r in samples:
                if r["log"] == log:
                    xy = predict(r["base"], r["basis"], weights)
                    scores[r["regime"]].append(
                        (
                            log,
                            *[
                                np.linalg.norm(p[-1] - r["target"][-1])
                                for p in (xy, r["base"])
                            ],
                        )
                    )
    allow = []
    for group in scores:
        supported = len({x[0] for x in group}) >= 3 and len(group) >= 12
        if supported:
            errors = np.array([x[1:] for x in group])
            learned, cv = errors.mean(axis=0)
            tail = np.percentile(errors, 95, axis=0)
            median = np.median(errors, axis=0)
            supported = (
                learned < 0.95 * cv and tail[0] <= tail[1] and median[0] <= median[1]
            )
            # A single long recording must not hide losses on shorter runs.
            for log in {x[0] for x in group}:
                per_log = np.mean([x[1:] for x in group if x[0] == log], axis=0)
                supported = supported and per_log[0] <= per_log[1]
        allow.append(bool(supported))
    return fit(samples), allow


def select(rows, base, basis, regime, weights, allow):
    a = np.asarray(rows)
    # Outside this low-speed commissioning envelope, always use measured twist.
    trusted = (
        allow[regime]
        and np.max(np.linalg.norm(a[:, 10:12], axis=1)) <= 0.55
        and np.max(np.linalg.norm(a[:, 13:15], axis=1)) <= 0.51
        and np.max(np.abs(a[:, [12, 15]])) <= 0.8
    )
    if trusted:
        return "transfer", predict(base, basis, weights)
    return "constant_velocity", base


class MotionReview:
    """Opt-in shadow sidecar. Preserve both original counterfactual trajectories."""

    def __init__(self, model, path, checksum):
        spec = json.loads(Path(path).read_text())
        self.weights = np.asarray(spec["weights"], dtype=float)
        self.allow = spec["allow"]
        if (
            spec["schema"] != "drive-transfer-v1"
            or spec["base"] != checksum
            or self.weights.shape != (8, 4)
            or not np.isfinite(self.weights).all()
            or not isinstance(self.allow, list)
            or len(self.allow) != 2
            or any(type(v) is not bool for v in self.allow)
        ):
            raise ValueError("Incompatible transfer head")
        self.model = model
        self.backend, self.error = model.backend, model.error

    def forecast(self, history):
        result = self.model.forecast(history)
        if history.simulation:
            return result
        xy = np.asarray(result["candidates"]["keep_last_request"])[:, :2]
        src, selected = select(
            history.rows, *features(history.rows, xy), self.weights, self.allow
        )
        result["continued_motion_xy"] = {"source": src, "field_m": selected.tolist()}
        return result
