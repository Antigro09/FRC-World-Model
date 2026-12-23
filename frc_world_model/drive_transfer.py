"""Read-only XY transfer head for continued driving, never a control request."""

import json
from pathlib import Path

import numpy as np

DT = np.arange(1, 9) * 0.02


def features(rows, original_xy, *, pcs=False):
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
    terms = [original - base, motion, travel(*gap), travel(*trend)]
    if pcs:
        # Only commands at/before the forecast cutoff. The PCS drive controller
        # limits velocity changes to 4 m/s², i.e. 0.08 m/s per nominal tick.
        # A sustained ramp is different from a small stick correction.
        u = a[:, 13:15]
        recent = u[-1] - u[-2]
        ramp = min(1.0, np.linalg.norm(recent) / 0.08) ** 4
        delta = travel(*recent)
        terms.extend(
            (
                delta,
                travel(*(u[-2] - u[-4])),
                travel(-vy, vx) * (0.1 * omega),
                travel(*(u[-4] - u[-7])),
                delta * ramp,
            )
        )
    basis = np.stack(terms, axis=-1)
    # No future requests or measured future labels are available to the selector.
    regime = int(np.linalg.norm(gap) >= 0.12)
    return base, basis, regime


def fit(samples, *, prior=None, ridge=0.1):
    """Fit one ridge readout per horizon, sharing parameters across x and y."""
    if not samples:
        raise ValueError("No valid training histories")
    x = np.stack([r["basis"] for r in samples]) / DT[None, :, None, None]
    y = np.stack([r["target"] - r["base"] for r in samples]) / DT[None, :, None]
    # Unknown future input changes can dominate least squares. Huber IRLS
    # bounds their influence. Regularize around the previous readout when
    # fine-tuning. The default zero coefficient prior means constant twist.
    shape = (len(DT), x.shape[-1])
    anchor = np.zeros(shape) if prior is None else np.asarray(prior, dtype=float)
    if (
        anchor.shape != shape
        or not np.isfinite(anchor).all()
        or not np.isfinite(ridge)
        or ridge <= 0
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Invalid samples, readout prior or ridge penalty")
    w = anchor.copy()
    for _ in range(24):
        err = np.linalg.norm(y - np.einsum("ntij,tj->nti", x, w), axis=-1)
        importance = 0.03 / np.maximum(0.03, err)
        gram = np.einsum("nt,ntij,ntik->tjk", importance, x, x)
        rhs = np.einsum("nt,ntij,nti->tj", importance, x, y)
        w = np.linalg.solve(
            gram + np.eye(shape[1]) * ridge, (rhs + ridge * anchor)[..., None]
        )[..., 0]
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
        self.pcs = spec["schema"] == "drive-transfer-v2"
        if (
            spec["schema"] not in ("drive-transfer-v1", "drive-transfer-v2")
            or spec["base"] != checksum
            or self.weights.shape != (8, 9 if self.pcs else 4)
            or not np.isfinite(self.weights).all()
            or not isinstance(self.allow, list)
            or len(self.allow) != 2
            or any(type(v) is not bool for v in self.allow)
            # Only one PCS recording contributed full windows. The new
            # head may be inspected, never promoted by editing the flags.
            or (self.pcs and any(self.allow))
        ):
            raise ValueError("Incompatible transfer head")
        self.model = model
        self.backend, self.error = model.backend, model.error

    def forecast(self, history):
        result = self.model.forecast(history)
        if history.simulation:
            return result
        xy = np.asarray(result["candidates"]["keep_last_request"])[:, :2]
        inputs = features(history.rows, xy, pcs=self.pcs)
        src, selected = select(history.rows, *inputs, self.weights, self.allow)
        if self.pcs:
            candidate = predict(inputs[0], inputs[1], self.weights)
            if not np.isfinite(candidate).all():
                raise ValueError("Non-finite PCS trajectory")
            result["pcs_candidate_xy"] = {
                "shadow_only": True,
                "field_m": candidate.tolist(),
            }
        result["continued_motion_xy"] = {"source": src, "field_m": selected.tolist()}
        return result
