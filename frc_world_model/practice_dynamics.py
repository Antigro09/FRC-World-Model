"""Small command-conditioned rigid-body model for slow, bare-base approaches."""

from dataclasses import dataclass
import math
import numpy as np

from .jetson_shadow import History


@dataclass(frozen=True)
class Axis:
    # First-order velocity update per 20 ms. Drag in m/s or rad/s, before gain.
    response: float
    drag: float
    gain: float

    def __post_init__(self):
        if not (0 < self.response <= 1 and 0 <= self.drag < 1 and 0 < self.gain <= 2):
            raise ValueError("Invalid response model")


def segments(path):
    """Separate enables, resets, gyro failures, timing gaps and invalid samples."""
    from wpiutil.log import DataLogReader
    from .drive_import import TOPIC

    reader = DataLogReader(str(path))
    if not reader.isValid():
        raise ValueError("Not a WPILOG")
    names, rows = {}, []
    enabled = False
    for record in reader:
        if record.isStart():
            info = record.getStartData()
            names[info.entry] = info.name
            continue
        name = names.get(record.getEntry())
        if name == "DS:enabled":
            enabled = record.getBoolean()
        elif name == "DS:estop" and record.getBoolean():
            enabled = False
        elif enabled and name == TOPIC:
            row = record.getDoubleArray()
            # Reuse the real-gyro, finite, sensor age and real-hardware rules.
            check = History()
            if len(row) == 17:
                check.push(row, row[1])
            if check.rows:
                if rows:
                    p = rows[-1]
                    if (
                        p[0] + 1 != row[0]
                        or p[3:7] != row[3:7]
                        or abs(row[1] - p[1] - 20000) > 4000
                        or row[2] <= p[2]
                    ):
                        yield np.array(rows)
                        rows = []
                rows.append(row)
                continue
        else:
            continue
        if rows:
            yield np.array(rows)
            rows = []
    if rows:
        yield np.array(rows)


def windows(blocks, steps=8):
    """One observation beyond the last command. Never bridge a gap."""
    for block in blocks:
        for i in range(len(block) - steps):
            w = block[i : i + steps + 1]
            if (
                np.max(abs(w[:, 1] - w[0, 1] - 20000 * np.arange(steps + 1))) <= 4000
                and abs(w[-1, 2] - w[0, 2] - steps * 20000) <= 4000
            ):
                yield w


def fit_axis(data, angular):
    """Fit eight-step response using logged commands, only on training runs."""
    cols = slice(12, 13) if angular else slice(10, 12)
    u = data[:, :-1, cols.start + 3 : cols.stop + 3]
    v = data[:, :, cols]
    size = np.linalg.norm(u, axis=2, keepdims=True)
    if len(v) < 20 or np.max(size) < 0.05:
        raise ValueError("Insufficient motion")
    best = math.inf
    result = None
    # The single gain is shared across x and y, so turning the base does not
    # change its translational drag. Robust loss limits isolated wheel spikes.
    for a in (0.08, 0.12, 0.16, 0.2, 0.25, 0.32, 0.4, 0.5, 0.65, 0.8, 1.0):
        powers = (1 - a) ** np.arange(1, 9)[None, :, None]
        residual = v[:, 1:] - powers * v[:, :1]
        for drag in np.linspace(0, 0.15 if angular else 0.075, 31):
            target = u * np.maximum(0, 1 - drag / np.maximum(size, 1e-9))
            for i in range(8):
                target[:, i] *= a
                if i:
                    target[:, i] += (1 - a) * target[:, i - 1]
            gain = np.clip(
                np.sum(target * residual) / (np.sum(target**2) + 1e-10), 0.4, 1.5
            )
            error = target * gain - residual
            loss = np.mean(np.hypot(error, 0.02))
            if loss < best:
                best = loss
                result = Axis(a, float(drag), float(gain))
    return result


def rollout(state, commands, linear, angular):
    """Predict pose after each body-frame action. Input [x,y,yaw,vx,vy,omega]."""
    x, y, yaw, vx, vy, w = state
    poses = []
    for ux, uy, uw in commands:
        scale = linear.gain * max(0.0, 1 - linear.drag / max(1e-9, math.hypot(ux, uy)))
        spin = angular.gain * math.copysign(max(0.0, abs(uw) - angular.drag), uw)
        nx = vx + linear.response * (ux * scale - vx)
        ny = vy + linear.response * (uy * scale - vy)
        nw = w + angular.response * (spin - w)
        mid = yaw + 0.005 * (w + nw)
        c, s = math.cos(mid), math.sin(mid)
        x += 0.01 * (c * (vx + nx) - s * (vy + ny))
        y += 0.01 * (s * (vx + nx) + c * (vy + ny))
        yaw += 0.01 * (w + nw)
        poses.append((x, y, yaw))
        vx, vy, w = nx, ny, nw
    return np.array(poses)
