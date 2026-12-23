"""Read-only PCS telemetry audit. Never join trajectories across Teleop enables."""

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from frc_world_model.drive_import import TOPIC
from frc_world_model.jetson_shadow import History

RUN = "/Kitbot/PCS/RunV1"
CAMERAS = {
    "/Kitbot/OrangePiTags/rawPacket": "tags",
    "/Kitbot/JetsonObjects/rawPacket": "objects",
}
TYPES = {
    TOPIC: "double[]",
    RUN: "double[]",
    "systemTime": "int64",
    "/Kitbot/TimingSource": "string",
    "/Kitbot/Decision": "string",
    "DS:estop": "boolean",
    "DS:enabled": "boolean",
    **dict.fromkeys(CAMERAS, "string"),
}


@dataclass
class Run:
    number: int
    samples: np.ndarray
    drive: np.ndarray
    start_unix_ms: int | None = None

    def summary(self):
        a, s = self.drive, self.samples
        h = History()
        valid = [h.push(row.tolist(), row[1]) for row in a]
        speed = np.linalg.norm(a[:, 10:12], axis=1)
        age = a[:, 1] - a[:, 2]
        # Count only adjacent accepted samples within this enable.
        contiguous = np.diff(a[:, 0]) == 1
        contiguous &= np.all(a[1:, 3:6] == a[:-1, 3:6], axis=1)
        delta = np.diff(a[:, 2])
        contiguous &= (delta > 0) & (delta <= 40_000)
        return {
            "run": self.number,
            "duration_s": round(float(s[-1, 3]) / 1e6, 4),
            "rows": len(a),
            "moving_rows": int((speed >= 0.1).sum()),
            "moving_s": round(
                float(delta[contiguous & (speed[:-1] >= 0.1)].sum()) / 1e6, 4
            ),
            "odometry_m": round(
                float(
                    np.linalg.norm(np.diff(a[:, 7:9], axis=0)[contiguous], axis=1).sum()
                ),
                3,
            ),
            "peak_mps": round(float(speed.max(initial=0)), 3),
            "peak_abs_radps": round(float(np.abs(a[:, 12]).max(initial=0)), 3),
            "min_voltage": round(float(s[:, 13].min()), 3),
            "under_8v_rows": int((s[:, 13] < 8).sum()),
            "stale_or_gyro": int(((age < 0) | (age > 10_000) | (a[:, 5] != 1)).sum()),
            "off_cadence_steps": int((np.abs(np.diff(a[:, 1]) - 20_000) > 4000).sum()),
            "ready": sum(valid),
            "nine_ready": sum(all(valid[i : i + 9]) for i in range(len(valid) - 8)),
        }


def split_runs(samples, drive):
    """Match applied records by order, cumulative count, FPGA clock and odometry age.

    DriveV1's sequence also advances on stopMotor. It is not the PCS row count.
    Reject partial/mismatched sessions rather than guessing a correspondence.
    """
    s = np.asarray(samples, dtype=float)
    a = np.asarray(drive, dtype=float)
    if not a.size:
        a = np.empty((0, 17))
    if (
        s.ndim != 2
        or s.shape[1] != 14
        or not len(s)
        or a.ndim != 2
        or a.shape[1] != 17
        or not np.isfinite(a).all()
        or not np.isfinite(s).all()
        or np.any(s[:, 0] != 1)
        or s[0, 1] != 1
        or not np.isin(np.diff(s[:, 1]), [0, 1]).all()
        or np.any(np.diff(s[:, 2]) <= 0)
        or not np.isin(s[:, [4, 5, 9]], [0, 1]).all()
        or np.any(s[:, 10] != np.cumsum(s[:, 9]))
        or np.any(a[:, 6] != 0)
        or not np.isin(a[:, 5], [0, 1]).all()
        or np.any(a[:, :7] < 0)
        or np.any(a[:, :7] >= 2**53)
        or not np.equal(a[:, :7], np.floor(a[:, :7])).all()
        or np.any(np.diff(a[:, 0]) <= 0)
        or np.any(np.diff(a[:, 1]) <= 0)
        or np.any((a[:, 16] <= 0) | (a[:, 16] > 1))
    ):
        raise ValueError("Invalid real PCS or DriveV1 stream")
    idx = np.flatnonzero(s[:, 9])
    accepted = s[idx]
    if (
        len(idx) != len(a)
        or np.any(accepted[:, 4:6] != 1)
        or np.any(a[:, 1] < accepted[:, 2])
        or np.any(idx == len(s) - 1)
        or np.any(a[:, 1] >= s[idx + 1, 2])
        or np.any(a[:, 1] - a[:, 2] != accepted[:, 12])
    ):
        raise ValueError("DriveV1 and applied PCS rows do not match")
    result = []
    for number in np.unique(s[:, 1]):
        part = s[s[:, 1] == number]
        if (
            len(part) < 2
            or part[-1, 4]
            or not part[:-1, 4].all()
            or np.any(part[:, 3] != part[:, 2] - part[0, 2])
        ):
            raise ValueError("PCS enable is incomplete")
        result.append(Run(int(number), part, a[accepted[:, 1] == number]))
    return result


def read_recording(path: Path):
    from wpiutil.log import DataLogReader

    reader = DataLogReader(str(path))
    if not reader.isValid():
        raise ValueError("Invalid WPILOG")
    active = {}
    sources, samples, drive = [], [], []
    enabled, stops, clocks = [], [], []
    decisions = Counter()
    cameras = {
        camera: Counter(packets=0, connected=0, with_frame=0, invalid_json=0)
        for camera in CAMERAS.values()
    }
    for record in reader:
        if record.isStart():
            info = record.getStartData()
            if info.name in TYPES:
                if (
                    info.name in active.values()
                    or info.type != TYPES[info.name]
                    or info.entry in active
                ):
                    raise ValueError("Ambiguous PCS channel")
                active[info.entry] = info.name
            elif info.entry in active:
                raise ValueError("Unexpected PCS channel replacement")
        elif record.isFinish():
            active.pop(record.getFinishEntry(), None)
        elif not record.isControl():
            name = active.get(record.getEntry())
            if name == TOPIC:
                drive.append(record.getDoubleArray())
            elif name == RUN:
                samples.append(record.getDoubleArray())
            elif name == "systemTime":
                clocks.append((record.getTimestamp(), record.getInteger()))
            elif name == "/Kitbot/TimingSource":
                sources.append(record.getString())
            elif name == "/Kitbot/Decision":
                decisions[record.getString()] += 1
            elif name == "DS:enabled" and record.getBoolean():
                enabled.append(record.getTimestamp())
            elif name == "DS:estop" and record.getBoolean():
                stops.append(record.getTimestamp())
            elif name in CAMERAS:
                counts = cameras[CAMERAS[name]]
                counts["packets"] += 1
                try:
                    packet = json.loads(record.getString())
                    if not isinstance(packet, dict):
                        raise TypeError("Invalid packet")
                    counts["connected"] += int(packet.get("connected") is True)
                    counts["with_frame"] += int(packet.get("frame_id", 0) > 0)
                except (ValueError, TypeError):
                    counts["invalid_json"] += 1
    if sources != ["ROBORIO"]:
        raise ValueError("Expected a single real roboRIO clock")
    runs = split_runs(samples, drive)
    # Only the private viewer uses wall time. Model alignment always uses FPGA time.
    for run in runs:
        start = int(run.samples[0, 2])
        for t, wall in reversed(clocks):
            if t <= start:
                run.start_unix_ms = (wall + start - t) // 1000
                break
    audit = {
        "enables": len(enabled),
        "estop_assertions": len(stops),
        "estop_after_enable_ms": [
            round((t - max(e for e in enabled if e <= t)) / 1000, 3)
            if any(e <= t for e in enabled)
            else None
            for t in stops
        ],
        "decision_transitions": dict(decisions),
        "camera_packets": {k: dict(v) for k, v in cameras.items()},
        "runs": [r.summary() for r in runs],
    }
    if sum(r["ready"] for r in audit["runs"]) != samples[-1][11]:
        raise ValueError("Replayed input histories disagree with the robot counter")
    return runs, audit
