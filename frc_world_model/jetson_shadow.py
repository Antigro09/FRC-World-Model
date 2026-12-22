"""Bounded read-only Kitbot DriveV1 inference. No actuator or network output."""

import hashlib
import json
import math
from collections import deque
from pathlib import Path

import numpy as np

TOPIC = "/WorldModel/DriveV1"
STEP = 20_000
WINDOW = 16
MAX_AGE = 60_000
DEADLINE_MS = 15.0
NAMES = ("keep_last_request", "request_zero")
ARTIFACTS = ("weights.f32", "model.onnx", "normalization.json", "reference.json")


def hashes(folder):
    return {k: hashlib.sha256((folder / k).read_bytes()).hexdigest() for k in ARTIFACTS}


class History:
    def __init__(self, *, simulation=False):
        self.simulation = simulation
        self.rows = deque(maxlen=WINDOW)
        self.reason = "waiting"
        self.generation = 0

    def clear(self, reason):
        if self.rows:
            self.generation += 1
        self.rows.clear()
        self.reason = reason

    def push(self, row, now_us):
        if (
            len(row) != 17
            or not all(type(x) in (float, int) and math.isfinite(x) for x in row)
            or not all(0 <= x < 2**53 and int(x) == x for x in row[:7])
            or row[5] not in (0, 1)
            or (not self.simulation and row[5] != 1)
            or row[6] != int(self.simulation)
            or not 0 < row[16] <= 1
            or max(map(abs, row[7:16])) > 1e5
        ):
            self.clear("invalid sample")
            return False
        if not 0 <= now_us - row[1] <= MAX_AGE or not 0 <= row[1] - row[2] <= 10_000:
            self.clear("invalid clock or stale state")
            return False
        if self.rows:
            last = self.rows[-1]
            if (
                row[0] != last[0] + 1
                or tuple(row[3:6]) != last[3:6]
                or row[2] <= last[2]
                or abs(row[1] - last[1] - STEP) > 4000
            ):
                self.clear("gap or estimator revision")
        self.rows.append(tuple(row))
        if (
            len(self.rows) == WINDOW
            and abs(row[1] - self.rows[0][1] - (WINDOW - 1) * STEP) > 4000
        ):
            self.clear("history off grid")
            return False
        self.reason = "ready" if len(self.rows) == WINDOW else "building history"
        return len(self.rows) == WINDOW


class Predictor:
    def __init__(self, folder, *, cuda_library=None):
        folder = Path(folder)
        if hashes(folder) != json.loads((folder / "checksums.json").read_text()):
            raise ValueError("Shadow package checksum mismatch")
        meta = json.loads((folder / "normalization.json").read_text())
        self.sm, self.ss, self.am, self.asc = (
            np.array(meta[k][p], np.float64)
            for k in ("state", "action")
            for p in ("centers", "scales")
        )
        if (
            meta["state"]["layout"]["names"]
            != [
                "x_m",
                "y_m",
                "heading_rad",
                "vx_robot_mps",
                "vy_robot_mps",
                "omega_radps",
            ]
            or meta["action"]["layout"]["names"] != meta["state"]["layout"]["names"][3:]
            or self.sm.shape != (6,)
            or self.ss.shape != (6,)
            or self.am.shape != (3,)
            or self.asc.shape != (3,)
            or not all(
                np.isfinite(x).all() for x in (self.sm, self.ss, self.am, self.asc)
            )
            or not np.all(self.ss > 0)
            or not np.all(self.asc > 0)
        ):
            raise ValueError("Wrong normalization metadata")
        self.backend = "cpu"
        if cuda_library is not None:
            from .forecast_cuda import CudaRollout

            self.backend = "cuda-graph"
            self.run = CudaRollout(cuda_library, folder / "weights.f32")
        else:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            session = ort.InferenceSession(
                str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"]
            )
            self.run = lambda st, act, future: session.run(
                None, {"states": st, "actions": act, "future": future}
            )[0]
        self.error = 0.0
        refs = json.loads((folder / "reference.json").read_text())
        if len(refs) < 8:
            raise ValueError("Incomplete reference")
        for st, act, future, want in refs:
            actual = self.raw(st, act, future)
            expected = np.asarray(want)
            if expected.shape != actual.shape or not np.isfinite(expected).all():
                raise ValueError("Invalid reference")
            self.error = max(self.error, float(np.max(np.abs(actual - expected))))
        if self.error > 2e-5:
            raise ValueError("Export drift")

    def raw(self, st, act, future):
        args = tuple(np.asarray(x, np.float32) for x in (st, act, future))
        if tuple(x.shape for x in args) != ((2, 16, 6), (2, 16, 3), (2, 8, 3)):
            raise ValueError("Wrong forecast input dimensions")
        result = self.run(*args)
        if result.shape != (3, 2, 8, 6) or not np.isfinite(result).all():
            raise ValueError("Invalid forecast")
        return result

    def forecast(self, history):
        if len(history.rows) != WINDOW:
            raise ValueError("Incomplete history")
        rows = np.asarray(history.rows, np.float64)
        x, y, yaw = rows[-1, 7:10]
        c, s = math.cos(yaw), math.sin(yaw)
        rotation = np.array([[c, -s], [s, c]])
        st = rows[:, 7:13].copy()
        st[:, :2] = (st[:, :2] - [x, y]) @ rotation
        st[:, 2] = (st[:, 2] - yaw + math.pi) % math.tau - math.pi
        states = np.broadcast_to((st - self.sm) / self.ss, (2, WINDOW, 6))
        actions = np.broadcast_to((rows[:, 13:16] - self.am) / self.asc, (2, WINDOW, 3))
        requests = np.array([rows[-1, 13:16], np.zeros(3)])
        future = np.broadcast_to(((requests - self.am) / self.asc)[:, None], (2, 8, 3))
        members = self.raw(states, actions, future)
        mean = members.mean(axis=0) * self.ss + self.sm
        mean[:, :, :2] = mean[:, :, :2] @ rotation.T + [x, y]
        mean[:, :, 2] = (mean[:, :, 2] + yaw + math.pi) % math.tau - math.pi
        return {
            "shadow_only": True,
            "trained_on": "simulation",
            "sequence": int(rows[-1, 0]),
            "cutoff_us": int(rows[-1, 1]),
            "simulation": history.simulation,
            "step_us": STEP,
            "origin": [x, y, yaw],
            "candidates": dict(zip(NAMES, mean.tolist())),
        }
