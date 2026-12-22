"""Run the Kitbot motion predictor at 50 Hz alongside the actual Custom Vision camera."""

import argparse
import csv
import io
import json
import math
import threading
import time
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from frc_world_model.jetson_shadow import DEADLINE_MS, History, Predictor


def summary(values):
    return {
        "p50_p95_p99_max": np.percentile(values, [50, 95, 99, 100]).tolist(),
        "count": len(values),
        "at_least_15ms": sum(int(x >= DEADLINE_MS) for x in values),
        "at_least_20ms": sum(int(x >= 20) for x in values),
    }


def camera():
    with urlopen("http://127.0.0.1:5801/api/status", timeout=2) as r:
        s = json.load(r)["intake_objects"]
    if (
        not s["connected"]
        or s["backend"] != "tensorrt"
        or not s["inference_timings"]["cuda_preprocess"]
    ):
        raise RuntimeError("Live camera unavailable")
    return s


def bench(folder, seconds, cuda_library=None):
    model = Predictor(folder, cuda_library=cuda_library)
    history = History(simulation=True)

    def step(i):
        t = i * 0.02
        now = 1_000_000 + i * 20000
        row = [
            i,
            now,
            now - 2000,
            0,
            0,
            1,
            1,
            0.2 * math.sin(t),
            0.3 * math.cos(t),
            0.1 * t,
            0.2 * math.cos(t),
            -0.3 * math.sin(t),
            0.1,
            0.21 * math.cos(t),
            -0.31 * math.sin(t),
            0.12,
            1.0,
        ]
        if history.push(row, now):
            json.dumps(model.forecast(history), allow_nan=False)

    for i in range(64):
        step(i)
    first = camera()
    samples = {}
    done = threading.Event()

    def collect():
        while True:
            finish = done.wait(5)
            with urlopen("http://127.0.0.1:5801/api/performance.csv", timeout=2) as r:
                for row in csv.DictReader(io.StringIO(r.read().decode())):
                    if row["pipeline"] == "intake_objects":
                        samples[int(row["frame_id"])] = row
            if finish:
                return

    worker = threading.Thread(target=collect)
    worker.start()
    times = []
    total = []
    begin = time.monotonic_ns()
    for i in range(seconds * 50):
        due = begin + i * 20_000_000
        wait = due - time.monotonic_ns()
        if wait > 0:
            time.sleep(wait / 1e9)
        start = time.monotonic_ns()
        step(i + 64)
        end = time.monotonic_ns()
        times.append((end - start) / 1e6)
        total.append((end - due) / 1e6)
    last = camera()
    done.set()
    worker.join()
    if last["boot_id"] != first["boot_id"]:
        raise RuntimeError("Camera restarted")
    rows = [samples[i] for i in range(first["frame_id"] + 1, last["frame_id"] + 1)]
    return {
        "backend": model.backend,
        "wm_step_ms": summary(times),
        "wm_from_due_ms": summary(total),
        "boot_id_stable": True,
        "vision_fps": len(rows)
        * 1e6
        / (last["capture_monotonic_us"] - first["capture_monotonic_us"]),
        "reader_skips": last["dropped_frames"] - first["dropped_frames"],
        "max_reference_error": model.error,
        "vision": {
            k: summary([float(r[k]) for r in rows])
            for k in ("gpu_step_ms", "detector_ms", "latency_ms")
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seconds", type=int, default=60)
    p.add_argument("--package", type=Path, default=Path("build/jetson"))
    p.add_argument("--cuda-library", type=Path)
    args = p.parse_args()
    print(json.dumps(bench(args.package, args.seconds, args.cuda_library), indent=2))
