"""Isolated localhost DriveV1 and stereo fixtures while a real V8 camera is running."""

import argparse
import csv
import gc
import io
import json
import math
import multiprocessing as mp
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path
from urllib.request import urlopen

import ntcore

from frc_world_model.jetson_runtime import connect, dashboard, prepare_process
from frc_world_model.jetson_shadow import TOPIC, Predictor
from frc_world_model.traffic import FRAME
from frc_world_model.vision_inbox import CONTRACT
from tools.bench_pair import camera, summary


def unused_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def source(port3, port4, count, ready, go, done, stop, traffic):
    server = ntcore.NetworkTableInstance.create()
    with tempfile.TemporaryDirectory() as tmp:
        server.startServer(tmp + "/fixture.json", "127.0.0.1", port3, port4)
        options = ntcore.PubSubOptions(
            periodic=0.005, sendAll=True, keepDuplicates=True
        )
        publisher = server.getDoubleArrayTopic(TOPIC).publish(options)
        observer = server.getStringTopic(
            "/CustomVision/jetson-objects/intake_objects/result"
        ).publish(options)
        packet = json.loads(
            (CONTRACT / "objects_compact_covariance_selection.json").read_text()
        )
        packet.pop("objects")
        packet["pipeline"] = "intake_objects"
        packet["timing"].update(
            capture_correction_verified=True, capture_correction_uncertainty_ms=2.0
        )
        ready.set()
        try:
            if not go.wait(15):
                raise TimeoutError("Client unavailable")
            start = time.monotonic_ns() + 20_000_000
            accept = ntcore._now() + 20_000
            for i in range(count):
                if stop.is_set():
                    break
                wait = (start + i * 20_000_000 - time.monotonic_ns()) / 1e9
                if wait > 0:
                    time.sleep(wait)
                now = accept + i * 20_000
                t = i * 0.02
                row = [
                    i,
                    now,
                    now - 2_000,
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
                publisher.set(row)
                if traffic and i % 2 == 0:
                    detections = []
                    for j in (1, 2):
                        detections.append(
                            {
                                "label": "robot",
                                "class_id": 1,
                                "confidence": 0.85,
                                "robot_track_id": j,
                                "temporal_recovery": False,
                                "bbox_xyxy": [
                                    150.0 * j,
                                    100.0,
                                    150.0 * j + 135.0,
                                    260.0,
                                ],
                                "robot_observation": {
                                    "source": "stereo_face_v1",
                                    "frame": FRAME,
                                    "face_xy_m": [2.2, 0.55 * math.sin(t) + j - 1.5],
                                    "radius_m": 0.4,
                                },
                            }
                        )
                    packet.update(
                        packet_seq=i // 2 + 1,
                        frame_id=i // 2 + 1,
                        capture_monotonic_us=now - 35_000,
                        capture_server_us=now - 35_000,
                        detections=detections,
                    )
                    observer.set(json.dumps(packet))
                server.flush()
            done.set()
            stop.wait(5)
        finally:
            publisher.close()
            observer.close()
            server.stopServer()
            ntcore.NetworkTableInstance.destroy(server)


def require_idle():
    from tools.bench_laptop import check_idle

    with urlopen("http://127.0.0.1:5802/api/status", timeout=2) as response:
        check_idle(json.load(response))


def bench(args):
    if args.idle_only:
        require_idle()
        camera()
    model = Predictor(args.package, cuda_library=args.cuda_library)
    port3, port4 = unused_port(), unused_port()
    while port4 == port3:
        port4 = unused_port()
    context = mp.get_context("spawn")
    ready, go, done, stop = [context.Event() for _ in range(4)]
    count = int(args.seconds * 50)
    producer = context.Process(
        target=source, args=(port3, port4, count, ready, go, done, stop, args.traffic)
    )
    producer.start()
    if not ready.wait(6):
        raise TimeoutError("No local server")
    prepare_process()
    pauses = []
    starts = {}

    def observe(phase, info):
        generation = info["generation"]
        if phase == "start":
            starts[generation] = time.monotonic_ns()
        elif generation in starts:
            pauses.append(
                (generation, (time.monotonic_ns() - starts.pop(generation)) / 1e6)
            )

    gc.callbacks.append(observe)
    runtime, sub = connect(model, loopback_port=port4)
    server = dashboard(runtime, args.preview_port)
    if args.preview_port:
        print(
            f"Simulated motion only at http://127.0.0.1:{server.server_port}/",
            file=sys.stderr,
            flush=True,
        )
    samples = {}
    done_reading = threading.Event()

    errors = []

    def collect():
        try:
            sample_camera()
        except (
            OSError,
            ValueError,
            KeyError,
            RuntimeError,
            csv.Error,
            TypeError,
        ) as exc:
            errors.append(exc)
            done_reading.set()

    def sample_camera():
        while True:
            finish = done_reading.wait(4)
            if args.idle_only:
                require_idle()
            with urlopen("http://127.0.0.1:5801/api/performance.csv", timeout=2) as r:
                for row in csv.DictReader(io.StringIO(r.read().decode())):
                    if row["pipeline"] == "intake_objects":
                        samples[int(row["frame_id"])] = row
            if finish:
                return

    try:
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            runtime.poll()
            if runtime.adapter.clock() is not None and runtime.connection[0]:
                break
            time.sleep(0.005)
        else:
            raise TimeoutError("No NT4 sync")
        time.sleep(0.15)
        runtime.poll()
        first = camera()
        worker = threading.Thread(target=collect, daemon=True)
        worker.start()
        measurements = []
        tracked = 0
        example = None
        deadline = time.monotonic() + args.seconds + 5
        go.set()
        while runtime.counts["received"] < count:
            if errors:
                raise errors[0]
            if time.monotonic() > deadline:
                break
            result = runtime.poll()
            if result is not None:
                measurements.append(result)
                estimate = runtime.latest[1]["forecast"]
                if estimate and len(estimate["traffic"].get("tracks", [])) == 2:
                    tracked += 1
                    example = estimate["traffic"]["tracks"][0]
            else:
                time.sleep(0.001)
        last = camera()
        done_reading.set()
        worker.join(3)
        if errors:
            raise errors[0]
        if worker.is_alive() or last["boot_id"] != first["boot_id"]:
            raise RuntimeError("Camera history incomplete")
        rows = [samples[i] for i in range(first["frame_id"] + 1, last["frame_id"] + 1)]
        before = runtime.status()
        time.sleep(0.08)
        runtime.poll()
        assert runtime.status()["forecast"] is None and not runtime.history.rows
        stop.set()
        producer.join(4)
        for _ in range(100):
            runtime.poll()
            if not runtime.connection[0]:
                break
            time.sleep(0.005)
        assert producer.exitcode == 0 and not runtime.status()["connected"]
        if not measurements:
            raise RuntimeError(str(before))
        return {
            "backend": model.backend,
            "simulated_drive": True,
            "max_gc_pause_ms": max((p[1] for p in pauses), default=0),
            "longest_service_samples": sorted(
                measurements, key=lambda item: item["processing"], reverse=True
            )[:3],
            "simulated_stereo": args.traffic,
            "sent": count,
            "counters": before["counters"],
            "expired_after_silence": True,
            "disconnected": True,
            "two_tracks": tracked,
            "example": example,
            "vision_counters": before["vision"]["counters"],
            "wm": {k: summary([r[k] for r in measurements]) for k in measurements[0]},
            "vision_fps": len(rows)
            * 1e6
            / (last["capture_monotonic_us"] - first["capture_monotonic_us"]),
            "reader_skips": last["dropped_frames"] - first["dropped_frames"],
            "vision": {
                k: summary([float(r[k]) for r in rows])
                for k in ("gpu_step_ms", "detector_ms", "latency_ms")
            },
        }
    finally:
        gc.callbacks.remove(observe)
        done_reading.set()
        stop.set()
        server.shutdown()
        sub.close()
        producer.join(3)
        if producer.is_alive():
            producer.terminate()
            producer.join()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package", type=Path, default=Path("build/cuda"))
    p.add_argument("--seconds", type=int, default=60)
    p.add_argument("--cuda-library", type=Path)
    p.add_argument("--traffic", action="store_true")
    p.add_argument(
        "--idle-only",
        action="store_true",
        help="Check the installed team's NT subscriber stays offline",
    )
    p.add_argument(
        "--preview-port",
        type=int,
        default=0,
        help="Optional localhost port for the simulated motion view during this test",
    )
    args = p.parse_args()
    if args.seconds <= 0 or (
        args.preview_port and not 1024 <= args.preview_port <= 65535
    ):
        p.error("Use positive seconds and a free unprivileged local preview port")
    print(json.dumps(bench(args), indent=2))
