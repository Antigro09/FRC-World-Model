"""Read-only DriveV1/Custom Vision client. Predictions stay on this computer."""

import argparse
import gc
import json
import sys
import threading
import time
from collections import Counter, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .jetson_shadow import DEADLINE_MS, MAX_AGE, TOPIC, History, Predictor
from .traffic import TrafficShadow
from .vision_inbox import VisionInbox, VisionSource, _validator
from .vision_nt4 import PyntcoreAdapter, VisionSubscription


class KitbotAdapter(PyntcoreAdapter):
    """One synchronized NT4 connection for drive and vision. No publisher."""

    def __init__(self, source, *, team=1086, loopback_port=None):
        self.simulation = loopback_port is not None
        endpoint = (
            {"server": "127.0.0.1", "port": loopback_port}
            if self.simulation
            else {"team": team}
        )
        super().__init__(
            [source], **endpoint, identity="1086-motion-shadow", periodic_s=0.005
        )
        try:
            options = self._module.PubSubOptions(
                periodic=0.005,
                sendAll=True,
                keepDuplicates=True,
                pollStorage=self.poll_storage,
            )
            self._subscribers[TOPIC] = self._instance.getDoubleArrayTopic(
                TOPIC
            ).subscribe([], options)
        except Exception:
            self.close()
            raise

    def clock(self):
        # DriveV1 uses roboRIO FPGA microseconds. The receiver's Unix epoch is unrelated.
        offset = self._instance.getServerTimeOffset()
        if offset is not None:
            return self._module._now() + offset

    def drive(self):
        return self._subscribers[TOPIC].readQueue()


def traffic_for_history(traffic, inbox, history):
    """Only measured poses can bracket a stereo capture. Never use predicted ego."""
    cutoff = int(history.rows[-1][1])
    request = {
        "snapshot_id": f"drive-{history.generation}-{cutoff}",
        "request_id": f"drive-{int(history.rows[-1][0])}-{cutoff}",
        "history_cutoff_us": cutoff,
        "source": TOPIC,
        "epoch": history.generation,
    }
    # A new verified frame can replace the old one while mapping its clock.
    # Try one fresh trace in that case, never reuse the superseded result.
    for _ in range(2):
        trace = inbox.trace_for_request(
            {"prediction_request": request}, traffic_source=traffic.source
        )
        entry = trace["observations"][0]
        if entry["reason"] != "superseded_during_trace":
            break
    if not entry["eligible_at_robot_cutoff"]:
        traffic.reset()
        return {"status": "unavailable", "reason": entry["reason"]}
    request["history"] = [
        {
            "valid_mask": True,
            "snapshot": {
                "ego": {
                    "localization_valid": True,
                    "time_us": int(row[2]),
                    "field_pose": {
                        "position_m": {"x": row[7], "y": row[8]},
                        "heading_rad": row[9],
                    },
                }
            },
        }
        for row in history.rows
    ]
    try:
        tracks = traffic.update(request, entry)
        return {
            "status": "incomplete" if traffic.unranged else "shadow",
            "unranged_robots": traffic.unranged,
            "tracks": [t.describe(cutoff) for t in tracks],
        }
    except (KeyError, ValueError, TypeError, OverflowError) as exc:
        traffic.reset()
        return {"status": "unavailable", "reason": str(exc)[:96]}


class Shadow:
    """One inference thread and atomic snapshots for a local read-only dashboard."""

    def __init__(
        self, model, adapter, source, inbox, *, monotonic_ns=time.monotonic_ns
    ):
        self.model = model
        self.adapter = adapter
        self.inbox = inbox
        self.traffic = TrafficShadow(source)
        self.history = History(simulation=adapter.simulation)
        self.clock = monotonic_ns
        self.connection = None
        self.counts = Counter()
        self.timing = deque(maxlen=1)
        self.lock = threading.Lock()
        self.latest = None, {}
        self._store("waiting for NT4")

    def _store(self, reason, forecast=None, remaining_us=0):
        expires = self.clock() + remaining_us * 1000 if forecast is not None else None
        state = {
            "shadow_only": True,
            "influences_commands": False,
            "backend": self.model.backend,
            "simulation": self.history.simulation,
            "max_reference_error": self.model.error,
            "topic": TOPIC,
            "connected": bool(self.connection and self.connection[0]),
            "history": len(self.history.rows),
            "reason": reason,
            "counters": dict(self.counts),
            "timing_ms": self.timing[-1] if self.timing else None,
            "forecast": forecast,
        }
        with self.lock:
            self.latest = expires, state

    def status(self):
        with self.lock:
            expiry, state = self.latest
        if expiry is not None and self.clock() >= expiry:
            state = dict(state, reason="expired", forecast=None)
        return dict(state, vision=self.inbox.diagnostics())

    def reset(self, reason):
        self.history.clear(reason)
        self.traffic.reset()
        self._store(reason)

    def poll(self):
        connected = self.adapter.connection()
        start = self.clock()
        batch = self.adapter.drive()
        if connected != self.connection or connected != self.adapter.connection():
            self.connection = self.adapter.connection()
            self.reset("synchronizing" if self.connection[0] else "waiting for NT4")
            return
        if not connected[0]:
            return
        now = self.adapter.clock()
        if now is None or len(batch) >= self.adapter.poll_storage:
            self.counts["discarded"] += len(batch)
            self.reset("waiting for clock" if now is None else "queue overflow")
            return
        if not batch:
            if self.history.rows and not 0 <= now - self.history.rows[-1][1] <= MAX_AGE:
                self.reset("drive data expired")
            elif not self.history.rows and self.history.reason in (
                "synchronizing",
                "waiting for clock",
            ):
                self.reset("waiting for DriveV1")
            return
        self.counts["received"] += len(batch)
        ready = 0
        for sample in batch:
            valid = self.history.push(sample.value, now)
            if not self.history.rows:
                self.counts["rejected"] += 1
            ready += int(valid)
        if not valid:
            self._store(self.history.reason)
            return
        # Keep all valid 20 ms transitions, but never queue stale forecasts.
        self.counts["coalesced"] += max(0, ready - 1)
        entered = self.clock()
        forecast = self.model.forecast(self.history)
        predicted = self.clock()
        forecast["traffic"] = traffic_for_history(
            self.traffic, self.inbox, self.history
        )
        tracked = self.clock()
        json.dumps(forecast, allow_nan=False, separators=(",", ":"))
        after = self.adapter.clock()
        if self.adapter.connection() != connected or after is None:
            self.reset("connection changed")
            return
        elapsed = (self.clock() - start) / 1e6
        age = after - forecast["cutoff_us"]
        times = {
            "ingress": (entered - start) / 1e6,
            "model": (predicted - entered) / 1e6,
            "traffic": (tracked - predicted) / 1e6,
            "finalize": elapsed - (tracked - start) / 1e6,
            "processing": elapsed,
            "accepted_to_result": age / 1000,
        }
        self.timing.append(times)
        self.counts["attempts"] += 1
        if elapsed >= DEADLINE_MS:
            self.counts["late"] += 1
            self._store("forecast missed deadline")
        elif not 0 <= age < MAX_AGE or after < now:
            self.counts["expired"] += 1
            self.reset("invalid result time")
        else:
            self.counts["accepted"] += 1
            self._store("forecast", forecast, MAX_AGE - age)
        return times


def dashboard(runtime, port):
    index = Path(__file__).with_name("jetson.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                data, mime = index, "text/html; charset=utf-8"
            elif self.path == "/api/status":
                data = json.dumps(runtime.status(), allow_nan=False).encode()
                mime = "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def connect(
    model, *, team=1086, root="/CustomVision/jetson-objects", loopback_port=None
):
    _validator()  # Fail startup if the checked schema or its dependency is missing.
    source = VisionSource(root, "intake_objects", "object")
    adapter = KitbotAdapter(source, team=team, loopback_port=loopback_port)
    # Both subscriptions are on the same server. Only timestamped, synced captures qualify.
    inbox = VisionInbox(
        [source], map_capture=lambda _, us: us if adapter.clock() is not None else None
    )
    sub = VisionSubscription(adapter, inbox)
    runtime = Shadow(model, adapter, source, inbox)
    sub.start()
    return runtime, sub


def prepare_process():
    """Daemon/benchmark only. Keep import-time graphs out of Python's cyclic scans."""
    _validator()
    gc.collect()
    gc.freeze()
    # Keep collection enabled for new objects. Let drive polling run while the
    # independent schema checker and diagnostic requests are consuming Python time.
    sys.setswitchinterval(0.001)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package", type=Path, required=True)
    p.add_argument("--cuda-library", type=Path)
    p.add_argument(
        "--motion-review", type=Path, help="Optional real-log XY head, shadow only"
    )
    p.add_argument("--team", type=int, default=1086)
    p.add_argument("--root", default="/CustomVision/jetson-objects")
    p.add_argument("--port", type=int, default=5802)
    args = p.parse_args()
    model = Predictor(args.package, cuda_library=args.cuda_library)
    if args.motion_review:
        from .drive_transfer import MotionReview
        from .jetson_shadow import hashes

        model = MotionReview(model, args.motion_review, hashes(args.package))
    prepare_process()
    runtime, sub = connect(model, team=args.team, root=args.root)
    server = dashboard(runtime, args.port)
    print(
        f"Ready: {model.backend}, team {args.team}, {TOPIC} read only, localhost:{args.port}",
        flush=True,
    )
    try:
        while True:
            runtime.poll()
            time.sleep(0.001 if runtime.connection[0] else 0.1)
    finally:
        server.shutdown()
        sub.close()


if __name__ == "__main__":
    main()
