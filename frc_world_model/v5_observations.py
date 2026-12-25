"""Offline V5 frame adapter. No NetworkTables client, command path or motion output."""

import argparse
import hashlib
import json
import math
import sys

from .bindings import _finite, _pairs
from .jetson_shadow import History
from .traffic import FRAME, measurement
from .vision_inbox import CONTRACT, VisionReceipt, VisionSource, decode_coherent

SOURCE = VisionSource("/CustomVision/jetson-objects", "intake_objects", "object")
MAX_ID = 2**52


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def signature(text):
    # Same six-byte boot identifier as custom_vision.practice.signature.
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:6], "big")


def identifier(n, minimum=1):
    require(type(n) is int and minimum <= n <= MAX_ID, "invalid identifier")
    return n


def on_field(x, y):
    require(0 <= x <= 16.541 and 0 <= y <= 8.0692, "outside field")
    return x, y


def rotate(x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return c * x - s * y, s * x + c * y


def point(pose, x, y):
    a, b = rotate(x, y, pose[2])
    return on_field(pose[0] + a, pose[1] + b)


def ego(history, stamp, now, simulation):
    # Use the measured odometry timestamp, not the accepted request timestamp.
    h = History(simulation=simulation)
    require(1 <= len(history) <= 16, "missing or oversized pose history")
    for row in history:
        h.push(row, row[1])
        require(
            len(h.rows)
            and not h.generation
            and 0 < row[2] <= row[1] <= now
            and row[5] == 1,
            "invalid DriveV1 span",
        )
    r = h.rows[-1]
    require(now - r[2] <= 40_000, "stale drive")
    on_field(r[7], r[8])
    # Match V5Frame's Rebuilt velocity envelope. This is a packet check, not a request.
    require(
        math.hypot(*r[10:12]) <= 4.76 and abs(r[12]) <= math.radians(540) + 0.01,
        "velocity outside model",
    )
    current = (*r[7:10], *rotate(*r[10:12], r[9]), r[12])
    previous = None
    for row in h.rows:
        if stamp == row[2]:
            return current, (*on_field(*row[7:9]), row[9]), r[3:5]
        if previous is not None and previous[2] < stamp < row[2]:
            u = (stamp - previous[2]) / (row[2] - previous[2])
            xy = [previous[i] + u * (row[i] - previous[i]) for i in (7, 8)]
            yaw = previous[9] + u * math.remainder(row[9] - previous[9], math.tau)
            return current, (*on_field(*xy), yaw), r[3:5]
        previous = row
    raise ValueError("missing pose bracket")


def near(a, b):
    # JSON publisher rounds to six decimal places. Typed arrays retain doubles.
    return len(a) == len(b) and all(abs(x - y) <= 1.1e-6 for x, y in zip(a, b))


def observations(p, compact, pose, binding):
    oak = p["oak"]
    require(
        all(
            type(oak[k]) in (int, float)
            for k in ("skew_ms", "valid_fraction", "age_at_read_ms")
        ),
        "bad OAK metadata",
    )
    require(
        oak["depth_source"] == "oak_d_s2_on_device"
        and 0 <= oak["skew_ms"] <= 8
        and 0 < oak["valid_fraction"] <= 1
        and 0 <= oak["age_at_read_ms"] <= 100
        and oak["age_at_read_ms"] == p["capture_latency_offset_ms"],
        "OAK depth unavailable",
    )
    timing = p["timing"]
    require(
        type(timing["capture_correction_uncertainty_ms"]) in (float, int),
        "missing uncertainty",
    )
    sigma = math.ceil(timing["capture_correction_uncertainty_ms"] * 1000)
    require(
        timing["capture_correction_verified"] and 0 <= sigma <= 10_000,
        "unverified clock",
    )
    require(
        isinstance(compact, list)
        and len(compact) >= 13
        and all(type(v) in (float, int) and math.isfinite(v) for v in compact),
        "bad pickup_v1",
    )
    expected = [
        1,
        signature(p["boot_id"]),
        p["packet_seq"],
        p["capture_server_us"],
        sigma,
        binding,
        2,
        1,
        1280,
        720,
    ]
    require(
        compact[:10] == expected and p["frame_size"] == [1280, 720],
        "unpaired, unverified or blocked depth",
    )
    obj = p["objects"]
    require(
        obj["frame"] == FRAME and obj["invalid_reason"] in (None, "no_valid_targets"),
        "bad object geometry",
    )
    fuel = [d for d in p["detections"] if d["label"] == "fuel"]
    n, m = len(fuel), len(obj["targets"])
    k = int(compact[12])
    require(
        compact[10:13] == [n, m, k]
        and 0 <= k <= 12
        and len(compact) == 13 + 5 * n + 7 * m + 3 * k,
        "pickup_v1 length",
    )
    idx = 13
    for d in p["detections"]:
        require(0 <= d["confidence"] <= 1, "invalid detector confidence")
    for d in fuel:
        l, t, r, b = d["bbox_xyxy"]
        require(
            d["class_id"] == 0
            and 0 <= l < r <= 1280
            and 0 <= t < b <= 720
            and near(
                compact[idx : idx + 5],
                [(l + r) / 2, (t + b) / 2, r - l, b - t, d["confidence"]],
            ),
            "mismatched box",
        )
        idx += 5
    balls = []
    for target in obj["targets"]:
        ident = identifier(target["track_id"])
        d = p["detections"][target["detection_index"]]
        require(
            target["method"] == "oak_aligned_depth"
            and target["label"] == d["label"] == "fuel"
            and target["class_id"] == 0
            and d["confidence"] == target["confidence"],
            "unverified target",
        )
        row = compact[idx : idx + 7]
        idx += 7
        require(
            row[6] == target["track_observations"]
            and row[0] == ident
            and near(
                row[1:],
                [
                    *target["translation_m"],
                    target["uncertainty"]["max_position_std_m"],
                    target["confidence"],
                    target["track_observations"],
                ],
            ),
            "mismatched metric target",
        )
        _, x, y, z, std, confidence, count = row
        require(0 < std <= 5 and 0 <= confidence <= 1, "invalid metric confidence")
        if (
            count >= 3
            and 0.5 <= confidence <= 1
            and 0 < std <= 0.15
            and x > 0
            and -0.04 <= z <= 0.19
        ):
            balls.append((ident, *point(pose, x, y)))
    discs = [tuple(compact[i : i + 3]) for i in range(idx, len(compact), 3)]
    faces = []
    seen = set()
    for d in p["detections"]:
        if d["label"] == "fuel":
            continue
        require(
            d["label"] == "robot" and d["confidence"] >= 0.5, "unresolved detection"
        )
        track, x, y, radius = measurement(d, pose)
        require(identifier(track) not in seen, "duplicate robot")
        seen.add(track)
        face = d["robot_observation"]["face_xy_m"]
        matches = [disc for disc in discs if near(disc, (*face, radius))]
        require(len(matches) == 1, "unmatched face")
        # Remove only the disc that generated this moving face.
        discs.remove(matches[0])
        faces.append((track, *on_field(x, y), radius))
    blocks = []
    for x, y, radius in discs:
        require(0 < radius <= 12, "bad obstacle")
        blocks.append((*point(pose, x, y), radius))
    return balls, faces, blocks, sigma


def number(x):
    return str(x) if type(x) is int else f"{x:.12f}"


class Adapter:
    """One ordered frame stream per adapter. On HOLD discard the prior proposal."""

    def __init__(self, binding, *, simulation=False):
        self.binding = identifier(binding)
        self.simulation = simulation
        self.last = None
        self.ready = False
        self.retired = set()
        self.reason = "waiting"

    def _convert(self, record):
        if isinstance(record, str):
            require(len(record) <= 1_000_000, "oversized record")
            record = json.loads(record, object_pairs_hook=_pairs)
        _finite(record)
        epoch = identifier(record["connection_epoch"])
        now = identifier(record["now_us"])
        raw = record["result"]
        p = decode_coherent(
            VisionReceipt(SOURCE, json.dumps(raw, allow_nan=False), 0, now, epoch)
        )
        require(
            p["connected"]
            and p["error"] is None
            and p["time_sync_valid"]
            and p["input_kind"] == ("synthetic" if self.simulation else "camera")
            and p["backend"] == "tensorrt"
            and p["detector_device"] == "cuda"
            and p["calibration_revision"]
            and p["mount_revision"],
            "unverified input",
        )
        capture = identifier(p["capture_server_us"])
        seq = identifier(p["packet_seq"], 0)
        require(0 <= now - capture <= 100_000, "stale or future camera")
        state, pose, revision = ego(record["drive"], capture, now, self.simulation)
        balls, faces, blocks, sigma = observations(
            p, record["pickup_v1"], pose, self.binding
        )
        require(now - capture + sigma <= 100_000, "stale exposure")
        controls = [record[k] for k in ("enabled", "rb", "manual")]
        require(all(type(flag) is bool for flag in controls), "bad controls")
        boot = p["boot_id"]
        identity = (boot, epoch, *map(int, revision))
        revisions = (
            p["calibration_revision"],
            p["mount_revision"],
            p["field_layout_revision"],
        )
        times = (
            seq,
            identifier(p["oak"]["sequence"], 0),
            p["frame_id"],
            p["capture_monotonic_us"],
            capture,
            now,
        )
        changed = self.last is None
        if self.last:
            old, old_revisions, old_times = self.last
            require(
                epoch >= old[1] and now > old_times[-1] and capture > old_times[-2],
                "old session or capture",
            )
            require(boot not in self.retired, "retired camera")
            if boot == old[0]:
                if revisions != old_revisions:
                    self.retired.add(boot)
                    raise ValueError("revision changed without boot")
                require(
                    all(a > b for a, b in zip(times, old_times)),
                    "repeated camera frame",
                )
            else:
                self.retired.add(old[0])
            changed = identity != old
        self.last = identity, revisions, times
        if changed or not self.ready:
            self.ready = True
            self.reason = "adopting session"
            return "HOLD"
        session = signature(json.dumps(identity))
        out = [5, identifier(session), seq, capture, now, *map(int, controls), *state, *pose]
        for group in (balls, faces, blocks):
            out.append(len(group))
            for item in group:
                out.extend(item)
        self.reason = "ok"
        return " ".join(map(number, out))

    def line(self, record):
        try:
            return self._convert(record)
        except (
            ValueError,
            TypeError,
            IndexError,
            KeyError,
            OverflowError,
            AttributeError,
            RecursionError,
        ) as exc:
            self.ready = False
            self.reason = str(exc)
            return "HOLD"


def fixture(
    seq,
    now_us,
    pose,
    velocity,
    balls,
    faces=(),
    blocks=(),
    *,
    enabled=True,
    rb=True,
    manual=False,
    age_us=0,
):
    """Synthetic packet pair. Inputs are body measurements at capture, pose is at now."""
    from copy import deepcopy

    p = json.loads((CONTRACT / "objects_compact_covariance_selection.json").read_text())
    capture = now_us - age_us
    p.update(
        pipeline=SOURCE.pipeline,
        detector_device="cuda",
        backend="tensorrt",
        frame_size=[1280, 720],
        packet_seq=seq,
        frame_id=seq,
        capture_server_us=capture,
        capture_monotonic_us=capture,
        detections=[],
        oak={
            "sequence": seq,
            "skew_ms": 1.0,
            "valid_fraction": 0.9,
            "age_at_read_ms": 0.0,
            "depth_source": "oak_d_s2_on_device",
        },
    )
    p["timing"].update(
        capture_correction_verified=True, capture_correction_uncertainty_ms=2.0
    )
    obj = p["objects"]
    template = obj["targets"][0]
    balls = list(balls)
    obj.update(
        valid=bool(balls),
        targets=[],
        capture_monotonic_us=capture,
        invalid_reason=None if balls else "no_valid_targets",
        selected_track_id=balls[0][0] if balls else None,
    )
    pixels, targets = [], []
    for i, (key, x, y) in enumerate(balls):
        t = deepcopy(template)
        t.update(
            label="fuel",
            track_id=key,
            method="oak_aligned_depth",
            capture_monotonic_us=capture,
            confidence=0.93,
            translation_m=[x, y, 0.075],
            target_height_m=0.075,
            track_observations=5,
            range_xy_m=math.hypot(x, y),
            bearing_deg=math.degrees(math.atan2(y, x)),
            optical_depth_m=x,
            depth_std_m=0.02,
            detection_index=i,
        )
        t["uncertainty"].update(
            model="first_order_stereo_pixel_depth_pitch_mount", max_position_std_m=0.03
        )
        obj["targets"].append(t)
        p["detections"].append(
            {
                "label": "fuel",
                "class_id": 0,
                "confidence": 0.93,
                "bbox_xyxy": [620, 340, 660, 380],
                "robot_relative": {"valid": True, "track_id": key},
            }
        )
        pixels.extend([640, 360, 40, 40, 0.93])
        targets.extend([key, x, y, 0.075, 0.03, 0.93, 5])
    discs = list(blocks)
    for key, x, y, r in faces:
        discs.append((x, y, r))
        p["detections"].append(
            {
                "label": "robot",
                "class_id": 1,
                "confidence": 0.88,
                "bbox_xyxy": [200, 300, 350, 500],
                "robot_track_id": key,
                "temporal_recovery": False,
                "robot_observation": {
                    "source": "stereo_face_v1",
                    "frame": FRAME,
                    "face_xy_m": [x, y],
                    "radius_m": r,
                },
            }
        )
    compact = [
        1,
        signature(p["boot_id"]),
        seq,
        capture,
        2000,
        1086,
        2,
        1,
        1280,
        720,
        len(balls),
        len(balls),
        len(discs),
        *pixels,
        *targets,
        *(value for d in discs for value in d),
    ]
    rows = []
    for j in range(math.ceil(age_us / 20000), -1, -1):
        us = now_us - 20000 * j
        x, y, h = pose
        vx, vy, w = velocity
        a, b = rotate(vx, vy, h)
        dt = j * 0.02
        rows.append(
            [
                us // 20000,
                us,
                us,
                0,
                0,
                1,
                1,
                x - a * dt,
                y - b * dt,
                h - w * dt,
                vx,
                vy,
                w,
                0,
                0,
                0,
                1,
            ]
        )
    return {
        "connection_epoch": 1,
        "now_us": now_us,
        "enabled": enabled,
        "rb": rb,
        "manual": manual,
        "drive": rows,
        "result": p,
        "pickup_v1": compact,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--example", action="store_true")
    choice.add_argument("--binding", type=int)
    parser.add_argument("--simulation", action="store_true")
    args = parser.parse_args()
    if args.example:
        for i in range(14):
            print(
                json.dumps(
                    fixture(
                        i,
                        1_000_000 + i * 40000,
                        (1.6, 3.5, 0),
                        (0, 0, 0),
                        [
                            (1, 2, 0.2),
                            (2, 2, 0.45),
                            (3, 3.7, -1.1),
                            (4, 3.7, -1.4),
                            (5, 3.9, -1.2),
                        ],
                        [(8, 3, -1.2 + 0.08 * i, 0.4)],
                        rb=i >= 2,
                        age_us=30000,
                    )
                )
            )
        return
    adapter = Adapter(args.binding, simulation=args.simulation)
    for line in sys.stdin:
        print(adapter.line(line), flush=True)


if __name__ == "__main__":
    main()
