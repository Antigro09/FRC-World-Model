"""Offline two-opponent replay through the schema, clock, pose and decision paths."""

import json
from copy import deepcopy

from frc_world_model.decision_bindings import (
    action_sequence_hash,
    validate_decision_request,
)
from frc_world_model.decision_service import rank_decision
from frc_world_model.traffic import FRAME, TrafficShadow
from frc_world_model.vision_inbox import (
    CONTRACT,
    VisionInbox,
    VisionReceipt,
    VisionSource,
)
from tools.benchmark_decisions import fixture_policy, fixture_request

SOURCE = VisionSource("/CustomVision", "front_objects", "object")


def detection(key, x, y):
    return dict(
        label="robot",
        class_id=1,
        robot_track_id=key,
        temporal_recovery=False,
        confidence=0.83,
        bbox_xyxy=[150.0, 100.0, 300.0, 250.0],
        robot_observation=dict(
            source="stereo_face_v1", frame=FRAME, face_xy_m=[x, y], radius_m=0.4
        ),
    )


def frame(seq, t, detections):
    p = json.loads((CONTRACT / "objects_compact_covariance_selection.json").read_text())
    p.pop("objects")
    p.update(
        packet_seq=seq,
        frame_id=seq,
        capture_monotonic_us=t,
        capture_server_us=t,
        detections=detections,
    )
    p["timing"].update(
        capture_correction_verified=True, capture_correction_uncertainty_ms=2.0
    )
    return p


def replay(direction=-1, *, sidestep=False):
    request = fixture_request()
    r = request["prediction_request"]
    policy = fixture_policy()
    if sidestep:
        pickup = next(c for c in r["candidates"] if c["candidate_id"] == "pickup")
        alternative = deepcopy(pickup)
        alternative["candidate_id"] = "dodge"
        for sample in alternative["samples"]:
            sample["body_twist"].update(vx_mps=0.0, vy_mps=-2.5)
        r["candidates"].append(alternative)
        request["tasks"].append(
            dict(
                deepcopy(request["tasks"][0]),
                task_id="pickup-dodge",
                candidate_id="dodge",
                base_utility=7.8,
            )
        )
        request["action_sequence_hash"] = action_sequence_hash(r)
    validate_decision_request(request, policy, r["issued_us"])
    rankings, baseline, _ = rank_decision(request, policy, now_us=r["issued_us"])
    reply = dict(rankings=rankings, selected_task_id=baseline)
    clock = 1_000_000_000
    inbox = VisionInbox([SOURCE], now_ns=lambda: clock, map_capture=lambda source, t: t)
    inbox.connection(True, 1)
    traffic = TrafficShadow(SOURCE)
    cutoff = r["history_cutoff_us"]
    for i in range(12):
        t = cutoff - (11 - i) * 33_333
        s = (t - cutoff) / 1e6
        # Same final positions. Only velocity and acceleration distinguish scenarios.
        p = frame(
            i + 1,
            t,
            [
                detection(7, 0.60, 2.2 + direction * (3.5 * s + s * s)),
                detection(21, 4.8 + s, -0.6),
            ],
        )
        clock += 33_333_000
        if not inbox.offer(VisionReceipt(SOURCE, json.dumps(p), clock, t, 1)):
            raise RuntimeError("dropped")
        inbox.process()
        for old, dt in zip(r["history"], (-100_000, 0)):
            old["snapshot"]["ego"]["time_us"] = t + dt
        r["history_cutoff_us"] = t
        trace = inbox.trace_for_request(request, traffic_source=SOURCE)
        # The same two candidate paths are compared at the final time only.
        if i == 0:
            continue
        if i < 11:
            traffic.update(r, trace["observations"][0])
        else:
            result = traffic.evaluate(request, reply, trace, policy)
    inbox.close()
    result["paths"] = {
        a["task_id"]: [[v["x_m"], v["y_m"]] for v in a["outcome"]["samples"]]
        for a in rankings
        if a["eligible"] and a["kind"] != "HOLD"
    }
    return result


if __name__ == "__main__":
    print(
        json.dumps(
            dict(
                crossing=replay(-1),
                departing=replay(1),
                dodge=replay(-1, sidestep=True),
            ),
            indent=2,
            allow_nan=False,
        )
    )
