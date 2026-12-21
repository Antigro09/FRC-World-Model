"""No physical measurements. Test ego compensation, shadow-only vetoes and missing evidence."""

import json
import math

import pytest

from frc_world_model.decision_bindings import authority_for
from frc_world_model.shadow_runtime import ShadowRuntime
from frc_world_model.traffic import Forecast, TrafficShadow, motion, pose_at
from frc_world_model.vision_inbox import VisionInbox, VisionReceipt
from tools.benchmark_decisions import fixture_policy, fixture_request
from tools.traffic_replay import SOURCE, detection, frame, replay


def test_two_tracks_crossing_vs_departing():
    approaching = replay(-1)
    leaving = replay(1)
    assert (
        approaching["proposed"] == "hold"
        and approaching["baseline"] == leaving["proposed"] == "pickup-piece-100"
    )
    a, b = approaching["tracks"]
    assert a["velocity_mps"] == pytest.approx([0, -3.5])
    assert a["acceleration_mps2"] == pytest.approx([0, -2])
    assert (
        a["course_rad"] == pytest.approx(-math.pi / 2) and a["chassis_yaw_rad"] is None
    )
    assert b["velocity_mps"] == pytest.approx([1, 0])
    assert b["acceleration_mps2"] == pytest.approx([0, 0], abs=1e-10)
    assert (
        a["prediction"][0]["face_m"] == leaving["tracks"][0]["prediction"][0]["face_m"]
    )
    assert a["prediction"][-1]["face_m"][1] == pytest.approx(
        4.2 - 3.5 - 0.35 * (2 - 0.35)
    )
    assert approaching["influences_commands"] is False


def test_swept_midpoint_and_age():
    track = Forecast(1, 1_000_000, (1.0, 0.0), 0.35, (0.0, 0.0), None)
    path = [
        dict(offset_us=0, x_m=-1.0, y_m=0.0),
        dict(offset_us=100_000, x_m=3.0, y_m=0.0),
    ]
    assert track.clearance(path, 1_000_000, 0.2, 0) < 0
    assert track.describe(1_100_000)["course_rad"] is None
    assert track.envelope(0.1) > track.envelope(0)
    assert motion([(0, 0, 0), (50000, 0.1, 0)]) == (None, None)
    assert motion([(0, 0, 0), (50000, 1, 0), (100000, 2, 0)]) == (None, None)


def entry(t, robots):
    return dict(
        eligible_at_robot_cutoff=True,
        capture_robot_us=t,
        packet_seq=t,
        boot_id="a",
        connection_epoch=1,
        traffic_timing_verified=True,
        traffic_detections=robots,
    )


def test_interpolate_across_wrap_and_compensate_ego():
    r = fixture_request()["prediction_request"]
    h = r["history"]
    for row, angle in zip(h, (179, -179)):
        row["snapshot"]["ego"]["field_pose"]["heading_rad"] = math.radians(angle)
    assert pose_at(h, 950000)[2] == pytest.approx(math.pi)
    h[0]["valid_mask"] = False
    assert pose_at(h, 950000) is None
    t = TrafficShadow(SOURCE)
    for i in range(10):
        stamp = 1_000_000 + i * 40_000
        r["history_cutoff_us"] = stamp
        ego = h[-1]["snapshot"]["ego"]
        ego["time_us"] = stamp
        angle = i * 0.04
        ego["field_pose"].update(
            heading_rad=angle, position_m=dict(x=1 + 0.04 * i, y=2)
        )
        distance = 3 - 0.04 * i
        e = entry(
            stamp,
            [detection(5, distance * math.cos(angle), -distance * math.sin(angle))],
        )
        track = t.update(r, e)[0]
    assert track.face == pytest.approx([4.0, 2.0])
    assert track.velocity == pytest.approx([0.0, 0.0], abs=1e-9)
    assert track.acceleration == pytest.approx([0.0, 0.0], abs=1e-9)
    t.update(r, e)
    assert len(t.history[5]) == 10
    r["epoch"] += 1
    assert t.update(r, e)[0].velocity is None


def test_misses_do_not_renew_contacts():
    t = TrafficShadow(SOURCE)
    r = fixture_request()["prediction_request"]
    t.update(r, entry(900000, [detection(1, 1, 0)]))
    assert t.update(r, entry(1000000, []))[0].stamp == 900000
    assert t.forecasts(1050001) == []
    with pytest.raises(ValueError):
        t.update(r, entry(950000, []))


@pytest.mark.parametrize(
    "bad",
    [
        "stale",
        "timing",
        "wrong-frame",
        "weak",
        "duplicate",
        "jump",
        "string",
        "nan",
        "unbracketed",
    ],
)
def test_reject_invalid_observations(bad):
    t = TrafficShadow(SOURCE)
    r = fixture_request()["prediction_request"]
    t.update(r, entry(900000, [detection(7, 1, 0)]))
    d = detection(7, 1, 0)
    e = entry(1000000, [d])
    if bad == "stale":
        e["eligible_at_robot_cutoff"] = False
    if bad == "wrong-frame":
        d["robot_observation"]["frame"] = "camera"
    if bad == "timing":
        e["traffic_timing_verified"] = False
    if bad == "weak":
        d["temporal_recovery"] = True
    if bad == "duplicate":
        e["traffic_detections"] *= 2
    if bad == "jump":
        d["robot_observation"]["face_xy_m"][0] = 8.0
    if bad == "string":
        d["robot_observation"]["face_xy_m"][0] = "10"
    if bad == "nan":
        d["robot_observation"]["face_xy_m"][0] = math.nan
    if bad == "unbracketed":
        r["history"][-1]["valid_mask"] = False
    trace = dict(
        observations=[dict(e, source=SOURCE.identity)], robot_cutoff_us=1000000
    )
    assert (
        t.evaluate(
            dict(prediction_request=r),
            dict(selected_task_id="base", rankings=[]),
            trace,
            fixture_policy(),
        )["status"]
        == "unavailable"
    )
    assert not t.history


def test_actual_shadow_service_preserves_validated_reply():
    request = fixture_request()
    now = request["prediction_request"]["issued_us"]
    inbox = VisionInbox([SOURCE], now_ns=lambda: 500, map_capture=lambda source, t: t)
    inbox.connection(True, 1, now_ns=1)
    for seq in (1, 2):
        p = frame(seq, 900000 + seq * 50000, [detection(7, 0.65, 0.0)])
        assert inbox.offer(VisionReceipt(SOURCE, json.dumps(p), 10 * seq, seq, 1))
        inbox.process()
    service = ShadowRuntime(
        fixture_policy(),
        authority=authority_for(request),
        now_us=lambda: now,
        inbox=inbox,
        traffic_source=SOURCE,
    )
    try:
        request["service_epoch"] = service.service_epoch
        reply = service.evaluate(json.dumps(request))
        assert (
            reply["selected_task_id"] == "pickup-piece-100"
            and not reply["influences_commands"]
        )
        trace = service.latest_trace()["traffic"]
        assert trace["proposed"] == "hold" and trace["vetoed"] == ["pickup-piece-100"]
        inbox.connection(False, 2)
        assert not inbox.trace_for_request(request, traffic_source=SOURCE)[
            "observations"
        ][0]["eligible_at_robot_cutoff"]
    finally:
        service.close()


def test_one_unranged_opponent_preserves_other_tracks_and_blocks_recommendation():
    request = fixture_request()
    weak = detection(4, 1, 0)
    weak.pop("robot_observation")
    weak["temporal_recovery"] = True
    e = entry(1000000, [detection(7, 3, 0), weak])
    trace = dict(
        observations=[dict(e, source=SOURCE.identity)], robot_cutoff_us=1000000
    )
    reply = dict(
        selected_task_id="hold",
        rankings=[dict(eligible=True, kind="HOLD", task_id="hold")],
    )
    result = TrafficShadow(SOURCE).evaluate(request, reply, trace, fixture_policy())
    assert result["status"] == "incomplete" and result["proposed"] is None
    assert result["tracks"][0]["track_id"] == 7 and result["unranged_robots"] == 1


def test_veto_only_reroutes_to_preexisting_eligible_swerve_option():
    result = replay(-1, sidestep=True)
    assert result["proposed"] == "pickup-dodge"
    assert result["baseline"] == "pickup-piece-100"
    assert result["vetoed"] == ["pickup-piece-100"]
    assert result["clearance_m"]["pickup-dodge"] > 0
    assert result["paths"]["pickup-dodge"][-1] == pytest.approx((1, 1.5))


def test_prediction_with_jitter_and_missing_samples():
    from tools.traffic_stress import stress

    metrics = stress(n=120, seed=84)
    assert metrics["stationary"]["predicted_median_m"] < 0.06
    assert metrics["strafe"]["predicted_median_m"] < 0.10
    assert metrics["accelerating"]["predicted_median_m"] < 0.20
