"""Recorded-input boundary tests, with an optional real Custom Vision projection pipeline."""

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from frc_world_model.v5_observations import Adapter, fixture, signature


def sample(seq, **kw):
    return fixture(
        seq,
        1_000_000 + seq * 40000,
        (6, 3, math.pi / 2),
        (0.5, 0.1, 0),
        [(1, 1, 0.25), (7, 1, -0.25)],
        [(4, 2, -0.4, 0.3)],
        [(1.6, 0.7, 0.4)],
        age_us=30000,
        **kw,
    )


def ready():
    a = Adapter(1086, simulation=True)
    assert a.line(sample(0)) == "HOLD" and a.reason == "adopting session"
    return a


def test_current_state_but_exposure_pose_for_every_object():
    a = ready()
    v = a.line(sample(1, rb=False, manual=True))
    assert v != "HOLD", a.reason
    fields = list(map(float, v.split()))
    assert fields[2:14] == pytest.approx(
        [1, 1010000, 1040000, 1, 0, 1, 6, 3, math.pi / 2, -0.1, 0.5, 0]
    )
    assert fields[14:17] == pytest.approx([6.003, 2.985, math.pi / 2])
    assert fields[17:] == pytest.approx(
        [
            2,
            1,
            5.753,
            3.985,
            7,
            6.253,
            3.985,
            1,
            4,
            6.403,
            4.985,
            0.3,
            1,
            5.303,
            4.585,
            0.4,
        ]
    )


def test_wraparound_interpolation_and_released_state():
    a = ready()
    f = sample(1, enabled=False, rb=False)
    for row in f["drive"]:
        row[7:10] = [6, 3, math.pi - 0.01 if row is f["drive"][0] else -math.pi + 0.01]
    v = a.line(f).split()
    assert v[5:8] == ["0", "0", "0"]
    assert list(map(float, v[19:21])) == pytest.approx([5, 2.75])


def test_restarts_fence_old_frames_and_retire_bad_revision():
    a = ready()
    old = a.line(sample(1)).split()[1]
    f = sample(2)
    f["connection_epoch"] = 2
    assert a.line(f) == "HOLD"
    f = sample(3)
    f["connection_epoch"] = 2
    assert a.line(f).split()[1] != old
    assert a.line(sample(4)) == "HOLD"
    a = ready()
    f = sample(1)
    f["result"]["mount_revision"] = "sha256:" + "1" * 64
    assert a.line(f) == "HOLD"
    assert a.line(sample(2)) == "HOLD" and a.reason == "retired camera"
    for n in (3, 4):
        f = sample(n)
        f["result"]["boot_id"] = "new"
        f["pickup_v1"][1] = signature("new")
        assert (a.line(f) == "HOLD") == (n == 3)
    assert a.line(sample(5)) == "HOLD"


@pytest.mark.parametrize(
    "path,value",
    [
        (("result", "connected"), False),
        (("result", "timing", "capture_correction_verified"), False),
        (("result", "time_sync_valid"), False),
        (("result", "oak", "skew_ms"), 9.0),
        (("result", "oak", "valid_fraction"), 0.0),
        (("result", "oak", "sequence"), 0),
        (("result", "oak", "depth_source"), "stereo"),
        (("result", "pipeline"), "unknown"),
        (("result", "detections", 2, "confidence"), 0.49),
        (("result", "detections", 2, "temporal_recovery"), True),
        (("result", "detections", 2, "robot_observation", "radius_m"), 0.35),
        (("result", "objects", "targets", 0, "predicted"), True),
        (("result", "objects", "targets", 0, "method"), "rectified_stereo_depth"),
        (("result", "detections", 0, "ball_count"), 2),
        (("drive", 0, 5), 0),
        (("drive", -1, 12), 12),
        (("drive", -1, 10), 5),
        (("drive", 0, 2), 1000001),
        (("drive", 0, 3), 3),
        (("drive", 0, 1), 0),
        (("pickup_v1", 5), 2026),
        (("pickup_v1", 2), 0),
        (("pickup_v1", 7), 0),
        (("pickup_v1", 7), 2),
        (("pickup_v1", 6), 1),
        (("pickup_v1", 25), -0.5),
        (("pickup_v1", 23), 2),
        (("pickup_v1", 13), -2),
        (("pickup_v1", -1), 0),
        (("manual",), 0),
        (("now_us",), 2000000),
        (("now_us",), 1009000),
        (("result", "packet_seq"), 1 << 53),
    ],
)
def test_refuse_mismatch(path, value):
    f = sample(1)
    p = f
    for key in path[:-1]:
        p = p[key]
    p[path[-1]] = value
    a = ready()
    assert a.line(f) == "HOLD", path
    assert a.line(sample(2)) == "HOLD"  # adopt two fresh frames after a fault
    assert a.line(sample(3)) != "HOLD", a.reason


def test_no_synthetic_by_default_and_no_stale_replay():
    recorded = Adapter(1086)
    assert recorded.line(sample(0)) == recorded.line(sample(1)) == "HOLD"
    a = ready()
    assert a.line(sample(1)) != "HOLD"
    assert a.line(sample(1)) == "HOLD"
    for bad in (None, {}, '{"x":1,"x":2}', "NaN", "{", "[]", {"now_us": float("inf")}):
        assert a.line(bad) == "HOLD"


def test_dense_scene_and_no_camera_objects():
    a = ready()
    f = fixture(
        1,
        1_050_000,
        (2, 4, 0),
        (0, 0, 0),
        [(i + 1, 1 + i * 0.02, 0) for i in range(80)],
    )
    assert a.line(f).split()[17] == "80", a.reason
    f = fixture(2, 1_090_000, (2, 4, 0), (0, 0, 0), [])
    assert a.line(f).split()[17:] == ["0", "0", "0"], a.reason


def test_cli():
    cmd = [sys.executable, "-m", "frc_world_model.v5_observations"]
    data = subprocess.check_output([*cmd, "--example"])
    rows = subprocess.check_output(
        [*cmd, "--binding", "1086", "--simulation"], input=data + b"oops\n"
    ).splitlines()
    assert len(rows) == 15 and rows[0] == rows[-1] == b"HOLD"
    assert rows[1].split()[5:8] == [b"1", b"0", b"0"]
    assert all(row.startswith(b"5 ") for row in rows[1:-1])


def test_real_producer_projected_oak_depth(monkeypatch):
    """Use actual OAK geometry, depth sampling and NT encoders if staged next door."""
    other = Path(__file__).resolve().parents[2] / "Custom-Vision"
    if not other.is_dir():
        pytest.skip("requires sibling Custom-Vision")
    pytest.importorskip("cv2")
    monkeypatch.syspath_prepend(str(other))
    import numpy as np
    from custom_vision.oak import CALIBRATION_SOURCE, OakFrame
    from custom_vision.oak_depth import annotate_depth
    from custom_vision.object_geometry import ObjectGeometry
    from custom_vision.pickup import compact_frame
    from custom_vision.publisher import wire_packet

    camera = {
        "min_depth_m": 0.25,
        "max_depth_m": 6.0,
        "surface_offset_m": 0.0,
        "height_tolerance_m": 0.065,
        "depth_floor_std_m": 0.012,
        "depth_std_per_m2": 0.006,
    }
    k = [[800.0, 0.0, 640.0], [0.0, 800.0, 360.0], [0.0, 0.0, 1.0]]
    geometry = ObjectGeometry(
        {"target_height_m": 0.075},
        {
            "width": 1280,
            "height": 720,
            "camera_matrix": k,
            "dist_coeffs": [0.0] * 5,
            "device_sha256": "1" * 64,
            "source": CALIBRATION_SOURCE,
        },
        {"translation_m": [0.15, 0.05, 0.275], "rotation_rpy_deg": [0.0, 0.0, 0.0]},
        joint_fuel=True,
    )
    camera["binding"] = {"camera_matrix": k}
    geometry.configure_oak({"oak": camera})
    a = Adapter(1086, simulation=True)
    for seq in range(4):
        f = fixture(seq, 2_000_000 + seq * 40000, (1, 2, 0), (0, 0, 0), [])
        p = f["result"]
        captured = p["capture_monotonic_us"] / 1e6
        pair = OakFrame(
            captured, 0.0, 0.0, seq, np.full((720, 1280), 2000, np.uint16), np.array(k)
        )
        d = {
            "label": "fuel",
            "class_id": 0,
            "bbox_xyxy": [540.0, 420.0, 580.0, 460.0],
            "confidence": 0.97122356,
        }
        p.update(geometry.enrich([d], (720, 1280, 3), captured, pair=pair))
        p["oak"] = annotate_depth(p["detections"], pair, camera)
        f["pickup_v1"] = compact_frame(
            p, {"mode": "metric", "label": "fuel", "revision": 1086, "depth": (1, [])}
        )
        f["result"] = wire_packet(p)
        v = a.line(json.dumps(f))
    assert v != "HOLD", a.reason
    assert list(map(float, v.split()[17:])) == pytest.approx([1, 1, 3.15, 2.25, 0, 0])
