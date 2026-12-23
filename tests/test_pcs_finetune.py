import json
from pathlib import Path

import numpy as np
import pytest

from frc_world_model.drive_transfer import MotionReview, features, fit, predict
from frc_world_model.jetson_shadow import History
from tools.finetune_pcs import (
    compare,
    disjoint,
    fit_dev,
    label_xy,
    partition,
    strict_windows,
    training_windows,
)
from tools.pcs_logs import Run, split_runs


class Frozen:
    backend = "fixture"
    error = 0.0

    def forecast(self, history):
        assert history.reason == "ready"
        x = history.rows[-1][7]
        return {
            "candidates": {
                "keep_last_request": [[x, 0, 0, 0, 0, 0]] * 8,
                "request_zero": [[0] * 6] * 8,
            }
        }


def fixture(n=60, speed=0.5):
    s = np.zeros((n + 1, 14))
    s[:, :2] = 1
    s[:, 2] = (1 + np.arange(n + 1)) * 20000
    s[:, 3] = np.arange(n + 1) * 20000
    s[:-1, [4, 5, 9]] = 1
    s[:, 10] = np.cumsum(s[:, 9])
    s[:, 12] = 5000
    a = np.zeros((n, 17))
    a[:, 0] = np.arange(n) + 200
    a[:, 1] = s[:-1, 2] + 500
    a[:, 2] = a[:, 1] - 5000
    a[:, [5, 16]] = 1
    a[:, 7] = speed * a[:, 2] / 1e6
    a[:, 10] = a[:, 13] = speed
    return s, a


def test_join_and_count_by_enable_not_global_drive_sequence():
    s, a = fixture()
    # Local lockout before a successful enable has no training rows.
    lock = s[:2].copy()
    lock[:, 2] -= 50000
    lock[-1, 4] = 0
    lock[:, 9:12] = 0
    s[:, 1] = 2
    locked, live = split_runs(np.vstack((lock, s)), a)
    assert locked.summary()["rows"] == 0
    assert live.summary()["ready"] == 45
    assert live.summary()["moving_rows"] == 60
    assert len(list(strict_windows(live, Frozen()))) == 37


@pytest.mark.parametrize(
    "issue", ["sim", "count", "age", "shift", "partial", "duplicate", "nan"]
)
def test_reject_contaminated_or_truncated_recording(issue):
    s, a = fixture()
    if issue == "sim":
        a[10, 6] = 1
    if issue == "count":
        s[11, 10] += 1
    if issue == "age":
        s[0, 12] += 1
    if issue == "shift":
        a[0, 1:3] -= 1000
    if issue == "partial":
        s = s[:-1]
    if issue == "duplicate":
        a[1, 0] = a[0, 0]
    if issue == "nan":
        a[0, 7] = np.nan
    with pytest.raises(ValueError):
        split_runs(s, a)


def test_interpolate_only_bracketed_poses_and_do_not_extrapolate():
    _, a = fixture(10)
    a[1:, 2] -= 7100
    a[:, 7] = a[:, 2] * 0.5e-6
    xy = label_xy(a)
    np.testing.assert_allclose(xy[:, 0], a[0, 7] + 0.01 * np.arange(1, 9))
    assert label_xy(a[:-1]) is None
    for col, value in (
        (0, 1),
        (1, 5000),
        (2, -100000),
        (3, 1),
        (4, 1),
        (5, -1),
        (6, 1),
    ):
        bad = a.copy()
        bad[4, col] += value
        assert label_xy(bad) is None


def test_future_positions_are_labels_only_and_stale_inputs_never_enter_fit():
    _, a = fixture(25)
    one = next(training_windows(a, 2, Frozen()))
    a[16:, 13:16] += 2
    a[16:, 7] += 0.5
    two = next(training_windows(a, 2, Frozen()))
    np.testing.assert_array_equal(one["basis"], two["basis"])
    np.testing.assert_allclose(two["target"][:, 0] - one["target"][:, 0], 0.5)
    a[15, 2] -= 6000
    assert not list(training_windows(a, 2, Frozen()))


def test_no_overlap_or_training_on_final_run():
    runs = [Run(k, *fixture(55, k * 0.18)) for k in range(1, 5)]
    dev, test = partition(runs, 4)
    assert [r.number for r in dev] == [1, 2, 3]
    strict = list(strict_windows(test, Frozen()))
    assert len(list(disjoint(strict))) == 2
    weights, report = fit_dev(dev, Frozen(), np.zeros((8, 4)))
    assert weights.shape == (8, 9)
    assert {r["run"] for r in report["counts"]} == {1, 2, 3}
    compare(strict, np.zeros((8, 4)), weights)
    assert np.isfinite(strict[-1]["pcs"]).all()
    with pytest.raises(ValueError, match="final"):
        partition(runs, 3)
    test.drive[:, 7:] = runs[0].drive[:, 7:]
    with pytest.raises(ValueError, match="Duplicate"):
        partition(runs, 4)


def test_anchor_is_preserved_on_unobserved_directions():
    prior = np.arange(72, dtype=float).reshape(8, 9) / 50
    data = [
        {
            "basis": np.zeros((8, 2, 9)),
            "base": np.zeros((8, 2)),
            "target": np.zeros((8, 2)),
        }
    ]
    np.testing.assert_allclose(fit(data, prior=prior, ridge=0.03), prior)
    with pytest.raises(ValueError):
        fit(data, prior=prior[:, :4])
    with pytest.raises(ValueError):
        fit(data, ridge=0)


def test_nine_features_are_equivariant_and_keep_v1_prefix():
    _, a = fixture(16)
    a[:, 12] = 1.2
    a[:, 13] = np.arange(16) * 0.08
    xy = np.column_stack((0.4 + np.arange(8) * 0.01, np.zeros(8)))
    base, basis, _ = features(a, xy, pcs=True)
    _, legacy, _ = features(a, xy)
    np.testing.assert_allclose(basis[:, :, :4], legacy)
    np.testing.assert_allclose(basis[:, :, 4], basis[:, :, 8])
    q = 0.51
    rot = np.array([[np.cos(q), -np.sin(q)], [np.sin(q), np.cos(q)]])
    shift = np.array([3, -5])
    a[:, 7:9] = a[:, 7:9] @ rot.T + shift
    a[:, 9] += q
    b, f, _ = features(a, xy @ rot.T + shift, pcs=True)
    w = np.arange(72).reshape(8, 9) * 0.001
    np.testing.assert_allclose(
        predict(b, f, w), predict(base, basis, w) @ rot.T + shift
    )


def test_pcs_sidecar_is_shadow_only_and_preserves_both_raw_futures(tmp_path):
    path = Path(__file__).resolve().parents[1] / "exports" / "drive-transfer-v2.json"
    spec = json.loads(path.read_text())
    m = MotionReview(Frozen(), path, spec["base"])
    h = History()
    for row in fixture(16)[1]:
        h.push(row.tolist(), row[1])
    output = m.forecast(h)
    assert output["continued_motion_xy"]["source"] == "constant_velocity"
    assert output["pcs_candidate_xy"]["shadow_only"] is True
    assert output["candidates"] == Frozen().forecast(h)["candidates"]
    assert np.isfinite(output["pcs_candidate_xy"]["field_m"]).all()
    with pytest.raises(ValueError):
        MotionReview(Frozen(), path, {})
    for field, value in [
        ("allow", [True, False]),
        ("weights", np.zeros((8, 4)).tolist()),
    ]:
        tmp = tmp_path / "modified.json"
        tmp.write_text(json.dumps({**spec, field: value}))
        with pytest.raises(ValueError):
            MotionReview(Frozen(), tmp, spec["base"])


def test_replay_retains_negative_result_and_private_local_artifact(tmp_path):
    log = pytest.importorskip("wpiutil.log")
    from tools.finetune_pcs import metrics, subsets
    from tools.pcs_replay import render

    test = Run(7, *fixture(64))
    data = list(strict_windows(test, Frozen()))
    prior = np.zeros((8, 4))
    weights = np.zeros((8, 9))
    weights[:, 0] = 1
    compare(data, prior, weights)
    report = {
        "test": metrics(data),
        "supplemental": {"n": 0},
        "development": {"counts": [{"training": 50}]},
    }
    assert report["test"]["pcs_loses_to_base"] == len(data)
    render(tmp_path, test, subsets(data), report)
    html = (tmp_path / "PCS-Replay.html").read_text()
    assert (
        "__PCS_DATA__" not in html and "http://" not in html and "https://" not in html
    )
    assert '"training":50' in html
    names = {}
    values = {}
    for r in log.DataLogReader(str(tmp_path / "PCS-AdvantageScope.wpilog")):
        if r.isStart():
            channel = r.getStartData()
            names[channel.entry] = channel.name
            values[channel.name] = []
        elif not r.isControl():
            name = names[r.getEntry()]
            values[name].append(
                r.getBoolean() if name.endswith("StrictWindow") else r.getDouble()
            )
    np.testing.assert_allclose(values["/PCS/Measured_mps"], 0.5)
    assert len(values["/PCS/Measured_mps"]) == 64
    assert sum(values["/PCS/StrictWindow"]) == len(data)
    np.testing.assert_allclose(values["/PCS/Error160ms_mm/FineTuned"], 80)
    np.testing.assert_allclose(
        values["/PCS/Error160ms_mm/ConstantVelocity"], 0, atol=1e-10
    )


def write_fixture(tmp_path, source, wrong_count):
    log = pytest.importorskip("wpiutil.log")
    from tools.pcs_logs import RUN, TOPIC

    a, b = fixture(60)
    a[:, 11] = np.minimum(np.maximum(0, np.arange(len(a)) - 14), 45)
    if wrong_count:
        a[-1, 11] += 1
    writer = log.DataLog(str(tmp_path), "test.wpilog", 0.001)
    timing = writer.start("/Kitbot/TimingSource", "string", "", 1)
    drive = writer.start(TOPIC, "double[]", "", 2)
    pcs = writer.start(RUN, "double[]", "", 3)
    estop = writer.start("DS:estop", "boolean", "", 4)
    enabled = writer.start("DS:enabled", "boolean", "", 5)
    camera = writer.start("/Kitbot/JetsonObjects/rawPacket", "string", "", 6)
    writer.appendString(timing, source, 10)
    writer.appendBoolean(estop, False, 20)
    writer.appendBoolean(enabled, True, 20000)
    writer.appendString(camera, '{"connected":false,"frame_id":0}', 20001)
    writer.appendString(camera, "malformed", 20002)
    for s, r in zip(a[:-1], b, strict=True):
        writer.appendDoubleArray(pcs, s.tolist(), int(s[2]))
        writer.appendDoubleArray(drive, r.tolist(), int(r[1]))
    writer.appendDoubleArray(pcs, a[-1].tolist(), int(a[-1, 2]))
    writer.appendBoolean(estop, True, int(a[-1, 2]))
    writer.flush()
    del writer
    return tmp_path / "test.wpilog"


def test_read_real_log_format_and_channel_audit(tmp_path):
    from tools.pcs_logs import read_recording

    runs, audit = read_recording(write_fixture(tmp_path, "ROBORIO", False))
    assert len(runs) == 1
    assert audit["estop_after_enable_ms"] == [1200]
    assert audit["runs"][0]["ready"] == 45
    assert audit["camera_packets"]["objects"] == {
        "packets": 2,
        "invalid_json": 1,
        "connected": 0,
        "with_frame": 0,
    }


@pytest.mark.parametrize(
    ("source", "wrong_count"), [("DESKTOP_SYNTHETIC", False), ("ROBORIO", True)]
)
def test_no_simulated_source_or_different_hardware_counter(
    tmp_path, source, wrong_count
):
    from tools.pcs_logs import read_recording

    with pytest.raises(ValueError, match="clock|counter"):
        read_recording(write_fixture(tmp_path, source, wrong_count))
