import math
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
from frc_world_model.jetson_runtime import Shadow, traffic_for_history
from frc_world_model.jetson_shadow import MAX_AGE, WINDOW, History, Predictor
from frc_world_model.traffic import TrafficShadow
from frc_world_model.vision_inbox import VisionInbox, VisionSource

SOURCE = VisionSource("/CustomVision/jetson-objects", "intake_objects", "object")


def row(i):
    t = 1_000_000 + 20_000 * i
    return [
        i,
        t,
        t - 2000,
        0,
        0,
        1,
        0,
        1.0,
        2.0 + 0.01 * i,
        math.pi / 2,
        0.5,
        0.0,
        0.0,
        0.2,
        0.3,
        0.4,
        1.0,
    ]


def seeded():
    h = History()
    for i in range(WINDOW):
        assert h.push(row(i), row(i)[1]) == (i == WINDOW - 1)
    return h


@pytest.mark.parametrize(
    "index, value",
    [
        (0, -1),
        (0, 2**53),
        (1, 1.2),
        (2, 1),
        (5, 0),
        (6, 1),
        (7, float("nan")),
        (12, float("inf")),
        (16, 0),
        (16, 1.1),
        (3, 1),
        (4, 2),
        (0, 40),
        (2, 1_320_001),
        (1, 1_325_000),
    ],
)
def test_invalid_or_discontinuous_sample_forces_new_history(index, value):
    h = seeded()
    sample = row(WINDOW)
    sample[index] = value
    assert not h.push(sample, 1_326_000)
    assert len(h.rows) <= 1 and h.generation == 1


def test_stale_and_misaligned_timing():
    h = seeded()
    assert not h.push(row(WINDOW), row(WINDOW)[1] + MAX_AGE + 1)
    assert not h.rows
    for i in range(WINDOW):
        sample = row(i)
        sample[1] += i * 500
        assert not h.push(sample, sample[1])
    assert h.reason == "history off grid"


def test_robot_frame_and_requests_are_causal():
    model = object.__new__(Predictor)
    model.sm, model.am = np.zeros(6), np.zeros(3)
    model.ss, model.asc = np.ones(6), np.ones(3)

    def run(states, actions, future):
        assert states.shape == (2, 16, 6)
        np.testing.assert_allclose(states[:, 0, :3], [[-0.15, 0, 0]] * 2, atol=1e-7)
        np.testing.assert_allclose(states[:, -1, :3], 0, atol=1e-7)
        np.testing.assert_allclose(future[0], [[0.2, 0.3, 0.4]] * 8)
        np.testing.assert_equal(future[1], 0)
        output = np.zeros((3, 2, 8, 6))
        output[:, 0, :, 0] = 0.05
        return output

    model.run = run
    out = model.forecast(seeded())
    assert out["shadow_only"]
    assert out["candidates"]["keep_last_request"][7][:2] == pytest.approx([1.0, 2.2])
    assert out["candidates"]["request_zero"][7][:2] == pytest.approx([1.0, 2.15])
    with pytest.raises(ValueError):
        model.forecast(History())


class Feed:
    simulation = False
    queue = ()
    poll_storage = 32
    state = (True, 1)
    stamp = 1_000_000

    def connection(self):
        return self.state

    def drive(self):
        batch, self.queue = self.queue, []
        return batch

    def clock(self):
        return self.stamp


def make_runtime(duration=2):
    clock = [0]
    adapter = Feed()

    def predict(history):
        clock[0] += duration * 1e6
        return {"cutoff_us": history.rows[-1][1]}

    model = SimpleNamespace(backend="fixture", error=0, forecast=predict)
    r = Shadow(
        model, adapter, SOURCE, VisionInbox([SOURCE]), monotonic_ns=lambda: clock[0]
    )
    r.poll()
    return r, adapter, clock


def feed_rows(r, adapter, n=WINDOW):
    for i in range(n):
        adapter.stamp = row(i)[1]
        adapter.queue = [SimpleNamespace(value=row(i))]
        r.poll()


def test_expiry_disconnect_and_missing_vision():
    r, adapter, clock = make_runtime()
    feed_rows(r, adapter)
    s = r.status()
    assert s["counters"]["accepted"] == 1
    assert s["forecast"]["traffic"]["status"] == "unavailable"
    assert s["shadow_only"] and not s["influences_commands"]
    clock[0] += MAX_AGE * 1000
    assert r.status()["forecast"] is None
    adapter.state = False, 2
    r.poll()
    assert not r.history.rows and not r.status()["connected"]


@pytest.mark.parametrize("duration", [15, 16.5])
def test_late_result_is_not_exposed_even_once(duration):
    r, adapter, _ = make_runtime(duration)
    feed_rows(r, adapter)
    assert r.status()["forecast"] is None and r.counts["late"] == 1


def test_reconnect_and_full_native_queue_are_fenced():
    r, adapter, _ = make_runtime()
    feed_rows(r, adapter)
    adapter.state = True, 3
    r.poll()
    assert not r.history.rows and r.status()["forecast"] is None
    feed_rows(r, adapter)
    adapter.queue = [SimpleNamespace(value=row(16))] * 32
    r.poll()
    assert not r.history.rows and r.status()["forecast"] is None
    assert r.counts["discarded"] == 32


def test_rolling_window_two_traffic_faces():
    import json

    from frc_world_model.vision_inbox import VisionReceipt
    from tools.traffic_replay import detection, frame

    h = seeded()
    inbox = VisionInbox([SOURCE], map_capture=lambda _, capture: capture)
    inbox.connection(True, 1)
    traffic = TrafficShadow(SOURCE)
    for i in range(12):
        if i:
            assert h.push(row(i + 15), row(i + 15)[1])
        ts = h.rows[-1][2] - 10000
        packet = frame(i + 1, ts, [detection(8, 2, -0.5), detection(9, 2, 0.5)])
        packet["pipeline"] = "intake_objects"
        import time

        inbox.offer(
            VisionReceipt(SOURCE, json.dumps(packet), time.monotonic_ns(), ts + 5000, 1)
        )
        inbox.process()
        report = traffic_for_history(traffic, inbox, h)
    assert report["status"] == "shadow"
    assert len(report["tracks"]) == 2
    assert report["tracks"][0]["velocity_mps"] == pytest.approx([0, 0.5], abs=1e-6)


def test_superseded_traffic_retries_once_and_still_fails_closed():
    calls = []

    def observe(request, *, traffic_source):
        calls.append(traffic_source)
        return {
            "observations": [
                {
                    "eligible_at_robot_cutoff": False,
                    "reason": "superseded_during_trace",
                }
            ]
        }

    traffic = TrafficShadow(SOURCE)
    traffic.history[19] = []
    assert traffic_for_history(
        traffic, SimpleNamespace(trace_for_request=observe), seeded()
    ) == {"status": "unavailable", "reason": "superseded_during_trace"}
    assert calls == [SOURCE, SOURCE]
    assert not traffic.history
