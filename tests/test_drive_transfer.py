import json

import numpy as np
import pytest

from frc_world_model.drive_transfer import MotionReview, features, select, train
from frc_world_model.jetson_shadow import History


def fixture():
    h = History()
    for i in range(16):
        t = 20000 * (i + 1)
        h.push(
            [
                i,
                t,
                t,
                0,
                0,
                1,
                0,
                2.0,
                1.0,
                np.pi / 2,
                0.4,
                0.0,
                0.0,
                0.5,
                0.0,
                0.0,
                1.0,
            ],
            t,
        )
    return h


def test_turn_and_fallback():
    a = np.array(fixture().rows)
    old = np.zeros((8, 2))
    base, basis, g = features(a, old)
    np.testing.assert_allclose(base[-1], [2, 1.064])
    w = np.zeros((8, 4))
    w[:, 0] = 1
    src, xy = select(a, base, basis, g, w, [True, True])
    assert src == "transfer"
    np.testing.assert_allclose(xy, old)
    a[:, 12] = 1
    b, f, g = features(a, old)
    np.testing.assert_allclose(
        b[-1], [2 + 0.4 * (np.cos(0.16) - 1), 1 + 0.4 * np.sin(0.16)]
    )
    assert select(a, b, f, g, w, [True, True])[0] == "constant_velocity"
    a[0, 10] = np.nan
    with pytest.raises(ValueError):
        features(a, old)


def test_gate_needs_support_and_beats_baseline():
    a = np.array(fixture().rows)
    base, basis, g = features(a, np.zeros((8, 2)))

    def group(n, gain):
        return [
            {
                "log": i,
                "base": base,
                "basis": basis,
                "regime": g,
                "target": base + gain * basis[:, :, 1],
            }
            for i in range(n)
            for _ in range(8)
        ]

    assert train(group(2, 0.3))[1] == [False, False]
    assert train(group(4, 0))[1] == [False, False]
    assert train(group(4, 0.3))[1] == [True, False]


def test_sidecar_preserves_counterfactuals(tmp_path):
    class Model:
        backend = "cpu"
        error = 0

        def forecast(self, h):
            return {
                "candidates": {
                    "keep_last_request": [[0] * 6] * 8,
                    "request_zero": [[1] * 6] * 8,
                }
            }

    p = tmp_path / "head.json"
    p.write_text(
        json.dumps(
            {
                "schema": "drive-transfer-v1",
                "base": {"v": 1},
                "allow": [False, False],
                "weights": np.zeros((8, 4)).tolist(),
            }
        )
    )
    with pytest.raises(ValueError):
        MotionReview(Model(), p, {"v": 2})
    wrapper = MotionReview(Model(), p, {"v": 1})
    h = fixture()
    f = wrapper.forecast(h)
    assert f["candidates"] == Model().forecast(h)["candidates"]
    assert f["continued_motion_xy"]["source"] == "constant_velocity"
    h.simulation = True
    assert "continued_motion_xy" not in wrapper.forecast(h)


def test_replay_holds_out_whole_logs_and_future(monkeypatch):
    from tools import replay_drive_transfer as replay

    class Echo:
        def forecast(self, h):
            assert len(h.rows) == 16
            return {"candidates": {"keep_last_request": [list(h.rows[-1][7:13])] * 8}}

    a = np.array(fixture().rows)
    after = np.tile(a[-1], (9, 1))
    after[:, :3] += np.arange(1, 10)[:, None] * [1, 20000, 20000]
    extended = np.vstack([a, after])
    samples = [r for k in range(4) for r in replay.windows(extended, k, Echo())]
    assert len(samples) == 8
    changed = extended.copy()
    changed[16:, 7] += 1
    second = next(replay.windows(changed, 0, Echo()))
    np.testing.assert_array_equal(samples[0]["basis"], second["basis"])
    assert not np.array_equal(samples[0]["target"], second["target"])
    seen = []

    def record(train_rows):
        seen.append({r["log"] for r in train_rows})
        return train(train_rows)

    monkeypatch.setattr(replay, "train", record)
    replay.evaluate(samples)
    assert seen == [set(range(4)) - {k} for k in range(4)]
    extended[16, 2] -= 11000
    assert not list(replay.windows(extended, 0, Echo()))
