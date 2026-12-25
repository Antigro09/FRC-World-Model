import json
from pathlib import Path
import numpy as np
import pytest

from frc_world_model.practice_dynamics import Axis, fit_axis, rollout, windows
from tools.fit_practice import java, run

ROOT = Path(__file__).resolve().parents[1]
PROFILE = json.loads((ROOT / "exports/practice-response-v1.json").read_text())
XY = Axis(**PROFILE["linear"])
TURN = Axis(**PROFILE["angular"])


def test_robot_golden_and_equivariance():
    a = rollout([0, 0, 0, 0.045, -0.006, 0.02], [[0.14, 0.03, 0.16]] * 8, XY, TURN)
    assert a[-1] == pytest.approx(
        [0.009549908615258, 0.000245780259759, 0.00581540511517], abs=1e-12
    )
    b = rollout(
        [2, 3, np.pi / 2, 0.045, -0.006, 0.02], [[0.14, 0.03, 0.16]] * 8, XY, TURN
    )
    np.testing.assert_allclose(b[:, :2], np.column_stack([2 - a[:, 1], 3 + a[:, 0]]))
    c = rollout([0] * 6, [[0.01, 0, 0.01]] * 8, XY, TURN)
    assert not c.any()


def test_generated_constants():
    assert "class PracticeWeights" in java(PROFILE)
    kit = (
        ROOT.parent
        / "FRC-Swerve-Kitbot/src/main/java/frc/robot/kitbot/PracticeWeights.java"
    )
    if kit.is_file():
        assert kit.read_text() == java(PROFILE)


def test_timing_and_segment_boundaries():
    block = np.zeros((10, 17))
    block[:, 1:3] = np.arange(10)[:, None] * 20000
    assert len(list(windows([block]))) == 2
    assert not list(windows([block[:6], block[6:]]))
    block[4, 1] += 4001
    assert not list(windows([block]))
    with pytest.raises(ValueError):
        fit_axis(np.stack([block[:9]] * 20), True)


def test_no_duplicate_evaluation(tmp_path):
    p = tmp_path / "one"
    q = tmp_path / "two"
    p.write_bytes(b"shared log")
    q.write_bytes(p.read_bytes())
    with pytest.raises(ValueError, match="Duplicate"):
        run([p], q, None)
