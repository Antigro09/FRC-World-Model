"""Synthetic-only benchmark checks. The test seed stays unused during development."""

from random import Random

import pytest

from frc_world_model.fuel_acceleration import accelerated_record
from tools.benchmark_fuel_forecast import (
    SEEDS,
    Roll,
    benchmark,
    errors,
    samples,
    summarize,
)


def test_truth_curves_stop_without_reversal_and_start_continuously():
    for k in (0, 0.2):
        roll = Roll(1.5, 0.75, release=0.4, quadratic=k)
        assert roll.distance(0) == 0
        assert roll.distance(0.4) == pytest.approx(0.3)
        assert roll.distance(0.4 - 1e-8) == pytest.approx(roll.distance(0.4))
        xs = [roll.distance(t / 20) for t in range(100)]
        assert xs == sorted(xs)
        assert xs[-1] == xs[-2]
    assert Roll(1.5, 0).distance(4) == 6
    assert Roll(1.5, 0.75).distance(5) == pytest.approx(1.5)


def test_overshoot_ignores_lateral_error_and_undershoot():
    assert errors((0.9, 3), (1.0, 3), (-1, 0)) == pytest.approx((10, 10))
    assert errors((0.9, 3), (1.0, 3), (1, 0)) == pytest.approx((10, 0))
    assert errors((0, 3), (0, 4), (-1, 0)) == pytest.approx((100, 0))
    result = summarize([((5, 0), (9, 8)), ((4, 2), (4.05, 0)), ((2, 1), (1, 0))])
    assert result["mean_past_cm"] == [1, 8 / 3]
    assert result["wins"] == result["losses"] == result["ties"] == 1


def test_opposing_rolls_include_coasts_and_only_past_samples():
    gaps = []
    for t, track, direction, _ in list(samples("crossing", Random(SEEDS["dev"]))):
        assert all(s <= t for s, _ in track.history)
        if abs(t - 0.90) < 0.005:
            assert t - track.history[-1][0] >= 0.09
            gaps.append(direction[1])
    assert gaps == [1, -1]


def test_identical_models_are_paired_and_repeatable():
    a = benchmark(accelerated_record, "dev", 2)
    assert a == benchmark(accelerated_record, "dev", 2)
    assert SEEDS["test"] != SEEDS["dev"]
    for name, case in a["cases"].items():
        row = case["horizons_ms"]["1000"]
        assert row["pairs"] + case["skipped"] == (12 if name == "crossing" else 6)
        assert row["ties"] == row["pairs"]
        assert row["mean_error_cm"][0] == row["mean_error_cm"][1]
