import io
import zipfile

import pytest

from tools import bench_laptop as bench


def idle():
    return {
        "connected": False,
        "simulation": False,
        "shadow_only": True,
        "influences_commands": False,
        "reason": "waiting for NT4",
        "vision": {"connected": False},
    }


def test_guard_requires_both_installed_clients_disconnected():
    bench.check_idle(idle())
    for key in idle():
        obj = idle()
        obj.pop(key)
        with pytest.raises(RuntimeError):
            bench.check_idle(obj)
    for change in (
        {"connected": True},
        {"simulation": True},
        {"shadow_only": False},
        {"influences_commands": True},
        {"reason": "waiting for DriveV1"},
        {"vision": {"connected": True}},
    ):
        with pytest.raises(RuntimeError):
            bench.check_idle(idle() | change)


def test_laptop_only_sends_drivers_to_a_verified_board():
    with zipfile.ZipFile(io.BytesIO(bench.driver())) as archive:
        assert set(archive.namelist()) == {
            "tools/__init__.py",
            "tools/bench_laptop.py",
            "tools/bench_pair.py",
            "tools/bench_nt_pair.py",
        }
    cmd = bench.command("pilot@kitbot.local", None)
    assert "StrictHostKeyChecking=yes" in cmd
    assert "ControlPath=none" in cmd
    assert "127.0.0.1:16837:127.0.0.1:15837" in cmd
    assert "--idle-only" in cmd[-1]
    for target, alias in [
        ("-bad", None),
        ("user@host --bad", None),
        ("user@host", "alias\nX"),
    ]:
        with pytest.raises(ValueError):
            bench.command(target, alias)


def test_laptop_report_counts_late_attempts_and_rejects_incomplete_data():
    series = {"count": 4, "p50_p95_p99_max": [3, 5, 7, 15.1], "at_least_15ms": 1}
    run = {
        "simulated_drive": True,
        "simulated_stereo": True,
        "expired_after_silence": True,
        "disconnected": True,
        "backend": "cuda-graph",
        "vision_fps": 29.9,
        "reader_skips": 0,
        "sent": 19,
        "counters": {"received": 19, "attempts": 4},
        "two_tracks": 3,
        "vision": {"latency_ms": series},
        "wm": {"processing": series},
    }
    text = bench.report(run)
    assert "3 / 4 forecasts" in text
    assert text.count("1 / 4") == 2
    for bad in (
        "expired_after_silence",
        "disconnected",
        "simulated_drive",
        "simulated_stereo",
    ):
        with pytest.raises(ValueError):
            bench.report(run | {bad: False})
    with pytest.raises(ValueError):
        bench.report(run | {"counters": {"attempts": 10}})
