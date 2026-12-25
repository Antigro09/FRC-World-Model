"""Closed desktop loop. Only child processes and private files, no physical I/O."""

import argparse
from collections import Counter, deque
from contextlib import contextmanager
import json
import math
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

from frc_world_model.v5_observations import Adapter, fixture, rotate

ROOT = Path(__file__).resolve().parents[2]
ASTAR = ROOT / "1086-On-The-Fly-A-Star"
KIT = ROOT / "FRC-Swerve-Kitbot"
BASKETS = ((3.4, 3.9), (5.6, 3.3), (8.4, 3.85))


@contextmanager
def child(command, cwd):
    proc = subprocess.Popen(
        command,
        cwd=cwd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    try:
        yield proc
    finally:
        proc.stdin.close()
        try:
            if proc.wait(timeout=10):
                raise RuntimeError(f"{command[0]} failed")
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise


def read(proc, prefix=""):
    for line in proc.stdout:
        if line.startswith(prefix):
            return line.split()
    raise RuntimeError("Unexpected end of stream")


def request(proc, text, prefix=""):
    print(text, file=proc.stdin, flush=True)
    return read(proc, prefix)


def opponent(t, scenario):
    if scenario not in ("crossing", "surprise"):
        return []
    # The controller never gets this function. It sees only the current measured face.
    return [
        (
            12,
            9.3,
            min(
                7.38, 1.05 + max(0, t - (3.95 if scenario == "surprise" else 1.9)) * 1.1
            ),
            0.31,
        )
    ]


def visible(a, b, scenario):
    if scenario not in ("underslung", "front"):
        return a > 0.12
    # Center visibility only. 4 in rail elevation and provisional intrinsics.
    # Lens origin uses 10 in behind the front plane and 15 in rail-top to tube-top.
    e, z = (-1, -3.5) if scenario == "underslung" else (1.5, 0)
    pitch = math.atan2(15 + z, 10 - e) - math.atan2(704 - 359.5, 931.2)
    dx = a - (13.5 - 10 + e) * 0.0254
    down = (4 + 15 + z) * 0.0254 - 0.075
    axial = dx * math.cos(pitch) + down * math.sin(pitch)
    row = (
        359.5 + 931.2 * (down * math.cos(pitch) - dx * math.sin(pitch)) / axial
        if axial > 0
        else -1
    )
    return (
        dx > 0
        and 0 <= row <= 719
        and abs(b) * 931.2 <= 639.5 * axial
        and a >= 13.5 * 0.0254
    )


def run(folder, scenario):
    folder.mkdir(parents=True, exist_ok=True)
    adapter = Adapter(1086, simulation=True)
    trace = folder / "replay.jsonl"
    worker = [
        "java",
        "-cp",
        "build/observed-v5/*",
        "frc.robot.kitbot.V5Worker",
        "--trace",
        str(trace.resolve()),
    ]
    kit = [
        "java",
        "-Djava.library.path=build/jni/release",
        "-cp",
        (KIT / "build/v5-classpath.txt").read_text(),
        "frc.robot.kitbot.V5Bench",
    ]
    pieces = [
        (i * 3 + j + 1, x, y + delta)
        for i, (x, y) in enumerate(BASKETS)
        for j, delta in enumerate((-0.19, 0, 0.19))
    ]
    samples = deque(maxlen=3)
    actions = Counter()
    closest = math.inf
    count = 0
    blend = 0
    ticks = 0
    headers = None
    packet = 0
    costs = []
    choices = []
    switches = []
    first = None
    block_gap = math.inf
    with child(kit, KIT) as robot, child(worker, ASTAR) as planner:
        state = read(robot, "STATE ")
        for i in range(800):
            now = int(state[1])
            pose = tuple(map(float, state[2:5]))
            v = tuple(map(float, state[5:8]))
            samples.append((now, pose, v))
            stamp, (x, y, h), _ = samples[0]
            t = (stamp - 1_020_000) * 1e-6

            def local(a, b):
                return rotate(a - x, b - y, -h)

            balls = [
                (key, *local(a, b))
                for key, a, b in pieces
                if visible(*local(a, b), scenario)
            ]
            traffic = opponent(t, scenario)
            faces = [
                (key, *local(a, b), r)
                for key, a, b, r in traffic
                if local(a, b)[0] > 0.12
            ]
            if traffic:
                closest = min(
                    closest,
                    *(
                        math.hypot(x - a, y - b) - r - 0.811 * math.sqrt(2)
                        for _, a, b, r in traffic
                    ),
                )
            rb = i >= 10
            blocks = []
            if scenario == "detour":
                dx, dy = local(4.56, 3.55)
                block_gap = min(
                    block_gap, math.hypot(dx, dy) - 0.22 - 0.811 / math.sqrt(2)
                )
                if dx > 0.12:
                    blocks = [(dx, dy, 0.22)]
            if i < 2:
                state = request(robot, "RELEASE 0 0 0 0 HOLD", "STATE ")
                # A first valid bracket is needed before starting the control stream.
                continue
            ticks += 1
            flags = "RB" if rb else "RELEASE"
            # Three new frames per five controller ticks, quantized to the 20 ms plant.
            if i % 5 in (0, 2, 4):
                env = fixture(
                    packet,
                    now,
                    pose,
                    v,
                    balls,
                    faces,
                    blocks,
                    rb=rb,
                    age_us=now - stamp,
                )
                env["drive"] = [
                    [ts // 20000, ts, ts, 0, 0, 1, 1, *p, *vel, 0, 0, 0, 1]
                    for ts, p, vel in samples
                ]
                packet += 1
                start = perf_counter_ns()
                wire = adapter.line(env)
                if wire == "HOLD" and i > 2:
                    raise AssertionError((i, adapter.reason))
                proposal = request(planner, wire)
                key = wire.split()[1:5] if wire != "HOLD" else ["0"] * 4
                headers = key
            elif rb:
                # The controller gets another odometry sample, never duplicate vision.
                a, b = rotate(*v[:2], pose[2])
                key = [*headers[:3], str(now)]
                step = [
                    "BETWEEN",
                    5,
                    *key,
                    1,
                    1,
                    0,
                    *pose,
                    a,
                    b,
                    v[2],
                    *wire.split()[14:17],
                    0,
                    0,
                    0,
                ]
                start = perf_counter_ns()
                proposal = request(planner, " ".join(map(str, step)))
            else:
                # Start-up has one gap before the next released packet.
                key = ["0"] * 4
                proposal = ["HOLD"]
            response = proposal[1:] if proposal[0] == "BETWEEN" else proposal
            if rb:
                costs.append((perf_counter_ns() - start) / 1e6)
                if first is None:
                    first = len(balls)
                if len(response) == 14:
                    if response[13] == "FOLLOW":
                        ident = int(response[5])
                        if not choices or choices[-1] != ident:
                            choices.append(ident)
                    if response[13] == "NEXT_CLUSTER":
                        switches.append(int(response[7]))
            updated = request(robot, " ".join([flags, *key, *proposal]), "STATE ")
            result = updated[8]
            actions[result] += 1
            if result != state[8] or count != int(updated[9]):
                print(
                    f"{i * 0.02:.2f}s",
                    result,
                    "at",
                    round(pose[0], 2),
                    round(pose[1], 2),
                    "target/next/count",
                    response[5:8],
                )
            if math.hypot(*v[:2]) > 0.03 and abs(v[2]) > 0.04:
                blend += 1
            state = updated
            count = int(updated[9])
            if rb and result not in {
                "V5_FOLLOW",
                "V5_BRAKE",
                "V5_EVADE",
                "V5_NEXT_CLUSTER",
                "V5_YIELD",
                "V5_WAIT_FOR_FUEL",
                "V5_RECHECK",
                "V5_SCAN",
                "V5_RECOVER",
            }:
                break
            if count == len(pieces) and result == "V5_WAIT_FOR_FUEL":
                break
    summary = dict(
        scenario=scenario,
        rb_seconds=round((ticks - 8) * 0.02, 3),
        camera_frames=packet,
        initial_visible=first,
        targets=choices,
        transitions=switches,
        block_clearance_m=block_gap if math.isfinite(block_gap) else None,
        decision_p95_ms=round(sorted(costs)[math.ceil(0.95 * len(costs)) - 1], 3),
        decision_peak_ms=round(max(costs), 3),
        decision_over_20ms=sum(c > 20 for c in costs),
        virtual=count,
        available=len(pieces),
        overlap_s=blend * 0.02,
        stop=state[8],
        ticks=dict(actions),
        min_padded_gap_m=closest if math.isfinite(closest) else None,
    )
    print(summary)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    subprocess.run(
        [
            sys.executable,
            str(ASTAR / "tools/live-sim/v5-view.py"),
            str(trace),
            str(folder / "replay.html"),
        ],
        check=True,
    )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--scenario",
        choices=["clear", "crossing", "front", "underslung", "detour", "surprise"],
        default="crossing",
    )
    p.add_argument(
        "--check", action="store_true", help="Fail on regression in the specified scene"
    )
    args = p.parse_args()
    result = run(args.output, args.scenario)
    if args.check:
        ok = result["stop"] == "V5_WAIT_FOR_FUEL"
        if args.scenario == "front":
            ok &= (
                result["virtual"] == 0
                and result["initial_visible"] == 0
                and not result["targets"]
            )
        else:
            ok &= (
                result["virtual"] == 9
                and result["overlap_s"] > 0
                and len({(i - 1) // 3 for i in result["targets"]}) == 3
            )
            if args.scenario != "surprise":
                ok &= result["transitions"] == [3, 6, 9]
            if args.scenario == "underslung":
                ok &= result["initial_visible"] == 3
            if args.scenario in ("crossing", "surprise"):
                ok &= result["min_padded_gap_m"] > 0 and any(
                    result["ticks"].get("V5_" + s) for s in ("YIELD", "BRAKE", "EVADE")
                )
            if args.scenario == "detour":
                ok &= (
                    result["block_clearance_m"] > 0
                    and result["ticks"].get("V5_SCAN", 0) > 0
                )
        if not ok:
            raise SystemExit("Unexpected behavior, see summary.json and replay.html")
