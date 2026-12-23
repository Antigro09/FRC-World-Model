"""Synthetic test only. Compare identical observation streams with independent ground truth."""

import argparse
import math
from random import Random
from statistics import fmean
from time import perf_counter_ns

from frc_world_model.fuel_motion import HORIZONS, FuelTracker, Hit, rank, regression


def exercise(seed, kind, clips):
    rng = Random(seed)
    errors = {dt: [] for dt in HORIZONS}
    lost = 0
    for _ in range(clips):
        direction = rng.uniform(-math.pi, math.pi)
        speed = 0 if kind == "still" else rng.uniform(0.7, 3.2)
        drag = rng.uniform(0.25, 1.35) if kind != "glide" else 0
        rate = rng.choice([20, 25, 30])
        sigma = rng.uniform(0.005, 0.035)
        miss = rng.uniform(0.8, 1.25)
        tracker = FuelTracker()

        def truth(t, speed=speed, drag=drag, direction=direction):
            elapsed = min(t, speed / drag) if drag else t
            distance = speed * elapsed - 0.5 * drag * elapsed**2
            return (2 + distance * math.cos(direction), distance * math.sin(direction))

        for i in range(rate * 2):
            t = i / rate
            x, y = truth(t)
            hidden = kind == "gap" and miss <= t < miss + 0.24
            hits = (
                []
                if hidden or rng.random() < 0.04
                else [Hit(rng.gauss(x, sigma), rng.gauss(y, sigma), sigma, 0)]
            )
            entries = tracker.step(t, hits)
            if t < 0.5 or (kind == "gap" and not hidden):
                continue
            if len(entries) != 1 or entries[0]["samples"] < 3:
                lost += 1
                continue
            track = entries[0]
            history = tracker.tracks[track["id"]].history
            times = [s - t for s, _ in history]
            lin = [
                regression(times, [getattr(hit, axis) for _, hit in history])
                for axis in ("x", "y")
            ]
            for dt, x1, y1, r in track["future"]:
                target = truth(t + dt)
                cv = tuple(
                    a + v * (dt + track["age"])
                    for a, v in zip(track["last"], track["cv"])
                )
                errors[dt].append(
                    (
                        math.dist(target, track["last"]),
                        math.dist(target, cv),
                        math.dist(target, (x1, y1)),
                        r,
                        math.dist(target, [p + v * dt for p, v in lin]),
                    )
                )
    return errors, lost


def bench(seed, clips):
    print("synthetic only. errors in cm. CV = last observation + short-fit velocity")
    print(
        "case    seconds    n   insufficient    last    CV  long-CV    roll  roll-p95   in-radius"
    )
    for k, kind in enumerate(["still", "roll", "gap", "glide"]):
        results, lost = exercise(seed + k, kind, clips)
        for dt, values in results.items():
            avg = [100 * fmean(col) for col in zip(*values)]
            p95 = sorted(v[2] for v in values)[int(0.95 * len(values))] * 100
            coverage = fmean(v[2] <= v[3] for v in values)
            print(
                f"{kind:7} {dt:5.2f} {len(values):6} {lost:9} {avg[0]:10.2f} {avg[1]:6.2f} {avg[4]:7.2f} "
                f"{avg[2]:6.2f} {p95:8.2f} {coverage:11.1%}"
            )
    for count in [6, 32]:
        tracker = FuelTracker()
        elapsed = []
        for i in range(240):
            hits = [
                Hit(1 + j % 8 * 0.35, j // 8 * 0.4 + i * 0.001, 0.02, j)
                for j in range(count)
            ]
            start = perf_counter_ns()
            tracks = tracker.step(i / 25, hits)
            for dt in HORIZONS:
                rank(tracks, horizon=dt)
            if i >= 20:
                elapsed.append((perf_counter_ns() - start) / 1e6)
        elapsed.sort()
        print(
            f"{count} balls, tracker + 4 rankings on host, ms p50 {elapsed[110]:.3f}, p95 {elapsed[209]:.3f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1086)
    parser.add_argument("--clips", type=int, default=100)
    args = parser.parse_args()
    bench(args.seed, args.clips)
