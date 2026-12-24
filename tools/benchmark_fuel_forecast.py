"""Paired synthetic forecast stress test. Run with python -m tools.benchmark_fuel_forecast.

Both estimators see the same causal Track. IDs are known in the crossing case
to isolate motion through missing observations from detector association errors.
"""

import argparse
import json
import math
from copy import deepcopy
from dataclasses import dataclass
from random import Random
from statistics import fmean

from frc_world_model.fuel_acceleration import accelerated_record
from frc_world_model.fuel_motion import HORIZONS, Hit, Track

SEEDS = {"dev": 638273, "test": 946321}
CASES = ("steady_drag", "variable_drag", "glide", "stop", "launch", "crossing")
SURFACE_PRIOR = 0.65
TIE_CM = 0.1


@dataclass(frozen=True)
class Roll:
    """A push from rest, then rolling under constant resistance plus quadratic drag."""

    speed: float
    drag: float
    release: float = 0.0
    quadratic: float = 0.0

    def distance(self, t):
        if t < self.release:
            return self.speed * t * t / (2 * self.release)
        elapsed = t - self.release
        pushed = self.speed * self.release / 2
        if self.quadratic:
            # Integrate dv/dt = -drag - quadratic*v² only up to zero speed.
            start = math.atan(self.speed * math.sqrt(self.quadratic / self.drag))
            angle = max(0, start - elapsed * math.sqrt(self.drag * self.quadratic))
            return pushed + math.log(math.cos(angle) / math.cos(start)) / self.quadratic
        active = min(elapsed, self.speed / self.drag) if self.drag else elapsed
        return pushed + active * (self.speed - 0.5 * self.drag * active)


def scenario(rng, case):
    """Return one or two physical rolls and three forecast times on a 20 Hz clock."""
    speed = rng.uniform(1.1, 2.2)
    if case == "crossing":
        # Opposite rolls pass in separate forward lanes at frame 18.
        return [
            Roll(rng.uniform(1.2, 2.0), rng.uniform(0.35, 1.0), rng.uniform(0.3, 0.5))
            for _ in range(2)
        ], (15, 18, 21)
    if case == "launch":
        end = rng.randint(8, 12)
        return [Roll(speed, rng.uniform(0.35, 1.0), end / 20)], (
            end - 1,
            end + 3,
            end + 12,
        )
    if case == "stop":
        drag = rng.uniform(0.5, 1.25)
        roll = Roll(rng.uniform(0.65, 0.95) * drag, drag)
    elif case == "glide":
        roll = Roll(speed, 0)
    elif case == "variable_drag":
        roll = Roll(speed, rng.uniform(0.18, 0.6), quadratic=rng.uniform(0.12, 0.45))
    elif case == "steady_drag":
        roll = Roll(speed, rng.uniform(0.25, 1.1))
    else:
        raise ValueError("Unknown forecast case")
    return [roll], (9, 15, 22)


def samples(case, rng):
    """Emit only track histories available at each requested forecast origin."""
    rolls, origins = scenario(rng, case)
    angle = math.pi / 2 if case == "crossing" else rng.uniform(-math.pi, math.pi)
    timestamps = [
        i / 20 + (rng.uniform(-0.003, 0.003) if i else 0)
        for i in range(origins[-1] + 1)
    ]
    for i, roll in enumerate(rolls):
        direction = (math.cos(angle + i * math.pi), math.sin(angle + i * math.pi))
        offset = roll.distance(0.9) if case == "crossing" else 0
        sigma = rng.uniform(0.005, 0.025)
        track = Track(i + 1)
        for step, t in enumerate(timestamps):
            gap = case == "crossing" and step in (17, 18)
            if not gap and rng.random() >= 0.05:
                travel = roll.distance(t) - offset
                x = rng.gauss(2.0 + 0.23 * i + travel * direction[0], sigma)
                y = rng.gauss(travel * direction[1], sigma)
                track.add(t, Hit(x, y, sigma, i), SURFACE_PRIOR)
            if step in origins:
                # No later hit has been processed. Endpoints are solely for scoring.
                targets = []
                for dt in HORIZONS:
                    d = roll.distance(t + dt) - offset
                    targets.append(
                        (2.0 + 0.23 * i + d * direction[0], d * direction[1])
                    )
                yield t, deepcopy(track), direction, targets


def errors(position, target, direction):
    """Euclidean end error and positive part of signed downrange error, in cm."""
    dx, dy = (100 * (x - y) for x, y in zip(position, target, strict=True))
    if not math.isfinite(dx) or not math.isfinite(dy):
        raise ValueError("Nonfinite prediction")
    return math.hypot(dx, dy), max(0.0, dx * direction[0] + dy * direction[1])


def summarize(pairs):
    if not pairs:
        raise ValueError("No paired forecasts")
    old, new = zip(*pairs)
    return {
        "pairs": len(pairs),
        "mean_error_cm": [fmean(v[0] for v in side) for side in (old, new)],
        "mean_past_cm": [fmean(v[1] for v in side) for side in (old, new)],
        "wins": sum(a[0] - b[0] > TIE_CM for a, b in pairs),
        "losses": sum(b[0] - a[0] > TIE_CM for a, b in pairs),
        "ties": sum(abs(b[0] - a[0]) <= TIE_CM for a, b in pairs),
    }


def benchmark(revised, split, clips):
    if clips <= 0:
        raise ValueError("Positive clip count required")
    results = {}
    for number, case in enumerate(CASES):
        rng = Random(SEEDS[split] + number)
        scores = [[] for _ in HORIZONS]
        skipped = 0
        for _ in range(clips):
            for t, track, direction, targets in samples(case, rng):
                if len(track.history) < 3 or t - track.history[-1][0] > 0.4:
                    skipped += 1
                    continue
                prior = accelerated_record(deepcopy(track), t, SURFACE_PRIOR)["future"]
                trial = revised(track, t, SURFACE_PRIOR)["future"]
                for idx, (dt, a, b, target) in enumerate(
                    zip(HORIZONS, prior, trial, targets, strict=True)
                ):
                    if a[0] != dt or b[0] != dt:
                        raise ValueError("Different forecast horizons")
                    scores[idx].append(
                        (
                            errors(a[1:3], target, direction),
                            errors(b[1:3], target, direction),
                        )
                    )
        results[case] = {
            "skipped": skipped,
            "horizons_ms": {
                str(round(dt * 1000)): summarize(pairs)
                for dt, pairs in zip(HORIZONS, scores, strict=True)
            },
        }
    return {
        "source": "synthetic, known identities",
        "split": split,
        "seed": SEEDS[split],
        "clips_per_case": clips,
        "order": ["current", "revised"],
        "tie_cm": TIE_CM,
        "cases": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SEEDS, default="dev")
    parser.add_argument("--clips", type=int, default=100)
    args = parser.parse_args()
    from frc_world_model.fuel_forecast import forecast_record

    print(
        json.dumps(
            benchmark(forecast_record, args.split, args.clips),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
