"""Seeded sensitivity check of 200 ms opponent forecasts. No empirical noise calibration."""

import json
import math
import random
from statistics import median

from frc_world_model.traffic import Forecast, motion


def stress(n=500, seed=1086):
    rng = random.Random(seed)
    rows = {}
    for name, speed, acceleration in (
        ("stationary", 0.0, 0.0),
        ("strafe", 2.0, 0.0),
        ("accelerating", 2.0, 3.0),
        ("braking", 1.0, -3.0),
    ):

        def pose(t):
            return 2.0, 3 + speed * t + 0.5 * acceleration * t * t

        target = pose(0.2)
        errors = []
        for i in range(n):
            samples = []
            for j in range(-12, 1):
                if j and rng.random() < 0.20:
                    continue
                t = round(j * 1e6 / 30)
                x, y = pose(t / 1e6)
                samples.append(
                    (t, x + rng.gauss(0, 0.03), y + rng.gauss(0, 0.03), 0.43)
                )
            v, a = motion(samples)
            f = Forecast(i, 0, samples[-1][1:3], 0.43, v, a)
            errors.append(
                (
                    math.dist(f.face, target),
                    math.dist(f.center(0.2), target),
                    v is None,
                    a is None,
                )
            )
        hold, forecast, no_v, no_a = zip(*errors)
        rows[name] = dict(
            trials=n,
            hold_median_m=median(hold),
            predicted_median_m=median(forecast),
            predicted_p95_m=sorted(forecast)[math.ceil(0.95 * n) - 1],
            no_velocity=sum(no_v),
            no_acceleration=sum(no_a),
        )
    return rows


if __name__ == "__main__":
    print(json.dumps(stress(), indent=2))
