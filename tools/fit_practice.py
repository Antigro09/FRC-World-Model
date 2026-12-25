"""Fit on earlier recordings, evaluate once on a separate drive, export for the Kitbot."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from frc_world_model.practice_dynamics import fit_axis, rollout, segments, windows
from frc_world_model.jetson_shadow import History, Predictor, hashes


def error(guess, truth):
    x, y, a = guess - truth
    return [
        float(np.hypot(x, y) * 1000),
        float(abs(np.degrees(np.arctan2(np.sin(a), np.cos(a))))),
    ]


def constant_twist(r, dt):
    theta = dt * r[12] / 2
    c, s = np.cos(r[9] + theta), np.sin(r[9] + theta)
    vx, vy = r[10:12]
    d = dt * np.sinc(theta / np.pi)
    return r[7:10] + [d * (c * vx - s * vy), d * (s * vx + c * vy), 2 * theta]


def score(data, linear, angular, model):
    scores = {}
    for block in data:
        h = History()
        ready = [h.push(r.tolist(), r[1]) for r in block]
        positions = {r[0]: i for i, r in enumerate(block)}
        for w in windows([block]):
            i = positions[w[0, 0]]
            r = w[0]
            truth = w[-1, 7:10]
            # Every predictor sees only the first request, never later stick inputs.
            guess = rollout(r[7:13], [r[13:16]] * 8, linear, angular)[-1]
            base = constant_twist(r, 0.16)
            errs = {
                "constant_twist": error(base, truth),
                "practice": error(guess, truth),
            }
            groups = ["all"]
            if np.linalg.norm(r[13:15]) > 0.04 and abs(r[15]) > 0.03:
                groups.append("combined")
            if np.max(abs(w[:-1, 13:16] - r[13:16])) < 1e-6:
                groups.append("held_request")
            for group in groups:
                scores.setdefault(group, []).append(errs)
            if ready[i]:
                past = History()
                for row in block[i - 15 : i + 1]:
                    past.push(row.tolist(), row[1])
                original = np.array(
                    model.forecast(past)["candidates"]["keep_last_request"]
                )
                scores.setdefault("ensemble_eligible", []).append(
                    dict(errs, ensemble=error(original[-1, :3], truth))
                )
    # Explicit short-horizon breakdown when combined requests have sparse histories.
    for w in windows(data, steps=4):
        r = w[0]
        if np.linalg.norm(r[13:15]) <= 0.04 or abs(r[15]) <= 0.03:
            continue
        guess = rollout(r[7:13], [r[13:16]] * 4, linear, angular)[-1]
        pose = constant_twist(r, 0.08)
        scores.setdefault("combined_80ms", []).append(
            {
                "constant_twist": error(pose, w[-1, 7:10]),
                "practice": error(guess, w[-1, 7:10]),
            }
        )
    if not scores:
        raise ValueError("No test windows")
    return {
        g: dict(
            count=len(rows),
            **{k: np.mean([e[k] for e in rows], axis=0).tolist() for k in rows[0]},
        )
        for g, rows in scores.items()
    }


def run(paths, test, package):
    ids = [hashlib.sha256(p.read_bytes()).hexdigest() for p in [*paths, test]]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate training or evaluation file")
    train = [s for path in paths for s in segments(path)]
    x = np.array(list(windows(train)))
    if not len(x):
        raise ValueError("No training windows")
    linear, angular = (fit_axis(x, a) for a in (False, True))
    evaluation = list(segments(test))
    return dict(
        schema="practice-response-v1",
        step_us=20000,
        training_files=len(paths),
        fitting_windows=len(x),
        valid_rows=[sum(map(len, z)) for z in (train, evaluation)],
        linear=asdict(linear),
        angular=asdict(angular),
        reference=hashes(package)["model.onnx"],
        mean_endpoint_error_mm_deg=score(
            evaluation, linear, angular, Predictor(package)
        ),
    )


def java(data):
    def values(name):
        return ", ".join(
            format(data[name][k], ".12g") for k in ("response", "drag", "gain")
        )

    return f"""package frc.robot.kitbot;

// Generated with FRC-World-Model/tools/fit_practice.py. One step is 20 ms.
final class PracticeWeights {{
  static final Axis LINEAR = new Axis({values("linear")});
  static final Axis ANGULAR = new Axis({values("angular")});
  record Axis(double response, double drag, double gain) {{}}
  private PracticeWeights() {{}}
}}
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs="+", type=Path, required=True)
    for name in ("test", "package", "out", "java"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report = run(args.train, args.test, args.package)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    args.java.write_text(java(report))
