"""Fine-tune a frozen drive predictor on PCS runs, then score one untouched enable.

Training may use interpolated *labels*. All model inputs pass the production
History checks. Validation and test use the original, stricter replay windows.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from frc_world_model.drive_transfer import MotionReview, features, fit, predict
from frc_world_model.jetson_shadow import STEP, History, Predictor, hashes
from tools.pcs_logs import read_recording
from tools.replay_drive_transfer import windows

RIDGE = 0.03
HORIZONS_US = STEP * np.arange(1, 9)


def label_xy(future):
    """Exact capture-time targets. Never extrapolate or bridge bad telemetry."""
    start = future[0, 2]
    times = start + HORIZONS_US
    # Nine rows after the cutoff allow the 160 ms target to fall between
    # captures 8 and 9. Ignore trailing samples after the last bracket.
    hits = np.flatnonzero(future[:, 2] >= times[-1])
    if not len(hits):
        return None
    b = future[: hits[0] + 1]
    stamps = b[:, 2]
    delta = np.diff(stamps)
    ages = b[:, 1] - stamps
    if (
        not np.isfinite(b).all()
        or np.any(np.diff(b[:, 0]) != 1)
        or np.any(b[:, 3:7] != b[0, 3:7])
        or b[0, 5] != 1
        or b[0, 6] != 0
        or np.any(np.abs(np.diff(b[:, 1]) - STEP) > 4000)
        or np.any((delta <= 0) | (delta > 32000))
        or np.any((ages < 0) | (ages > STEP))
    ):
        return None
    return np.column_stack([np.interp(times, stamps, y) for y in b[:, 7:9].T])


def training_windows(a, number, model):
    h = History()
    for i, row in enumerate(a):
        ready = h.push(row.tolist(), row[1])
        if not ready or i + 9 >= len(a):
            continue
        target = label_xy(a[i : i + 10])
        if target is None:
            continue
        # The only inputs to the frozen model and trainable readout are the
        # exact 16-row prefix available at prediction time.
        rows = np.asarray(h.rows)
        xy = np.asarray(model.forecast(h)["candidates"]["keep_last_request"])[:, :2]
        base, basis, _ = features(rows, xy, pcs=True)
        yield {
            "log": number,
            "rows": rows,
            "original": xy,
            "target": target,
            "base": base,
            "basis": basis,
            "end_tick": a[i + 9, 1],
            "moving": bool(np.linalg.norm(row[10:12]) >= 0.1),
        }


def strict_windows(run, model):
    for sample in windows(run.drive, run.number, model):
        _, sample["basis"], _ = features(sample["rows"], sample["original"], pcs=True)
        yield sample


def disjoint(data):
    """Greedy non-overlap across both input and target rows, per enable."""
    last = {}
    for r in data:
        if r["rows"][0, 1] > last.get(r["log"], -1):
            yield r
            last[r["log"]] = r["end_tick"]


def partition(runs, holdout):
    if not runs or holdout != runs[-1].number or not len(runs[-1].drive):
        raise ValueError("Hold out the complete final drive run")
    train = [r for r in runs[:-1] if len(r.drive)]
    if len(train) < 3 or len({r.number for r in runs}) != len(runs):
        raise ValueError("Need distinct enables and at least three development runs")
    # Reject duplicate trajectories even if time, sequence and reset fields differ.
    fingerprints = {
        hashlib.sha256(r.drive[:, 7:].tobytes()).digest() for r in train + [runs[-1]]
    }
    if len(fingerprints) != len(train) + 1:
        raise ValueError("Duplicate drive run")
    return train, runs[-1]


def estimate(samples, prior):
    return fit(samples, prior=np.pad(prior, ((0, 0), (0, 5))), ridge=RIDGE)


def compare(data, prior, weights):
    for r in data:
        r["v1"] = predict(r["base"], r["basis"][:, :, :4], prior)
        r["pcs"] = predict(r["base"], r["basis"], weights)


def cross_validate(strict, training, prior):
    """Only score each run with weights from the other development runs."""
    groups = sorted({r["log"] for r in training})
    if len(groups) < 3 or set(groups) != {r["log"] for r in strict}:
        raise ValueError("Insufficient runs for validation")
    for number in groups:
        fold = [r for r in strict if r["log"] == number]
        dev = [r for r in training if r["log"] != number]
        weights = estimate(dev, prior)
        compare(fold, prior, weights)
        strict_weights = estimate([r for r in strict if r["log"] != number], prior)
        for r in fold:
            r["strict_fit"] = predict(r["base"], r["basis"], strict_weights)


def errors(group, name):
    return np.stack(
        [np.linalg.norm(r[name] - r["target"], axis=1) * 1000 for r in group]
    )


def describe(group, names):
    out = {"n": len(group)}
    for name in names:
        values = errors(group, name)[:, -1]
        out[name] = np.round(
            [values.mean(), *np.percentile(values, [50, 95]), values.max()], 3
        ).tolist()
    return out


def subsets(data, development=False):
    if not data:
        raise ValueError("No eligible predictions")
    groups = {
        "all": data,
        "moving": [r for r in data if r["moving"]],
        "low_speed": [r for r in data if not r["moving"]],
        "disjoint": list(disjoint(data)),
        "disjoint_moving": [r for r in disjoint(data) if r["moving"]],
    }
    if development:
        for key in sorted({r["log"] for r in data}):
            groups[f"run_{key}"] = [r for r in data if r["log"] == key]
    else:
        speed = np.array([np.linalg.norm(r["rows"][-1, 10:12]) for r in data])
        omega = np.array([abs(r["rows"][-1, 12]) for r in data])
        du = np.array(
            [
                np.linalg.norm(r["rows"][-1, 13:15])
                - np.linalg.norm(r["rows"][-4, 13:15])
                for r in data
            ]
        )
        for label, mask in [
            ("moderate_0.1_to_1", (speed >= 0.1) & (speed < 1)),
            ("fast_1_plus", speed >= 1),
            ("turning", omega >= 1),
            ("ramp_up", du >= 0.05),
            ("ramp_down", du <= -0.05),
        ]:
            groups[label] = [r for r, keep in zip(data, mask) if keep]
    return groups


def metrics(data, development=False):
    groups = subsets(data, development)
    names = ["original", "base", "v1", "pcs"]
    if development:
        names.append("strict_fit")
    diff = errors(data, "pcs")[:, -1] - errors(data, "base")[:, -1]
    moving = np.array([r["moving"] for r in data])
    return {
        "position_mm_160": {g: describe(v, names) for g, v in groups.items() if v},
        "mean_mm_by_horizon": {
            n: errors(data, n).mean(axis=0).round(3).tolist() for n in names
        },
        "pcs_beats_base": int((diff < 0).sum()),
        "pcs_loses_to_base": int((diff > 0).sum()),
        "moving_beats_base": int((diff[moving] < 0).sum()),
    }


def fit_dev(runs, model, prior):
    strict, training, counts = [], [], []
    for run in runs:
        a = list(strict_windows(run, model))
        b = list(training_windows(run.drive, run.number, model))
        counts.append(
            {
                "run": run.number,
                "strict": len(a),
                "moving": sum(bool(r["moving"]) for r in a),
                "disjoint": len(list(disjoint(a))),
                "training": len(b),
                "training_moving": sum(r["moving"] for r in b),
                "training_disjoint": len(list(disjoint(b))),
            }
        )
        strict.extend(a)
        training.extend(b)
    cross_validate(strict, training, prior)
    weights = estimate(training, prior)
    return weights, {"counts": counts, **metrics(strict, development=True)}


def check_shadow(data, sidecar):
    """Check the actual optional wrapper against independently scored paths."""
    for r in data:
        h = History()
        for row in r["rows"]:
            h.push(row.tolist(), row[1])
        result = sidecar.forecast(h)
        selected = result["continued_motion_xy"]
        candidate = result["pcs_candidate_xy"]
        if selected["source"] != "constant_velocity" or not candidate["shadow_only"]:
            raise ValueError("Unexpected learned selection")
        np.testing.assert_allclose(selected["field_m"], r["base"], rtol=0, atol=1e-10)
        np.testing.assert_allclose(candidate["field_m"], r["pcs"], rtol=0, atol=1e-10)


def supplemental(test, model, prior, weights):
    """Post-fit sensitivity check. Keep interruptions and all errors in the result."""
    dense = list(training_windows(test.drive, test.number, model))
    compare(dense, prior, weights)
    if not dense:
        return {"n": 0}
    err = errors(dense, "pcs")[:, -1]
    worst = dense[int(np.argmax(err))]
    row = worst["rows"][-1]
    start_us = test.samples[0, 2]
    return {
        "label": "interpolated capture-time check only",
        "all": describe(dense, ["original", "base", "v1", "pcs"]),
        "moving": describe([r for r in dense if r["moving"]], ["base", "v1", "pcs"])
        if any(r["moving"] for r in dense)
        else None,
        "over_60_mm": int((err > 60).sum()),
        "worst": {
            "elapsed_s": round(float(row[1] - start_us) / 1e6, 4),
            "speed_mps": round(float(np.linalg.norm(row[10:12])), 4),
            "requested_mps": round(float(np.linalg.norm(row[13:15])), 4),
            "pcs_mm": round(float(err.max()), 3),
            "base_mm": round(float(errors([worst], "base")[0, -1]), 3),
        },
    }


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["fit", "score"])
    p.add_argument("recording", type=Path)
    p.add_argument("--diagnostic", type=Path, help="Earlier file for audit only")
    p.add_argument("--holdout-run", type=int, required=True)
    p.add_argument("--package", type=Path, default=Path("build/cuda"))
    p.add_argument("--prior", type=Path, default=Path("exports/drive-transfer-v1.json"))
    p.add_argument("--out", type=Path, default=Path("build/pcs"))
    p.add_argument(
        "--review",
        action="store_true",
        help="Write private HTML and AdvantageScope replays when scoring",
    )
    args = p.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    model = Predictor(args.package)
    base = hashes(args.package)
    old = MotionReview(model, args.prior, base)
    if old.pcs or any(old.allow):
        raise ValueError(
            "Expected the original v1 head with constant-velocity fallback"
        )
    runs, audit = read_recording(args.recording)
    dev, test = partition(runs, args.holdout_run)
    path = out / "drive-transfer-v2.json"
    receipt = out / "fit.json"
    lock = {
        "file": digest(args.recording),
        "prior": digest(args.prior),
        "base": base,
        "holdout": test.number,
        "training_runs": [r.number for r in dev],
    }
    if args.stage == "fit":
        weights, development = fit_dev(dev, model, old.weights)
        write(
            path,
            {
                "schema": "drive-transfer-v2",
                "base": base,
                "weights": weights.tolist(),
                "allow": [False, False],
            },
        )
        write(receipt, {"lock": lock, "head": digest(path), "development": development})
        print("Development only. Saved", path, digest(path))
        return
    fit_report = json.loads(receipt.read_text())
    if fit_report["lock"] != lock or digest(path) != fit_report["head"]:
        raise ValueError("Changed inputs, split or head since fit")
    new = MotionReview(model, path, base)
    data = list(strict_windows(test, model))
    compare(data, old.weights, new.weights)
    check_shadow(data, new)
    report = {
        "error_order": ["mean", "median", "p95", "max"],
        "horizons_ms": (HORIZONS_US // 1000).tolist(),
        "diagnostic": read_recording(args.diagnostic)[1] if args.diagnostic else None,
        "primary": audit,
        "development": fit_report["development"],
        "holdout_run": test.number,
        "test": metrics(data),
        "supplemental": supplemental(test, model, old.weights, new.weights),
        "shadow_verified": len(data),
        "fallback_selected": len(data),
        "candidate_sha256": digest(path),
        "prior_sha256": digest(args.prior),
    }
    write(out / "pcs-report.json", report)
    if args.review:
        from tools.pcs_replay import render

        render(out, test, subsets(data), report)
    print("Held out", test.number, report["test"]["position_mm_160"]["moving"])


if __name__ == "__main__":
    main()
