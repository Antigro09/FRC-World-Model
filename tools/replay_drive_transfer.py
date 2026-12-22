"""Train an XY readout from private WPILOGs and score by held-out recording."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from frc_world_model.drive_import import TOPIC, read_rows
from frc_world_model.drive_transfer import features, predict, select, train
from frc_world_model.jetson_shadow import History, Predictor, hashes


def windows(a, key, model):
    h = History()
    valid = [h.push(r.tolist(), r[1]) for r in a]
    for i in range(15, len(a) - 8):
        if not all(valid[i : i + 9]):
            continue
        b = a[i : i + 9]
        if max(abs(b[:, 1] - b[0, 1] - np.arange(9) * 20000)) > 4000:
            continue
        if abs(b[-1, 2] - b[0, 2] - 160000) > 4000:
            continue
        rows = a[i - 15 : i + 1].copy()
        h = History()
        for r in rows:
            h.push(r.tolist(), r[1])
        f = np.array(model.forecast(h)["candidates"]["keep_last_request"])
        base, basis, regime = features(rows, f[:, :2])
        fixed = np.max(np.abs(b[:-1, 13:16] - b[0, 13:16])) <= 1e-6
        yield {
            "log": key,
            "rows": rows,
            "original": f[:, :2],
            "base": base,
            "basis": basis,
            "regime": regime,
            "target": b[1:, 7:9],
            "moving": np.linalg.norm(b[0, 10:12]) >= 0.1,
            "fixed": fixed,
            "dt": b[-1, 2] - b[0, 2],
            "end_tick": b[-1, 1],
            "end_speed": np.linalg.norm(f[-1, 3:5]),
        }


def evaluate(data):
    logs = sorted({r["log"] for r in data})
    if len(logs) < 3:
        raise ValueError("Need three independent logs with eligible windows")
    for log in logs:
        weights, allow = train([r for r in data if r["log"] != log])
        for r in data:
            if r["log"] != log:
                continue
            r["adapted"] = predict(r["base"], r["basis"], weights)
            r["source"], r["selected"] = select(
                r["rows"], r["base"], r["basis"], r["regime"], weights, allow
            )


def summary(data):
    out = {
        "n": len(data),
        "transfer_used": sum(r["source"] == "transfer" for r in data),
    }
    for name in ("original", "base", "adapted", "selected"):
        errors = np.array(
            [np.linalg.norm(r[name][-1] - r["target"][-1]) * 1000 for r in data]
        )
        out[name] = np.round(
            [*np.percentile(errors, [50, 95]), np.mean(errors)], 3
        ).tolist()
    return out


def diagnose(sim, data):
    days = json.loads(Path("artifacts/kit-model-2/dataset.json").read_text())["split"][
        "groups"
    ]["train"]
    ratios = []
    by_tick = {}
    for line in sim.read_text().splitlines():
        r = json.loads(line)
        if r["day"] not in days:
            continue
        key = (r["session_id"], r["wire_provenance"]["sequence"])
        by_tick.setdefault(key, {})[r["kind"]] = np.array(r["values"])
    for (session, i), pair in by_tick.items():
        if "action" not in pair:
            continue
        u = pair["action"]
        speed = np.linalg.norm(u[:2])
        if not 0.25 < speed <= 0.51:
            continue
        if not all(
            np.allclose(
                by_tick.get((session, i - j), {}).get("action", np.inf), u, atol=1e-6
            )
            for j in range(1, 6)
        ):
            continue
        ratios.append(np.linalg.norm(pair["state"][3:5]) / speed)
    steady = [r for r in data if r["moving"] and r["fixed"]]
    stats = {
        "sim_ticks": len(ratios),
        "sim_gain": float(np.median(ratios)) if ratios else None,
    }
    if steady:
        for name, fn in {
            "request": lambda r: np.linalg.norm(r["rows"][-1, 13:15]),
            "actual": lambda r: np.linalg.norm(r["rows"][-1, 10:12]),
            "old_end": lambda r: r["end_speed"],
            "span_ms": lambda r: r["dt"] / 1000,
            "old_mm": lambda r: (
                1000 * np.linalg.norm(r["original"][-1] - r["rows"][-1, 7:9])
            ),
            "actual_mm": lambda r: (
                1000 * np.linalg.norm(r["target"][-1] - r["rows"][-1, 7:9])
            ),
        }.items():
            stats[name] = round(float(np.median([fn(r) for r in steady])), 5)
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", type=Path)
    parser.add_argument("--package", type=Path, default=Path("build/cuda"))
    parser.add_argument("--out", type=Path, default=Path("build/transfer"))
    parser.add_argument("--sim", type=Path, default=Path("artifacts/kit-2/drive.jsonl"))
    args = parser.parse_args()
    model = Predictor(args.package)
    data = []
    seen = set()
    counts = []
    for p in sorted(args.logs.glob("*.wpilog")):
        try:
            a = np.array(list(read_rows(p)))
        except ValueError as e:
            if str(e).startswith("no " + TOPIC + " in "):
                continue
            raise
        digest = sha256(a.tobytes()).hexdigest()
        if digest in seen:
            raise ValueError("Duplicate drive log")
        seen.add(digest)
        if a.shape[1] != 17 or np.any(a[:, 6] != 0):
            raise ValueError("Need real DriveV1 data")
        key = len(counts) + 1
        batch = list(windows(a, key, model))
        counts.append([len(a), len(batch)])
        data.extend(batch)
    evaluate(data)
    # Sensitivity check with disjoint history + label samples in each recording.
    disjoint = []
    last = {}
    for r in data:
        first = r["rows"][0, 1]
        if first > last.get(r["log"], -1):
            disjoint.append(r)
            last[r["log"]] = r["end_tick"]
    groups = {
        "disjoint": disjoint,
        "all": data,
        "moving": [r for r in data if r["moving"]],
        "steady": [r for r in data if r["moving"] and r["fixed"]],
        "changing": [r for r in data if not r["fixed"]],
    }
    for key in range(1, len(counts) + 1):
        groups[f"log{key}"] = [r for r in data if r["log"] == key]
    report = {
        "counts": counts,
        "metrics": {k: summary(v) for k, v in groups.items() if v},
    }
    if args.sim.exists():
        report["diagnosis"] = diagnose(args.sim, data)
    weights, allow = train(data)
    spec = {
        "schema": "drive-transfer-v1",
        "base": hashes(args.package),
        "weights": weights.tolist(),
        "allow": allow,
    }
    args.out.mkdir(exist_ok=True, parents=True)
    for name, result in [("head", spec), ("report", report)]:
        (args.out / (name + ".json")).write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
    print(report, allow)


if __name__ == "__main__":
    main()
