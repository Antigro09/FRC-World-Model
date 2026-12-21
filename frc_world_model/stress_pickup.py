"""Compare pickup inputs and capacity on delayed tracks, using layout-disjoint splits."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .sim_pickup import COLUMNS, FEATURES, export, load, metrics, split, tensors, train

EXTRA = ("closing", "slip", "dwell", "neighbors", "age", "scatter")
SCHEMA = COLUMNS[:-1] + EXTRA + ("picked",)
SHAPES = ((6, 12), (6, 32), (12, 12), (12, 32), (12, 64))


def subset(rows, inputs):
    if inputs not in (6, 12):
        raise ValueError("unsupported input count")
    return np.column_stack((rows[:, :7+inputs], rows[:, -1]))


def predict(text, rows):
    header, weights = text.splitlines()
    if header == "sim-pickup-v1":
        inputs, width = 6, 12
    else:
        tag, features, units = header.split()
        inputs, width = int(features), int(units)
        if tag != "sim-pickup-v2" or (inputs, width) not in SHAPES:
            raise ValueError("unknown pickup model")
    w = np.array(weights.split(), dtype=float)
    if len(w) != width*(inputs+2)+1 or not np.isfinite(w).all():
        raise ValueError("invalid pickup parameters")
    hidden = w[:width*(inputs+1)].reshape(width, inputs+1)
    h = np.tanh(np.einsum("bi,hi->bh", rows[:, 7:7+inputs], hidden[:, :-1]) + hidden[:, -1])
    logits = np.einsum("bh,h->b", h, w[-width-1:-1]) + w[-1]
    if not np.isfinite(logits).all():
        raise ValueError("nonfinite prediction")
    return np.exp(-np.logaddexp(0, -logits))


def fit(data, previous, out, epochs, repeats):
    a, b, c = split(load(data, SCHEMA))
    out.mkdir(parents=True, exist_ok=False)
    report = dict(source="Desktop simulation only", sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
                  inputs=FEATURES+EXTRA, layouts=[len(np.unique(x[:, 0])) for x in (a, b, c)],
                  epochs=epochs, repeats=repeats, candidates={})
    for n, width in SHAPES:
        runs = []
        for i in range(repeats):
            net, epoch = train(subset(a, n), subset(b, n), epochs, width, 1086+i)
            text = export(net).replace("sim-pickup-v1", f"sim-pickup-v2 {n} {width}")
            val = predict(text, b)
            with torch.no_grad():
                if not np.allclose(val, net(tensors(subset(b, n))[0]).sigmoid().numpy().ravel(), atol=2e-6):
                    raise ValueError("export mismatch")
            runs.append((metrics(b, val)["brier"], epoch, text))
        best = min(runs, key=lambda x: x[0])
        key = f"{n}x{width}"
        report["candidates"][key] = dict(params=width*(n+2)+1, epoch=best[1],
            validation_brier=[x[0] for x in runs], mean_validation=float(np.mean([x[0] for x in runs])))
        (out / (key+".txt")).write_text(best[2])
        print(key, report["candidates"][key], flush=True)
    # Prefer the smallest candidate within 2% of the best mean validation score.
    # Freeze shape and initialization before touching the test partition.
    results = report["candidates"]
    limit = 1.02*min(r["mean_validation"] for r in results.values())
    selected = min((k for k in results if results[k]["mean_validation"] <= limit), key=lambda k: results[k]["params"])
    report["selected"] = selected
    (out / "pickup-v2.txt").write_bytes((out / (selected+".txt")).read_bytes())
    report["frozen_v1"] = metrics(c, predict(previous.read_text(), c))
    for key in results:
        results[key]["test"] = metrics(c, predict((out / (key+".txt")).read_text(), c))
    (out / "metrics.json").write_text(json.dumps(report, indent=2)+"\n")
    print("Selected", selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("csv", "previous", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.epochs, args.repeats) < 1:
        parser.error("epochs and repeats must be positive")
    fit(args.csv, args.previous, args.out, args.epochs, args.repeats)


if __name__ == "__main__":
    main()
