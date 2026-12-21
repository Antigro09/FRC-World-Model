"""One simulated approach -> a distribution over which FUEL pieces leave the field.

This is a separate, desktop-only transition head. Its weights have no physical
calibration and are never loaded by the robot or by the drive forecast service.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

FEATURES = ("near", "lateral", "forward", "speed", "turn", "end")
COLUMNS = ("seed", "plan", "ball", "anchor", "patch", "delay", "duration", *FEATURES, "picked")
HIDDEN = 12


def load(path, columns=COLUMNS):
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        if tuple(next(reader, ())) != columns:
            raise ValueError("Expected the LiveSim pickup CSV header")
        rows = np.asarray(list(reader), dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] != len(columns) or not np.isfinite(rows).all():
        raise ValueError("Empty or invalid pickup records")
    if not np.isin(rows[:, -1], [0, 1]).all() or not (rows[:, :5] == np.floor(rows[:, :5])).all():
        raise ValueError("Expected integral identifiers and binary pickup labels")
    if len(np.unique(rows[:, :3], axis=0)) != len(rows):
        raise ValueError("Duplicate seed/plan/ball")
    if (rows[:, 1:5] <= 0).any() or (rows[:, 5:7] < 0).any():
        raise ValueError("Invalid plan metadata")
    return rows


def split(rows):
    seeds = np.unique(rows[:, 0])
    if len(seeds) < 10:
        raise ValueError("Use at least ten independent layout seeds")
    # Ordered ranges keep consecutive approaches and individual pieces together.
    train, val, test = np.split(seeds, [int(len(seeds)*.7), int(len(seeds)*.85)])
    return [rows[np.isin(rows[:, 0], group)] for group in (train, val, test)]


def tensors(rows):
    # Only geometry and speeds from the proposed action, no IDs, clocks or labels.
    return (torch.tensor(rows[:, 7:-1], dtype=torch.float32),
            torch.tensor(rows[:, -1:], dtype=torch.float32))


def train(train_rows, val_rows, epochs, width=HIDDEN, seed=1086):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    net = nn.Sequential(nn.Linear(train_rows.shape[1]-8, width), nn.Tanh(), nn.Linear(width, 1))
    opt = torch.optim.Adam(net.parameters(), lr=.009)
    loss = nn.BCEWithLogitsLoss()
    x, y = tensors(train_rows)
    vx, vy = tensors(val_rows)
    best = float("inf")
    for epoch in range(epochs):
        for idx in torch.randperm(len(x)).split(512):
            opt.zero_grad()
            loss(net(x[idx]), y[idx]).backward()
            opt.step()
        with torch.no_grad():
            score = loss(net(vx), vy).item()
        if score < best:
            best = score
            best_epoch = epoch + 1
            state = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    return net.eval(), best_epoch


def metrics(rows, probabilities):
    groups, first, ids = np.unique(rows[:, :2], axis=0, return_index=True, return_inverse=True)
    ids = ids.ravel()
    counts = lambda x: np.bincount(ids, weights=x)
    actual = counts(rows[:, -1])
    mae = lambda x: float(np.abs(x-actual).mean())
    # A simple alternative based only on the closest planned sample.
    rectangle = (np.abs(rows[:, 9]) <= .12) & (rows[:, 8] <= .345)
    return dict(seeds=len(np.unique(rows[:, 0])), approaches=len(groups),
                ball_rows=len(rows), picked=int(actual.sum()),
                patch_mae=mae(rows[first, 4]), closest_sample_mae=mae(counts(rectangle)),
                model_mae=mae(counts(probabilities)),
                brier=float(np.mean((probabilities-rows[:, -1])**2)))


def export(net):
    # Interleave biases with each hidden row to match the Java reader.
    a, _, b = net
    flat = torch.cat((torch.cat((a.weight, a.bias[:, None]), dim=1).flatten(),
                      b.weight.flatten(), b.bias)).detach().tolist()
    if not all(map(math.isfinite, flat)):
        raise ValueError("Nonfinite model")
    return "sim-pickup-v1\n" + " ".join(format(v, ".10g") for v in flat) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--epochs", type=int, default=80)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    train_rows, val_rows, test = split(load(args.csv))
    net, epoch = train(train_rows, val_rows, args.epochs)
    with torch.no_grad():
        probs = net(tensors(test)[0]).sigmoid().numpy().ravel()
    report = dict(source="LiveSim synthetic only", sha256=hashlib.sha256(args.csv.read_bytes()).hexdigest(),
                  features=FEATURES, best_epoch=epoch,
                  train_seeds=len(np.unique(train_rows[:, 0])), validation_seeds=len(np.unique(val_rows[:, 0])),
                  held_out=metrics(test, probs))
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "pickup-v1.txt").write_text(export(net))
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
