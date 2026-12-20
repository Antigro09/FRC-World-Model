"""Review one executed stand-off approach per seed, then fit a factual offline baseline.

PlanV1 is the only input to the regressor. Later decision events and video labels are
outcomes only. No pickup, possession, optimality or counterfactual target is inferred.
"""
import argparse
import csv
from dataclasses import dataclass
from datetime import date
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

from .data import SplitConfig, canonical_hash, split_sessions
from .drive_import import METADATA


PLAN = "/Kitbot/PlanV1"
DECISION = "/Kitbot/Decision"
SOURCE = "/Kitbot/TimingSource"
TYPES = {PLAN: "double[]", DECISION: "string", SOURCE: "string"}
FEATURES = ("length_m", "eta_s", "group_size", "confidence", "sigma_m",
            "visible_count", "obstacles")
HEADER = ("trial", "session", "day", "epoch", "begin_us", "end_us", "target", "x_m", "y_m",
          *FEATURES, "terminal", "blocked", "switched_tracks", "review", "notes")
END = {"ARRIVED_NO_INTAKE", "HOLD", "SEEDED", "WAIT_ORIGIN", "DISARMED", "AUTO_DISARMED",
       "ARM_INVALIDATED", "DRIVE_REJECTED", "STEREO_LOST", "POSE_LOST", "LOOP_GAP",
       "START_CHANGED", "COMMAND_EXPIRED", "MANUAL"}
SPLIT = SplitConfig(ratios=(.60, .15, .15, .10), seed="swerve-v1", group_by="day")


@dataclass(frozen=True)
class Trial:
    key: str
    session_id: str
    day: str
    begin: int
    end: int
    plan: tuple
    terminal: str
    blocked: bool
    switched: bool
    simulated: bool

    @property
    def x(self):
        p = self.plan
        return p[14], p[15], p[11], p[12], p[13], p[17], p[18]

    def columns(self):
        p = self.plan
        return tuple(map(str, (self.key, self.session_id, self.day, int(p[1]), self.begin,
                               self.end, int(p[5]), p[6], p[7], *self.x, self.terminal,
                               int(self.blocked), int(self.switched))))


def records(path):
    from wpiutil.log import DataLogReader
    log = DataLogReader(str(path))
    if not log.isValid():
        raise ValueError(f"bad WPILOG {path}")
    active = {}
    for row in log:
        if row.isStart():
            info = row.getStartData()
            if info.entry in active:
                raise ValueError("replaced timing channel")
            if info.name in TYPES:
                if info.name in active.values() or info.type != TYPES[info.name]:
                    raise ValueError("ambiguous practice channel")
                active[info.entry] = info.name
        elif row.isFinish():
            active.pop(row.getFinishEntry(), None)
        elif not row.isControl() and row.getEntry() in active:
            name = active[row.getEntry()]
            yield row.getTimestamp(), name, tuple(row.getDoubleArray()) if name == PLAN else row.getString()


def check_plan(p, t):
    if (len(p) != 21 or p[0] != 1 or not all(math.isfinite(v) for v in p)
            or any(v < 0 or v >= 2**53 or int(v) != v for v in
                   (p[1], p[2], p[3], p[4], p[5], p[11], p[17], p[18], p[19]))
            or not 0 <= t - p[4] <= 110_000 or not 1 <= p[11] <= p[17] <= 16
            or not 0 <= p[12] <= 1 or not 0 <= p[13] <= .15 or not 0 <= p[14] < 1000
            or not 0 < p[15] < 10000 or p[18] > 44 or p[20] not in (0, 1)):
        raise ValueError("invalid PlanV1, age or shape")


def extract(events, metadata, digest, desktop=False):
    """One independent decision per seed. Truncation and interruptions stay visible."""
    if (set(metadata) != METADATA or not all(isinstance(v, str) and v.strip() for v in metadata.values())
            or date.fromisoformat(metadata["day"]).isoformat() != metadata["day"]
            or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_./-]{0,95}", metadata["session_id"])):
        raise ValueError("expected measured DriveV1 metadata and a short session ID")
    result, seen = [], set()
    current, state, source = None, None, None
    last = 0

    def finish(end, terminal):
        key = canonical_hash([digest, metadata, int(current[1][1]), current[0]])
        result.append(Trial(key, metadata["session_id"], metadata["day"], current[0],
                            end, current[1], terminal, current[2], current[3], desktop))

    for t, name, value in events:
        if name == SOURCE:
            if source is not None or value != ("DESKTOP_SYNTHETIC" if desktop else "ROBORIO"):
                raise ValueError("source mismatch or multiple boots")
            source = value
            continue
        if t < last:
            raise ValueError("practice timestamps moved backwards")
        last = t
        if name == DECISION:
            state = value
            if current:
                if state == "BLOCKED":
                    current[2] = True
                if state in END or "/" in state:
                    finish(t, state if state in END else "MODE_CHANGE")
                    current = None
        elif name == PLAN:
            check_plan(value, t)
            if current and (value[1], value[2]) != current[1][1:3]:
                finish(t, "IDENTITY_CHANGE")
                current = None
            # MANUAL/APPROACH is a shadow proposal, never an executed approach.
            if value[20] != 1 or state not in ("APPROACH", "ALIGN"):
                continue
            if current:
                current[3] |= value[5] != current[1][5]
            elif value[1] not in seen:
                seen.add(value[1])
                current = [t, tuple(value), False, False]
    if not source:
        raise ValueError("missing source channel, cannot establish real versus desktop")
    if current:
        finish(last, "TRUNCATED")
    return result


def from_manifest(manifest, desktop):
    trials, sources = [], set()
    manifest_rows = json.loads(manifest.read_text())
    if not isinstance(manifest_rows, list):
        raise ValueError("expected a DriveV1 session list")
    for item in manifest_rows:
        path = manifest.parent / item["path"]
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest in sources:
            raise ValueError("same WPILOG listed twice")
        sources.add(digest)
        trials.extend(extract(records(path), item["metadata"], digest, desktop))
    if not trials:
        raise ValueError("no executed approaches with a fresh seed")
    return trials


def make_review(trials, path):
    with path.open("x", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for r in trials:
            w.writerow((*r.columns(), "", ""))


def labels_for(trials, path):
    originals = {r.key: r for r in trials}
    labels = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = csv.reader(f)
        if tuple(next(rows, [])) != HEADER:
            raise ValueError("unexpected review CSV columns")
        for line in rows:
            if len(line) != len(HEADER) or line[0] in labels or line[0] not in originals:
                raise ValueError("wrong log, duplicate trial or missing review columns")
            r = originals[line[0]]
            if tuple(line[:-2]) != r.columns():
                raise ValueError("only review and notes may change")
            label, note = line[-2].strip(), line[-1].strip()
            if label not in ("arrived", "miss", "exclude") or not note:
                raise ValueError("review every attempt and provide a note")
            if label != "exclude" and (r.end <= r.begin or r.terminal in ("TRUNCATED", "IDENTITY_CHANGE")):
                raise ValueError("exclude truncated, zero-duration or mixed-identity attempts")
            if label == "arrived" and r.terminal != "ARRIVED_NO_INTAKE":
                raise ValueError("arrival needs both controller hold and external confirmation")
            labels[r.key] = label
    if set(labels) != set(originals):
        raise ValueError("review file must account for every trial")
    return labels


def probability(z):
    return 1. / (1. + np.exp(-np.clip(z, -40, 40)))


def fit(trials, labels):
    if not trials or any(r.simulated for r in trials):
        raise ValueError("only reviewed physical attempts may fit an approach model")
    if (len(set(r.key for r in trials)) != len(trials) or set(labels) != {r.key for r in trials}
            or set(labels.values()) - {"arrived", "miss", "exclude"}):
        raise ValueError("trial mismatch")
    partition = split_sessions(trials, SPLIT)
    used = {name: [r for r in partition.records[name] if labels[r.key] != "exclude"]
            for name in ("train", "validation")}
    if not all(used.values()):
        raise ValueError("need complete independent train and validation days")
    train, valid = used["train"], used["validation"]
    data = np.asarray([r.x for r in train], dtype=np.float64)
    mean, std = data.mean(0), data.std(0)
    scale = np.maximum(std, 1e-6)

    def matrix(rows):
        x = (np.asarray([r.x for r in rows]) - mean) / scale
        # A constant feature on all train days cannot extrapolate on a new day.
        x[:, std < 1e-6] = 0
        return np.column_stack((np.ones(len(rows)), np.clip(x, -5, 5)))

    def outcomes(rows):
        return (np.array([labels[r.key] == "arrived" for r in rows], dtype=float),
                np.array([(r.end-r.begin)*1e-6 for r in rows]))

    x = matrix(train)
    y, seconds = outcomes(train)
    if len(np.unique(y)) < 2:
        raise ValueError("training needs both externally confirmed arrivals and misses")
    # Ridge logistic regression and a separate ridge correction to the planner ETA.
    # No final pose, target switch or block later in the run enters the input.
    penalty = np.diag([0.] + [2.]*len(FEATURES))
    beta = np.zeros(x.shape[1])
    for _ in range(50):
        p = probability(x @ beta)
        # Explicit small weighted Gram matrix, no platform-specific GEMM dispatch.
        hessian = np.einsum("ni,n,nj->ij", x, p*(1-p), x) + penalty
        step = np.linalg.solve(hessian, x.T @ (p-y) + penalty @ beta)
        beta -= step
        if np.linalg.norm(step) < 1e-9:
            break
    else:
        raise ValueError("arrival fit did not converge")
    target = seconds-data[:, 1]
    duration = np.linalg.solve(np.einsum("ni,nj->ij", x, x) + penalty, x.T @ target)
    if not (np.isfinite(beta).all() and np.isfinite(duration).all()):
        raise ValueError("nonfinite approach model")
    test_x = matrix(valid)
    test_y, test_time = outcomes(valid)
    eta = np.asarray([r.x[1] for r in valid])
    predicted = np.maximum(0., eta+test_x @ duration)
    return {
        "scope": "offline factual stand-off, no possession or alternative-choice labels",
        "features": list(FEATURES), "split": partition.manifest(),
        "train": len(train), "validation": len(valid),
        "excluded": sum(label == "exclude" for label in labels.values()),
        "mean": mean.tolist(), "scale": scale.tolist(),
        "constant": (std < 1e-6).tolist(), "clip": 5,
        "logistic_intercept_then_weights": beta.tolist(), "eta_delta_intercept_then_weights": duration.tolist(),
        "validation_metrics": {
            "arrival_brier": float(np.mean((probability(test_x @ beta)-test_y)**2)),
            "train_rate_brier": float(np.mean((y.mean()-test_y)**2)),
            "elapsed_mae_s": float(np.mean(np.abs(predicted-test_time))),
            "original_eta_mae_s": float(np.mean(np.abs(eta-test_time))),
        },
        "final_test": "unscored", "actuation": False,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("review", "fit"))
    ap.add_argument("--sessions", required=True, type=Path)
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--desktop", action="store_true", help="review a synthetic WPILOG only")
    args = ap.parse_args()
    trials = from_manifest(args.sessions, args.desktop)
    if args.action == "review":
        make_review(trials, args.output)
    else:
        if args.labels is None or args.desktop:
            ap.error("fit requires physical sessions and --labels")
        report = fit(trials, labels_for(trials, args.labels))
        report["labels_sha256"] = hashlib.sha256(args.labels.read_bytes()).hexdigest()
        with args.output.open("x") as out:
            json.dump(report, out, indent=2, allow_nan=False)
            out.write("\n")
    print(f"{len(trials)} executed approaches, output {args.output}")


if __name__ == "__main__":
    main()
