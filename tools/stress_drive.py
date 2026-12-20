#!/usr/bin/env python3
"""Independent simulated command switches. This is a diagnostic, never a final test."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frc_world_model.converter import COMMAND_LAYOUT, EGO_LAYOUT
from frc_world_model.data import WindowConfig, build_windows, load_jsonl
from frc_world_model.drive_baseline import DriveBaseline, EGO
from frc_world_model.evaluation import (AnalyticalConfig, analytical_response_forecast,
    constant_velocity_forecast, evaluate_windows, persistence_forecast)
from frc_world_model.training import load_frozen_model, predictor_callback
from frc_world_model.wire_runtime import _normalizer


def independent(training, challenge, dataset):
    """Check identities and actual source file digests, including the protected test partition."""
    if dataset["ingestion"]["original"]["sha256"] != training.original_sha256:
        raise ValueError("supply the exact training log for overlap checks")
    def keys(report):
        return {(key,value) for r in report.records for key,value in (
            ("session",r.session_id),("day",r.day),("source",dict(r.identity)["source_epoch"]))}
    if keys(training) & keys(challenge):
        raise ValueError("sessions, days and source logs must be independent")
    for report in (training,challenge):
        if set(report.manifest()["label_provenance"]) != {"synthetic_fixture"}:
            raise ValueError("only the synthetic stress series is supported")
    expected = {f"kitbot-stress-{i}" for i in range(10)}
    if {r.session_id for r in challenge.records} != expected:
        raise ValueError("expected the ten kitbot-stress logs")
    if any(dict(r.identity)["robot_id"] != "Kitbot-sim" for r in training.records+challenge.records):
        raise ValueError("expected kitbot simulator logs")


def score(name, method, windows):
    timings = []
    def timed(inputs):
        before = time.perf_counter_ns()
        states = method(inputs)
        timings.append((time.perf_counter_ns()-before)/1e6)
        return states
    metrics = evaluate_windows(windows,timed,EGO_LAYOUT,ego=EGO,name=name,mode="open_loop")
    if not windows or metrics["missing_predictions"] or metrics["successful_windows"] != len(windows):
        raise ValueError("incomplete stress coverage")
    metrics["warm_inference_ms"] = dict(zip(("p50","p95","p99"), np.percentile(timings[8:],[50,95,99]).tolist()))
    last = metrics["per_horizon_ns"]["160000000"]
    print(name, "windows", len(windows), "mean mm", round(last["position_error_m"]["mae"]*1000,2),
          "p95 mm", round(last["position_error_m"]["p95"]*1000,2),
          "mean heading rad", round(last["heading_error_rad"]["mae"],5),
          "time p95 ms",round(metrics["warm_inference_ms"]["p95"],3),flush=True)
    return metrics


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("package",type=Path)
    cli.add_argument("--training",type=Path,required=True)
    cli.add_argument("--challenge",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    args = cli.parse_args()
    torch.set_num_threads(1)
    package,frozen = load_frozen_model(args.package)
    meta = package.metadata
    train = load_jsonl(args.training, EGO_LAYOUT, COMMAND_LAYOUT)
    challenge = load_jsonl(args.challenge, EGO_LAYOUT, COMMAND_LAYOUT)
    independent(train, challenge, meta["dataset"])
    cfg = meta["dataset"]["configuration"]
    norm = meta["normalization"]
    ac = AnalyticalConfig(ego=EGO,**cfg["analytical"])
    ac.validate(EGO_LAYOUT, COMMAND_LAYOUT)
    methods = dict(rwm=predictor_callback(frozen.model, frozen.config,
                      _normalizer(norm["state"]), _normalizer(norm["action"])),
                   drive_arx=DriveBaseline(**meta["training"]["drive_arx_train_only"]),
                   analytical=lambda inp: analytical_response_forecast(inp,ac),
                   constant_velocity=lambda inp: constant_velocity_forecast(inp,EGO),
                   persistence=persistence_forecast)
    report = dict(scope="Synthetic abrupt switches. No physical performance claim or test promotion.",
                  challenge_hash=challenge.dataset_hash, model_id=package.manifest["model_id"], suites={})
    for title, start in (("slow",0),("fast",5)):
        ids = {f"kitbot-stress-{i}" for i in range(start,start+5)}
        rows = [r for r in challenge.records if r.session_id in ids]
        windows = build_windows(rows, WindowConfig(**cfg["window"]))
        if len(windows.windows) != 5*(240-16-8+1):
            raise ValueError("unexpected challenge windows")
        print(title, flush=True)
        report["suites"][title] = dict(windows=windows.manifest(),
            methods={k:score(k,m,windows.windows) for k,m in methods.items()})
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
