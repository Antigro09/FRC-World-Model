#!/usr/bin/env python3
"""Bounded model-only CPU run on an explicitly supplied authorized local log."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frc_world_model.data import FeatureLayout, SplitConfig, WindowConfig, load_jsonl, prepare_offline
from frc_world_model.evaluation import EgoLayout, AnalyticalConfig, MechanismResponse, analytical_response_forecast, evaluate_windows, persistence_forecast, constant_velocity_forecast
from frc_world_model.rwm import ModelConfig
from frc_world_model.training import train_bounded, train_epochs, predictor_callback, write_package


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--max-updates", type=int, default=2, help="small smoke run only")
    mode.add_argument("--epochs", type=int, help="full passes with validation early stopping")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("positive batch size required")
    cfg = json.loads(args.config.read_text())
    state_layout = FeatureLayout.from_dict(cfg["state_layout"])
    action_layout = FeatureLayout.from_dict(cfg["action_layout"])
    report = load_jsonl(args.log, state_layout, action_layout)
    split_cfg = cfg.get("split", {})
    split, windows, state_norm, action_norm = prepare_offline(report, state_layout, action_layout,
        WindowConfig(**cfg["window"]), SplitConfig(tuple(split_cfg.get("ratios", (.6,.15,.15,.1))),
        split_cfg.get("seed", "frc-world-model-v1"), split_cfg.get("group_by", "day")), method=cfg["model"].get("method"))
    model_cfg = ModelConfig(**cfg["model"])
    if (model_cfg.history_horizon, model_cfg.forecast_horizon, model_cfg.timestep_us*1000) != (
            cfg["window"]["history_steps"], cfg["window"]["horizon_steps"], cfg["window"]["timestep_ns"]):
        raise ValueError("model/window timing or horizon mismatch")
    if args.epochs is not None:
        provenance = report.manifest()["label_provenance"]
        if "synthetic_fixture" in provenance and len(provenance) != 1:
            raise ValueError("separate simulated and physical runs")
        model, training = train_epochs(windows["train"].windows, windows["validation"].windows,
                                      state_norm, action_norm, model_cfg, epochs=args.epochs,
                                      patience=args.patience, batch_size=args.batch_size or 32,
                                      seed=args.seed)
    else:
        model, training = train_bounded(windows["train"].windows, state_norm, action_norm, model_cfg,
                                       max_updates=args.max_updates, batch_size=args.batch_size or 4,
                                       seed=args.seed)
    ego = EgoLayout(**cfg["ego"]) if cfg.get("ego") else None
    predictor = predictor_callback(model, model_cfg, state_norm, action_norm)
    analytical = None
    if cfg.get("analytical"):
        ac = dict(cfg["analytical"])
        ac["ego"] = ego
        ac["mechanisms"] = tuple(MechanismResponse(**v) for v in ac.get("mechanisms", ()))
        analytical = AnalyticalConfig(**ac)
        analytical.validate(state_layout, action_layout)
    linear = None
    if cfg.get("drive_arx"):
        from frc_world_model.coordinates import check_layout
        from frc_world_model.drive_baseline import DriveBaseline
        check_layout(state_layout, action_layout)
        linear = DriveBaseline.fit(windows["train"].windows)
        training["drive_arx_train_only"] = asdict(linear)
    evaluations = {}
    # No final-test access here; thresholds/config must be frozen first.
    for name in ("validation", "calibration"):
        ws = windows[name].windows
        evaluations[name] = {"rwm": evaluate_windows(ws, predictor, state_layout, ego=ego, name="rwm"),
                             "persistence": evaluate_windows(ws, persistence_forecast, state_layout, ego=ego, name="persistence")}
        if evaluations[name]["rwm"]["missing_predictions"]:
            raise ValueError("incomplete learned forecasts on " + name)
        if ego:
            evaluations[name]["constant_velocity"] = evaluate_windows(ws, lambda x: constant_velocity_forecast(x, ego), state_layout, ego=ego, name="constant_velocity")
        if linear:
            evaluations[name]["drive_arx"] = evaluate_windows(
                ws, linear, state_layout, ego=ego, name="drive_arx")
        if analytical:
            evaluations[name]["analytical"] = evaluate_windows(ws, lambda x: analytical_response_forecast(x, analytical), state_layout, ego=ego, name="analytical")
    manifest = {"ingestion": report.manifest(), "split": split.manifest(),
                "windows": {k:v.manifest() for k,v in windows.items()}, "configuration": cfg}
    training["evaluation"] = evaluations
    packaged = write_package(args.output, model, model_cfg, state_norm, action_norm, manifest, training)
    print(json.dumps({"output": str(args.output.resolve()), "model_id": packaged["model_id"],
                      "updates": training["updates"], "final_test": "uninspected", "advisory_only": True}))


if __name__ == "__main__":
    main()
