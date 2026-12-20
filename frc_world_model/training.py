"""Model-only CPU orchestration; no policy training or external logging."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import torch

from .frozen import load_frozen_model  # Backward-compatible offline import
from .data import ReversibleNormalizer, Window, canonical_hash
from .coordinates import LOCAL_METHOD, localize, restore, check_layout
from .rwm import FrozenRWM, ModelConfig, indexed_training_actions, make_model


def training_tensors(windows, state_norm, action_norm, *, method=None):
    if not windows:
        raise ValueError("no complete authorized training windows")
    states, actions = [], []
    if method == LOCAL_METHOD:
        check_layout(state_norm.layout, action_norm.layout)
    for w in windows:
        states.append([state_norm.transform(localize(r.values, w.initial_state)
                       if method == LOCAL_METHOD else r.values) for r in w.history + w.targets])
        actions.append([action_norm.transform(r.values) for r in w.history_actions + w.actions])
    state = torch.tensor(states, dtype=torch.float32)
    action = indexed_training_actions(torch.tensor(actions, dtype=torch.float32))
    if not torch.isfinite(state).all() or not torch.isfinite(action).all():
        raise ValueError("nonfinite complete window")
    return state, action


def train_bounded(windows, state_norm, action_norm, config: ModelConfig, *,
                  max_updates=2, batch_size=4, seed=0):
    """Bounded smoke path. For full passes use train_epochs.

    FRC auxiliary dimensions remain zero until an explicit labelled target
    adapter exists. No loss masks or synthetic possession targets are invented.
    """
    if not 1 <= max_updates <= 100 or not 1 <= batch_size <= 32:
        raise ValueError("bounded offline path requires <=100 updates and batch<=32")
    if config.extension_dim or config.contact_dim or config.termination_dim:
        raise ValueError("auxiliary training requires a separately approved label adapter")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    state, action = training_tensors(windows, state_norm, action_norm, method=config.method)
    if state.shape[1:] != (config.history_horizon + config.forecast_horizon, config.state_dim):
        raise ValueError("state dimensions do not match resolved model config")
    if action.shape[-1] != config.action_dim:
        raise ValueError("action dimension mismatch")
    model = make_model(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    generator = torch.Generator().manual_seed(seed)
    losses = []
    started = time.perf_counter()
    for _ in range(max_updates):
        ids = torch.randperm(state.shape[0], generator=generator)[:batch_size]
        model.reset()
        optimizer.zero_grad(set_to_none=True)
        components = model.compute_loss(state[ids], action[ids], None, None, None,
                                        bootstrap=config.bootstrap)
        # Same reference coefficients for active state + bound terms; others zero.
        coefficients = (1.,1.,1.,.1,1.,1.,1.)
        loss = sum(weight*component for weight,component in zip(coefficients,components))
        if not torch.isfinite(loss):
            raise ValueError("nonfinite training loss")
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    model.reset()
    return model, {"updates": max_updates, "batch_size": batch_size, "seed": seed,
                   "losses": losses, "duration_s": time.perf_counter() - started,
                   "optimizer": {"type": "AdamW", "learning_rate": 1e-4, "weight_decay": 1e-5},
                   "device": "cpu", "external_logging": False,
                   "selected_loss": "upstream sampled MSE + bound regularization",
                   "bootstrap": config.bootstrap, "method": config.method}


def predictor_callback(model, config, state_norm, action_norm):
    frozen = FrozenRWM(model, config)
    local = config.method == LOCAL_METHOD
    if local:
        check_layout(state_norm.layout, action_norm.layout)
    def predict(inputs):
        if inputs.timestep_ns != config.timestep_us * 1000:
            raise ValueError("mismatched predictor timestep")
        if len(inputs.history) != config.history_horizon:
            raise ValueError("fixed learned history prerequisite missing")
        # The history interval actions are H-1; the command at cutoff belongs to
        # the future candidate. This is the same action indexing used in training.
        history_actions = inputs.history_actions + inputs.actions[:1]
        if len(history_actions) != config.history_horizon:
            raise ValueError("accepted history commands missing")
        forecast = frozen.rollout(
            torch.tensor([[state_norm.transform(localize(s, inputs.history[-1]) if local else s) for s in inputs.history]], dtype=torch.float32),
            torch.tensor([[action_norm.transform(a) for a in history_actions]], dtype=torch.float32),
            torch.tensor([[action_norm.transform(a) for a in inputs.actions]], dtype=torch.float32))
        mean = forecast.member_states.mean(0)[0].tolist()
        result = tuple(state_norm.inverse(s) for s in mean)
        return tuple(restore(s, inputs.history[-1]) for s in result) if local else result
    return predict


def write_package(output: Path, model, config, state_norm, action_norm,
                  dataset_manifest, training_report, calibration=None):
    """Exclusive package creation; CPU tensor state only, no ANYmal weights."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    dataset_hash = canonical_hash(dataset_manifest)
    layout_id = canonical_hash(asdict(state_norm.layout))
    schema_version = dataset_manifest["ingestion"]["schema_version"]
    metadata = {
        "config": config.resolved(),
        "schema": {"version": schema_version, "layout_id": layout_id,
                   "layout": asdict(state_norm.layout), "binding": "offline local records"},
        "normalization": {"fit_split": "train", "dataset_sha256": dataset_hash,
                          "mean": state_norm.centers, "scale": state_norm.scales,
                          "layout": asdict(state_norm.layout), "state": state_norm.metadata(),
                          "action": action_norm.metadata()},
        "calibration": calibration or {"status": "uncalibrated", "advisory_only": True,
                                        "reason": "no approved real held-out calibration sessions/tolerances"},
        "dataset": dataset_manifest,
        "training": training_report,
    }
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, output / "weights.pt")
    artifacts = {"weights": {"path": "weights.pt"}}
    for name, value in metadata.items():
        path = output / (name + ".json")
        path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
        artifacts[name] = {"path": path.name}
    for record in artifacts.values():
        record["sha256"] = hashlib.sha256((output / record["path"]).read_bytes()).hexdigest()
    model_id = "frc-rwm-" + artifacts["weights"]["sha256"][:16]
    manifest = {"format": "frc-world-model-frozen-v1", "model_id": model_id,
                "schema_version": schema_version, "layout_id": layout_id,
                "model_kind": "rwm-u", "artifacts": artifacts,
                "mode": "replay/shadow", "influences_commands": False,
                "config_sha256": canonical_hash(config.resolved()),
                "claims": "offline training only; uncalibrated advisory predictor"}
    (output / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    return manifest


def train_epochs(train, validation, state_norm, action_norm, config, *, epochs, batch_size=32,
                 patience=5, seed=0, learning_rate=0.0005):
    """Full deterministic passes with a day-disjoint, open-loop checkpoint selector."""
    import math
    if any(type(v) is not int or v < 1 for v in (epochs, batch_size, patience)):
        raise ValueError("positive epochs, batch size and patience required")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("positive finite learning rate required")
    if any((config.contact_dim, config.termination_dim, config.extension_dim)):
        raise ValueError("ego dynamics cannot supply auxiliary labels")
    if not train or not validation:
        raise ValueError("complete training and validation windows required")
    for key in (0, 1):
        if {w.episode_key[key] for w in train}.intersection(w.episode_key[key] for w in validation):
            raise ValueError("training and validation session/day overlap")
    h, f = config.history_horizon, config.forecast_horizon
    for split in (train, validation):
        for w in split:
            if (w.timestep_ns != config.timestep_us * 1000 or len(w.history) != h
                    or len(w.history_actions) != h-1 or len(w.actions) != f or len(w.targets) != f):
                raise ValueError("model/window timing or horizon mismatch")
    if (len(state_norm.centers), len(action_norm.centers)) != (config.state_dim, config.action_dim):
        raise ValueError("feature dimension mismatch")

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = make_model(config)
    # Do not freeze the training model or share recurrent carry during validation.
    evaluator = FrozenRWM(make_model(config), config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    started = time.perf_counter()

    # Cache repeated transforms when the whole training set fits in a modest CPU
    # tensor budget. Fill in batches so temporary Python lists stay bounded.
    cache = {}
    row_size = (h+f) * (config.state_dim+config.action_dim) * 4
    if (len(train)+len(validation))*row_size <= 64 * 1024**2:
        for split in (train, validation):
            xs = torch.empty((len(split), h+f, config.state_dim), dtype=torch.float32)
            us = torch.empty((len(split), h+f, config.action_dim), dtype=torch.float32)
            for i in range(0, len(split), batch_size):
                xs[i:i+batch_size], us[i:i+batch_size] = training_tensors(
                    split[i:i+batch_size], state_norm, action_norm, method=config.method)
            cache[id(split)] = xs, us

    def chunks(windows, order):
        for i in range(0, len(windows), batch_size):
            ids = order[i:i+batch_size]
            if cache:
                indices = torch.as_tensor(ids, dtype=torch.long)
                xs, us = cache[id(windows)]
                yield xs.index_select(0, indices), us.index_select(0, indices)
            else:
                yield training_tensors([windows[j] for j in ids],
                                       state_norm, action_norm, method=config.method)

    scores = []
    best = None
    best_error = math.inf
    best_epoch = updates = 0
    for epoch in range(1, epochs+1):
        train_loss = 0.
        order = torch.randperm(len(train), generator=generator).tolist()
        for states, actions in chunks(train, order):
            model.reset()
            optimizer.zero_grad(set_to_none=True)
            parts = model.compute_loss(states, actions, None, None, None, bootstrap=config.bootstrap)
            loss = sum(weight * part for weight, part in zip((1.,1.,1.,.1,1.,1.,1.), parts))
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            train_loss += float(loss.detach()) * len(states)
        model.reset()
        evaluator.model.load_state_dict(model.state_dict())
        total = 0.
        for states, actions in chunks(validation, range(len(validation))):
            forecast = evaluator.rollout(states[:, :h], actions[:, 1:h+1], actions[:, h:])
            residual = forecast.member_states.mean(0) - states[:, h:]
            total += float(residual.square().sum())
        error = total / (len(validation)*f*config.state_dim)
        if not math.isfinite(error):
            raise ValueError("nonfinite validation forecast")
        scores.append(dict(epoch=epoch, updates=updates, train_loss=train_loss/len(train),
                           validation_normalized_mse=error))
        if error < best_error:
            best = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_epoch, best_error = epoch, error
        if epoch-best_epoch >= patience:
            break
    model.load_state_dict(best)
    model.reset()
    return model, dict(method=config.method, device="cpu", seed=seed, updates=updates,
                       epochs_requested=epochs, epochs_completed=len(scores), patience=patience,
                       selected_epoch=best_epoch, selected_validation_mse=best_error,
                       selection="lowest validation open-loop normalized MSE across all horizons",
                       optimizer=dict(type="AdamW", learning_rate=learning_rate,
                                      weight_decay=1e-5, max_gradient_norm=1.),
                       batch_size=batch_size, bootstrap=config.bootstrap,
                       train_windows=len(train), validation_windows=len(validation),
                       epoch_scores=scores, duration_s=time.perf_counter()-started,
                       external_logging=False, torch_version=str(torch.__version__))
