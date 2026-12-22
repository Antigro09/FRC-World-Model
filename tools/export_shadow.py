"""Export the frozen three-member Kitbot forecaster with two batched candidates."""

import argparse
import json
import shutil
from pathlib import Path

import torch

from frc_world_model.frozen import load_frozen_model


class Forecast(torch.nn.Module):
    def __init__(self, predictor):
        super().__init__()
        self.model = predictor.model
        self.predictor = predictor

    def forward(self, states, actions, future):
        return self.predictor.rollout(states, actions, future).member_states


class BatchedForecast(Forecast):
    """Group all three GRU continuations, keeping each member's hidden state private."""

    def forward(self, states, actions, future):
        rnn = self.model.state_base.memory.rnn
        heads = self.model.state_heads
        actions = torch.cat([actions[:, :-1], future[:, :1]], dim=1)
        initial, carry = rnn(torch.cat([states, actions], dim=-1))
        # Member-major order: two candidates for member zero, then one, then two.
        latent = initial[:, -1].repeat(3, 1)
        carry = carry.repeat(1, 3, 1)
        state = states[:, -1].repeat(3, 1)
        steps = []
        for step in range(8):
            if step:
                command = future[:, step].repeat(3, 1)
                x = torch.cat([state, command], dim=-1)
                hidden, carry = rnn(x.unsqueeze(1), carry)
                latent = hidden[:, 0]
            state = state + torch.cat(
                [
                    head.state_mean_layers(latent[2 * i : 2 * i + 2])
                    for i, head in enumerate(heads)
                ],
                dim=0,
            )
            steps.append(state.reshape(3, 2, 6))
        return torch.stack(steps, dim=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequential", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("build/jetson"))
    args = parser.parse_args()
    src = Path("artifacts/kit-model-2")
    dst = args.out
    dst.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(1086)
    _, predictor = load_frozen_model(src)
    module = Forecast(predictor).eval()

    def sample():
        return torch.randn(2, 16, 6), torch.randn(2, 16, 3), torch.randn(2, 8, 3)

    exported = module if args.sequential else BatchedForecast(predictor).eval()
    torch.onnx.export(
        exported,
        sample(),
        dst / "model.onnx",
        input_names=["states", "actions", "future"],
        output_names=["prediction"],
        opset_version=17,
        dynamo=False,
    )
    # Match native/forecast.cu Model field order. No loss of precision or head pruning
    # relative to mean inference. Unused stochastic log-variance heads stay offline.
    rnn = predictor.model.state_base.memory.rnn
    with (dst / "weights.f32").open("wb") as stream:
        for i in (0, 1):
            for key in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
                param = getattr(rnn, f"{key}_l{i}")
                stream.write(param.detach().numpy().astype("<f4").tobytes())
        for head in predictor.model.state_heads:
            for param in head.state_mean_layers.parameters():
                stream.write(param.detach().numpy().astype("<f4").tobytes())
    refs = []
    for _ in range(8):
        args = sample()
        refs.append([x.tolist() for x in (*args, module(*args))])
    (dst / "reference.json").write_text(json.dumps(refs))
    shutil.copyfile(src / "normalization.json", dst / "normalization.json")
    from frc_world_model.jetson_shadow import hashes

    (dst / "checksums.json").write_text(json.dumps(hashes(dst), sort_keys=True))
