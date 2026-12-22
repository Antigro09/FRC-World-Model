"""Compare every FP32 sequence element to frozen PyTorch on independent inputs."""

import argparse
import json
from pathlib import Path

import numpy as np

from frc_world_model.jetson_shadow import Predictor


def generate(path, count):
    import torch

    from frc_world_model.frozen import load_frozen_model

    torch.set_num_threads(1)
    torch.manual_seed(2127)
    _, model = load_frozen_model(Path("artifacts/kit-model-2"))
    rows = []
    for i in range(count):
        scale = (
            (0.0, 0.25, 1.0, 2.0, 4.0)[i % 5]
            if i < 5
            else (0.25, 0.5, 1.0, 2.0, 4.0)[i % 5]
        )
        s, a, f = [
            torch.randn(2, length, dim) * scale
            for length, dim in [(16, 6), (16, 3), (8, 3)]
        ]
        if i % 2 == 0:
            s[1] = s[0]
            a[1] = a[0]
            f[0] = a[0, -1]
            f[1] = 0
        want = model.rollout(s, a, f).member_states
        rows.append(tuple(t.detach().numpy() for t in (s, a, f, want)))
    np.savez(path, **dict(zip(("s", "a", "f", "ref"), map(np.stack, zip(*rows)))))


def validate(path, folder, library):
    model = Predictor(folder, cuda_library=library)
    with np.load(path, allow_pickle=False) as values:
        s, a, f, want = [values[k] for k in ("s", "a", "f", "ref")]
    got = np.stack([model.raw(*args) for args in zip(s, a, f)])
    np.testing.assert_allclose(got, want, rtol=0, atol=2e-5, equal_nan=False)
    return {
        "backend": model.backend,
        "windows": len(s),
        "scalars": got.size,
        "max_error": float(np.max(np.abs(got - want))),
        "mean_error": float(np.mean(np.abs(got - want))),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--generate", action="store_true")
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--package", type=Path, default=Path("build/jetson"))
    p.add_argument("--cuda-library", type=Path)
    args = p.parse_args()
    if args.generate:
        generate(args.path, args.samples)
    else:
        print(
            json.dumps(validate(args.path, args.package, args.cuda_library), indent=2)
        )
