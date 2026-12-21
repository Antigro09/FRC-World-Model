import csv

import numpy as np
import pytest
import torch

from frc_world_model.sim_pickup import COLUMNS, export, load, metrics, split, tensors, train


def dataset(tmp_path):
    path = tmp_path / "data.csv"
    with path.open("w") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        for seed in range(20):
            for ball in (1, 2):
                writer.writerow([seed, 1, ball, 1, 2, .2, 1, ball/2, 0, 0, 1, 0, .1, ball-1])
    return path


def test_episode_split_and_features(tmp_path):
    data = load(dataset(tmp_path))
    a, b, c = split(data)
    assert [len(x) for x in (a, b, c)] == [28, 6, 6]
    assert len(set(a[:, 0]) | set(b[:, 0]) | set(c[:, 0])) == 20
    modified = data.copy()
    modified[:, :7] += 3
    modified[:, -1] = 1-modified[:, -1]
    assert torch.equal(tensors(data)[0], tensors(modified)[0])
    result = metrics(c, np.full(len(c), .5))
    assert result["model_mae"] == 0 and result["patch_mae"] == 1


def test_export_order(tmp_path):
    a, b, c = split(load(dataset(tmp_path)))
    net, _ = train(a, b, 2)
    name, *weights = export(net).split()
    assert name == "sim-pickup-v1"
    w = np.array(weights, dtype=float)
    hidden = w[:84].reshape(12, 7)
    expected = np.tanh(c[:, 7:-1] @ hidden[:, :6].T + hidden[:, 6]) @ w[84:96] + w[-1]
    assert np.allclose(expected, net(tensors(c)[0]).detach().numpy().ravel(), atol=1e-6)


def test_bad_rows(tmp_path):
    path = dataset(tmp_path)
    with path.open("a") as f:
        f.write(path.read_text().splitlines()[1]+"\n")
    with pytest.raises(ValueError, match="Duplicate"):
        load(path)
    path.write_text(path.read_text().replace("0.5", "nan"))
    with pytest.raises(ValueError, match="invalid"):
        load(path)
