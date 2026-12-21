import csv
import json
import numpy as np
import pytest

from frc_world_model.stress_pickup import SCHEMA, SHAPES, fit, predict, subset
from frc_world_model.sim_pickup import load, split


def test_stress_split_and_export(tmp_path):
    data = tmp_path / "observations.csv"
    with data.open("w") as f:
        w = csv.writer(f)
        w.writerow(SCHEMA)
        for seed in range(20):
            for count in range(1, 4):
                w.writerow([seed, 1, count, 1, 3, 0, 1, *([.10*count]*12), int(count == 1)])
    rows = load(data, SCHEMA)
    parts = split(rows)
    assert [len(np.unique(part[:, 0])) for part in parts] == [14, 3, 3]
    assert np.array_equal(subset(rows, 6)[:, -1], rows[:, -1])
    previous = tmp_path / "pickup-v1.txt"
    previous.write_text("sim-pickup-v1\n"+"0 "*97+"\n")
    out = tmp_path / "models"
    fit(data, previous, out, epochs=2, repeats=2)
    report = json.loads((out / "metrics.json").read_text())
    assert len(report["candidates"]) == len(SHAPES)
    assert report["frozen_v1"]["brier"] == .25
    text = (out / "pickup-v2.txt").read_text()
    assert text == (out / (report["selected"]+".txt")).read_text()
    assert 0 < predict(text, rows).min() <= predict(text, rows).max() < 1
    modified = rows.copy()
    modified[:, :7] += 10
    modified[:, -1] = 1-modified[:, -1]
    assert np.array_equal(predict(text, rows), predict(text, modified))


@pytest.mark.parametrize("bad", ["nan "*169, "0 "*168, "0 "*170])
def test_reject_wrong_export(bad):
    with pytest.raises(ValueError):
        predict("sim-pickup-v2 12 12\n"+bad, np.zeros((1, 20)))
