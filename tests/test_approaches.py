import csv
from dataclasses import replace
import pytest

from frc_world_model.approaches import (
    SOURCE, PLAN, DECISION, Trial, extract, make_review, labels_for, fit,
)


META = dict(robot_id="kit", map_id="practice", frame_id="LOCAL_NWU", calibration_id="stereo",
            geometry_revision="geom", configuration_revision="slow", session_id="d01-a", day="2026-12-12")
P = (1,1,44,64,1_280_000,1,4.95,2.,4.04,2.,0.,3,.95,.025,3.67,11.49,.21,3,1,652,1)


def plan(t=1_300_000, epoch=1, track=1, length=3.67):
    p = list(P)
    p[1], p[4], p[5], p[14] = epoch, t-20_000, track, length
    return (t, PLAN, tuple(p))


def events():
    return [(100, SOURCE, "DESKTOP_SYNTHETIC"), (1_300_000, DECISION, "ALIGN"),
            plan(), (2_000_000, DECISION, "BLOCKED"), (3_000_000, DECISION, "APPROACH"),
            plan(3_000_000, track=2, length=1.), (12_000_000, DECISION, "ARRIVED_NO_INTAKE")]


def test_causal_first_plan_and_one_per_origin():
    e = events()+[(13_000_000, DECISION, "APPROACH"), plan(13_000_000),
                  plan(13_020_000, epoch=2), (13_120_000, DECISION, "DISARMED")]
    a, b = extract(e, META, "hash", True)
    assert a.plan == P and a.blocked and a.switched
    assert a.x == (3.67,11.49,3,.95,.025,3,1)
    assert a.begin == 1_300_000 and a.end == 12_000_000
    assert a.terminal == "ARRIVED_NO_INTAKE"
    assert not b.blocked and not b.switched and b.terminal == "DISARMED"
    assert not extract([(1, SOURCE, "ROBORIO"), (2, DECISION, "MANUAL/APPROACH"), plan()], META, "hash")
    assert not extract([(1, SOURCE, "ROBORIO"), (2, DECISION, "HOLD/APPROACH"), plan()], META, "hash")


def test_provenance_and_schema_fail_closed():
    bad = list(P)
    bad[14] = float("nan")
    for scene, desktop in [(events(), False), (events()[1:], True),
                           (events()+events(), True), (events()[:2]+[(1_300_000, PLAN, tuple(bad))], True),
                           (events()[:2]+[(2_100_000, PLAN, P)], True),
                           (events()[:2]+[(1_300_000, PLAN, P[:-1])], True),
                           (events()+[(2, DECISION, "HOLD")], True)]:
        with pytest.raises(ValueError):
            extract(scene, META, "h", desktop)
    with pytest.raises(ValueError):
        extract(events(), dict(META, session_id="=macro"), "h", True)


def test_review_rejects_edits_and_false_arrivals(tmp_path):
    a = extract(events(), META, "h", True)[0]
    b = replace(a, key="two", terminal="DISARMED")
    path = tmp_path / "labels.csv"
    make_review([a,b], path)
    with pytest.raises(ValueError):
        labels_for([a,b], path)
    with path.open() as f:
        data = list(csv.reader(f))
    data[1][-2:] = ["arrived", "within measured threshold"]
    data[2][-2:] = ["miss", "target lost"]

    def save(rows):
        with path.open("w") as f:
            csv.writer(f).writerows(rows)
    save(data)
    labels = labels_for([a,b], path)
    assert labels == {a.key:"arrived", b.key:"miss"}
    with pytest.raises(ValueError, match="physical"):
        fit([a,b], labels)
    for bad in [data[:-1], data+[data[1]], data[:2]+[data[2][:-2]+["arrived","no"]],
                [data[0],data[1],data[2][:9]+["0.1"]+data[2][10:]]]:
        save(bad)
        with pytest.raises(ValueError):
            labels_for([a,b], path)
    cut = extract(events()[:-1], META, "cut", True)[0]
    assert cut.terminal == "TRUNCATED"
    save([data[0],list(cut.columns())+["miss", "end missing"]])
    with pytest.raises(ValueError):
        labels_for([cut], path)


def test_model_training_grouped_days_and_no_future_features():
    trials, labels = [], {}
    for d in range(1,15):
        for i in range(10):
            key = f"{d}-{i}"
            row = list(P)
            row[14] = .6+i*.35
            row[15] = 2+row[14]*3
            row[11] = i%3+1
            y = i<5
            trials.append(Trial(key, f"day{d}", f"2026-10-{d:02}", 1000, int(1000+row[15]*1e6),
                                tuple(row), "ARRIVED_NO_INTAKE" if y else "DISARMED", y, y, False))
            labels[key] = "arrived" if y else "miss"
    a = fit(trials,labels)
    assert not a["actuation"] and a["final_test"]=="unscored"
    assert a["validation_metrics"]["arrival_brier"] < .25
    assert a["validation_metrics"]["elapsed_mae_s"] < .00001
    changed = [replace(r,blocked=not r.blocked,switched=not r.switched) for r in trials]
    assert fit(changed,labels) == a
    test = set(a["split"]["groups"]["test"])
    assert test.isdisjoint(a["split"]["groups"]["train"])
    assert fit([replace(r,end=r.end+5_000_000) if r.day in test else r for r in trials],labels) == a
    with pytest.raises(ValueError, match="arrivals and misses"):
        fit(trials, {k:"miss" for k in labels})
    with pytest.raises(ValueError):
        fit(trials[:10], {r.key:"miss" for r in trials[:10]})
