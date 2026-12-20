from dataclasses import replace
import json
import math

import numpy as np
import pytest
import torch

from frc_world_model.converter import COMMAND_LAYOUT, EGO_LAYOUT
from frc_world_model.coordinates import localize, restore, LOCAL_METHOD
from frc_world_model.data import SplitConfig, WindowConfig, build_windows, load_jsonl, prepare_offline
from frc_world_model.drive_baseline import DriveBaseline
from frc_world_model.drive_import import convert, simulated_sources
from frc_world_model.evaluation import PredictorInput
from frc_world_model.rwm import ModelConfig, FrozenRWM, make_model
from frc_world_model.training import train_epochs, training_tensors, predictor_callback

WINDOW = WindowConfig(timestep_ns=20_000_000, history_steps=16, horizon_steps=8)


def metadata(i):
    return dict(robot_id="fixture",map_id="room",frame_id="LOCAL_NWU",calibration_id="none",
                geometry_revision="kit",configuration_revision="test",session_id=f"run{i}",
                day=f"2026-10-{i+1:02}")


def rows(count, simulated=True):
    for i in range(count):
        now = i*20_000 + 1_000_000
        yield [i+1,now,now,0,0,1,int(simulated),i*.01,.1,3.12+.001*i,.5,.01,.05,
               .8*math.sin(i),.3*math.cos(i),.1*i,1.]


def read(tmp_path, records):
    path = tmp_path/"test.jsonl"
    path.write_text("".join(json.dumps(r)+"\n" for r in records))
    report = load_jsonl(path,EGO_LAYOUT,COMMAND_LAYOUT)
    assert len(report.records)==len(records)
    return report


def test_command_log_order_latency_and_reset_boundaries(tmp_path):
    source = list(rows(100,False))
    for i,row in enumerate(source):
        row[1] += 350*(i%3)
        row[2] -= 1000
        if i>=27: row[4]+=1
        if i>=58: row[3]+=1
    source[62][5] = 0
    source[63][2] -= 6000
    source[65][1] += 2000
    records, report = convert(source,metadata(0),"physical-fixture",simulated=False,jitter_us=800,age_us=2000)
    assert report["rejected_age_or_gyro"]==3
    assert report["sequence_or_estimator_boundary"]==2
    assert report["segments"]==5
    assert report["commands"]==97-5
    windows = build_windows(read(tmp_path,records).records, WINDOW).windows
    assert len(windows)==(27-23)+(31-23)+(34-23)
    for w in windows:
        assert len({r.episode_key for r in w.history+w.actions+w.targets})==1
        assert all(r.capture_time_ns < r.timestamp_ns for r in w.history)
        assert w.actions[0].timestamp_ns==w.cutoff_ns
        assert w.history_actions[-1].interval_end_ns==w.cutoff_ns
        assert w.targets[0].timestamp_ns==w.cutoff_ns+20_000_000
        assert json.loads(w.history[-1].wire_provenance_json)["sequence"]==json.loads(
               w.actions[0].wire_provenance_json)["sequence"]


def test_nominal_grid_cannot_drift_while_per_tick_jitter_is_small():
    source = list(rows(10,False))
    for i,r in enumerate(source):
        r[1]+=i*300
        r[2]+=i*300
    _, counts = convert(source,metadata(0),"source",simulated=False,jitter_us=650)
    assert counts["timing_boundary"]==3 and counts["segments"]==4


def test_refuse_mislabeling_and_untrusted_timing(tmp_path):
    with pytest.raises(ValueError,match="simulation flag"):
        convert(rows(3),metadata(0),"hash",simulated=False)
    for options in (dict(age_us=20000),dict(jitter_us=10000),dict(age_us=-1)):
        with pytest.raises(ValueError):
            convert(rows(3),metadata(0),"hash",simulated=False,**options)
    (tmp_path/"kitbot-stress-0.wpilog").touch()
    assert list(simulated_sources(tmp_path))[0][1]["day"]=="2001-01-01"
    (tmp_path/"kitbot-sim-0.wpilog").touch()
    with pytest.raises(ValueError):
        list(simulated_sources(tmp_path))


def test_train_only_fit_full_epoch_no_future_labels_and_global_origin_invariance(tmp_path):
    values = []
    for i in range(8):
        data, _ = convert(rows(32),metadata(i),f"source{i}",simulated=True)
        values.extend(data)
    report = read(tmp_path,values)
    splits, windows, sn, an = prepare_offline(report,EGO_LAYOUT,COMMAND_LAYOUT,WINDOW,
        SplitConfig((.625,.125,.125,.125),"example","day"),method=LOCAL_METHOD)
    assert sn.centers[:3] == (0.,0.,0.) and sn.fit_count == 160
    train, val = [windows[name].windows for name in ("train","validation")]
    assert len(train)==45 and len(val)==9
    assert len(set.union(*(set(days) for days in splits.groups.values())))==8
    cfg = ModelConfig(method=LOCAL_METHOD,state_dim=6,action_dim=3,ensemble_size=2,
                      history_horizon=16,forecast_horizon=8)
    with pytest.raises(ValueError,match="overlap"):
        train_epochs(train, train[:1],sn,an,cfg,epochs=1)
    with pytest.raises(ValueError,match="overlap"):
        train_epochs(train,[replace(val[0],episode_key=("other",train[0].episode_key[1],()))],
                     sn,an,cfg,epochs=1)
    states, commands = training_tensors(val[:1],sn,an,method=LOCAL_METHOD)
    assert tuple(states.shape)==(1,24,6)
    assert torch.equal(states[0,15,:3],torch.zeros(3))
    assert torch.allclose(commands[0,16],torch.tensor(an.transform(val[0].actions[0].values)))
    model, info = train_epochs(train,val,sn,an,cfg,epochs=2,batch_size=16,patience=1,seed=1086)
    assert info["selected_epoch"] in (1,2) and info["updates"]==6
    inputs = PredictorInput.from_window(val[0])
    origin = (7.,-2.,1.8)
    moved = replace(inputs,history=tuple(restore(x,origin) for x in inputs.history))
    for fn in (predictor_callback(model,cfg,sn,an),DriveBaseline.fit(train)):
        a,b = fn(inputs),fn(moved)
        assert len(a)==len(b)==8
        assert np.allclose([restore(s,origin) for s in a],b,atol=1e-6)
        assert np.allclose(fn(inputs),a)
    for x in moved.history:
        assert np.allclose(restore(localize(x,origin),origin),x)


def test_shared_history_exactly_matches_independent_replays():
    torch.manual_seed(31)
    cfg=ModelConfig(method=LOCAL_METHOD,state_dim=6,action_dim=3,ensemble_size=3,
                    history_horizon=16,forecast_horizon=8)
    model = make_model(cfg)
    frozen = FrozenRWM(model,cfg)
    states, actions, future = torch.randn(4,16,6),torch.randn(4,16,3),torch.randn(4,8,3)
    actual = frozen.rollout(states,actions,future)
    initial = actions.clone()
    initial[:,-1] = future[:,0]
    with torch.inference_mode():
        for head_index,head in enumerate(model.state_heads):
            model.reset()
            obs = states
            for i in range(8):
                latent = model.state_base(obs,initial if i==0 else future[:,i:i+1])
                mean,_ = head(latent,obs)
                torch.testing.assert_close(actual.member_states[head_index,:,i],mean,rtol=0,atol=0)
                obs=mean.unsqueeze(1)
    model.reset()
    assert torch.equal(frozen.rollout(states,actions,future).member_states,actual.member_states)
    assert model.state_base.memory.hidden_states is None
