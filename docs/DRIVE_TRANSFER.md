# Why the Kitbot forecast overshot

For PCS I'd keep constant velocity as the reference for where we’ll be in 160 ms. We can run the learned predictions alongside it. Neither has permission to drive.

## What was going wrong

On 330 simulation training ticks with a steady request (six identical commands, translation above 0.25 and up to 0.51 m/s), the median measured/requested speed ratio was **1.373**. In the steady moving robot subset, the median request was 0.500 m/s, measured starting speed was 0.438 m/s and the frozen model predicted 0.683 m/s by the last step. It was reproducing the simulator’s excessive gain. We need a measured distance check before blaming a specific motor constant, slip or encoder scale.

The model predicted 103.35 mm of travel vs 68.37 mm in odometry. Median capture spacing was 157.17 ms vs the nominal 160 ms. At 0.438 m/s that timing difference accounts for about 1.2 mm. A clock correction alone won't fix the roughly 35 mm overshoot.

## What we changed

    16 DriveV1 rows at 20 ms intervals
      -> frozen GRU forecast for continuing the last request
      -> constant robot-relative velocity and yaw rate integrated in the field frame
      -> fit a correction to that baseline at 20, 40, ... 160 ms
      -> choose the learned XY path only if it passes validation

We adapted only the output layer. No original weights were updated. The new layer learns 32 coefficients from real logs. For each horizon it uses the old forecast minus the baseline, baseline displacement, requested minus measured velocity, and recent velocity change. It shares weights between field axes. Training minimizes robust displacement error normalized by horizon with a 0.03 m/s Huber transition and ridge penalty 0.1. We left the recurrent weights frozen given how little independent motion we have. Future requests and positions never enter the predictor. The targets are subsequent odometry under actual driver behavior. This tests expected continued motion. It does not validate the hypothetical stop path, yaw, opponent tracking or pickup policy.

## What won

Position error in millimeters at 160 ms. Smaller is better.

| Sample | Windows | Original median | Adapted median | Constant velocity median | Adapted p95 | Constant velocity p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 124 | 34.76 | 3.90 | 3.65 | 39.31 | 43.16 |
| Moving at cutoff | 106 | 34.80 | 3.82 | 3.45 | 30.40 | 35.80 |
| Moving, unchanged request | 24 | 34.92 | 0.98 | 1.92 | 3.36 | 3.81 |
| Request changed | 94 | 33.91 | 7.30 | 5.04 | 40.94 | 46.75 |
| Disjoint history and target intervals | 17 | 34.57 | 5.08 | 3.95 | 21.71 | 22.59 |

The robust head improved mean error (9.59 vs 10.52 mm for constant velocity) on the overlapping sample. That reversed on the disjoint sample (8.21 vs 7.69 mm). On log 3 the learned median was 7.91 vs 2.27 mm. The steady subset comes from just two logs and uses future requests to label the comparison, so we can't route predictions using that label.

Fourteen archived files yielded five DriveV1 logs, 6,972 rows, 730 eligible histories and 124 scored windows from four logs. The other log had no complete eligible target interval. We kept the existing History checks, required every endpoint through the next eight steps to qualify, and enforced 4 ms grid and horizon tolerances. Input age uses log time, without network delay. Moving means at least 0.1 m/s. Each scored recording was withheld in full from its fit. Inner validation also withheld whole recordings. The disjoint check takes the earliest eligible window and skips overlapping input and target rows per log.

This is development evidence. We revised the loss and selector after seeing results. The first least-squares head scored 7.61 mm median and the first permissive selector scored 4.64 mm. New practice days are needed for an untouched test. The exported head is refit on all eligible windows after evaluation.

## Fallback and reproduction

The selector splits by current translation request error below or at least 0.12 m/s. Each group needs at least 12 windows from three logs, over 5% lower mean error, no worse median or p95 and no worse mean on any contributing log. Speed or yaw rate outside the tested limits forces constant velocity. Neither group qualified. All 124 scored selections matched constant velocity. A separate Mac CPU check of the final wrapper returned finite constant-velocity paths for all 730 eligible histories. Missing or stale history still prevents a forecast.

From this checkout with NumPy, wpiutil and ONNX Runtime installed, supply the private WPILOG directory and original exported package. The optional simulator diagnosis uses artifacts/kit-2/drive.jsonl and artifacts/kit-model-2/dataset.json.

```sh
python -m tools.replay_drive_transfer /path/to/archived-logs --package build/cuda
python -m pytest -q tests/test_drive_transfer.py tests/test_jetson_shadow.py tests/test_drive_training.py
```

[Aggregate report](evidence/drive-transfer.json) lists window counts and median, p95, mean in that order. [Trained head](../exports/drive-transfer-v1.json) binds to the exact base package. To review it later, supply that JSON to the read-only Jetson runtime via `--motion-review PATH`. The wrapper adds `continued_motion_xy.source` and eight `field_m` points to the local forecast while preserving both original candidates. This is opt-in. No boot settings, robot code or device images changed. The fallback selects a trajectory after GRU inference. It cannot recover a failed inference or missed deadline.

At PCS record measured straight runs, starts, braking, strafes and turns on separate runs. Compare measured distance with odometry and the requested speed. Keep another practice day completely separate before deciding whether to trust the learned correction.
