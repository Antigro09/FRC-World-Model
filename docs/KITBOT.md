# Train from kitbot practice

The [Jetson motion viewer](JETSON.md) can now read the same 17 values over NT4 on `/WorldModel/DriveV1`. The training log remains the durable record. The viewer drops late predictions and never sends a motion request.

**Start with the measured rules in the robot.** The Jetson estimates FUEL location. The roboRIO evaluates reachable targets, follows one approach and holds. The laptop trains and compares predictors offline. The Orange Pi supplies optional localization. There is no Python, Torch or remote inference call in the 20 ms drive loop.

| Question | Input | Output | Training |
|---|---|---|---|
| Where is the FUEL? | Rectified left image, synchronized right image, calibration and mount | IDs, confidence, position and uncertainty in metres | [Detector instructions](../../Custom-Vision/docs/FUEL.md) and measured stereo checks |
| Is the corridor clear? | Dense stereo disparity, camera pose and minimum coverage | Unknown, clear or blocked plus temporary obstacle envelopes | Geometric check, independent of class |
| Where does this command take us? | History of pose, body velocity and applied chassis commands plus a proposed command sequence | Predicted ego state over the next 160 ms | Recurrent world model, linear response and simple baselines |
| Did the chosen approach work? | First accepted plan's route length, ETA, group size, confidence, uncertainty, visible count and obstacle count | Factual probability of verified arrival and a correction to expected elapsed time | Offline reviewed run regression |
| Which target should the base approach? | Currently observed pieces, reachable stand-off poses and checked trajectory times | One selected anchor and a timed plan | [Deterministic scoring](../../1086-On-The-Fly-A-Star/docs/Studio.md), at most six solves. No learned authority |

A collection outcome requires a real mechanism and independent evidence. A camera track disappearing or a pose estimate reaching a goal is insufficient.

## 1. Record motion

After [commissioning](../../FRC-Swerve-Kitbot/docs/COMMISSIONING.md), use MANUAL for isolated drive data and SHADOW for comparing choices while manually driving. Reseed the measured home origin at rest. Log the actual mode, tire state, battery, floor, weight, geometry and software configuration. Save each WPILOG with its day and session. Never rename a simulator log to a hardware session.

I would start with **60 usable minutes over at least seven separate days**. At 50 Hz that is approximately 180,000 ticks before rejection. Cover straight starts and stops, strafes, arcs, yaw in place, simultaneous translation and rotation, changes of direction and braking from different speeds. Repeat both directions and different battery states. Stay inside the commissioned envelope. Leave plenty of uninterrupted runs of several seconds. Split by day, never by individual video frame or overlapping 20 ms window.

`/RealOutputs/WorldModel/DriveV1` contains one double array per accepted command. The capture is the causal odometry state used for that command.

| Indices | Meaning |
|---|---|
| 0–6 | sequence, FPGA acceptance µs, odometry µs, reset counter, correction counter, gyro valid, simulation flag |
| 7–9 | estimated X and Y in metres, yaw in radians |
| 10–12 | measured forward, left (m/s) and counterclockwise rate (rad/s) in body axes |
| 13–15 | accepted body twist in the same order, after software desaturation |
| 16 | desaturation multiplier, already applied |

These labels are causal pose estimates. Without an independent reference they cannot measure true field drift. Commands are requests accepted by software. They are not measured motor torque. Source clocks and epochs are retained. Missing sequence numbers, gyro loss, resets, corrections or invalid timing break a run. The last action in an unclosed segment is excluded.

Use the existing `.venv`, or install this package's `training` extra with Python 3.12 in a separate laptop environment. Keep logs and checkpoints under the ignored `artifacts` directory. Create a `sessions.json` file alongside the logs. This example shows one entry. Supply every independent session with its real metadata. Use a simple alphanumeric session ID with underscores or hyphens.

```json
[
  {
    "path": "d01-01.wpilog",
    "metadata": {
      "robot_id": "1086-x2st-bare",
      "map_id": "garage-survey-v1",
      "frame_id": "LOCAL_NWU",
      "calibration_id": "measured-wheel-gyro-revision",
      "geometry_revision": "measured-x2st-revision",
      "configuration_revision": "controller-and-limits-revision",
      "session_id": "d01-01",
      "day": "2026-12-19"
    }
  }
]
```

## 2. Import, train, compare

From `FRC-World-Model` use fresh output paths. The timing values below illustrate a **2 ms** grid tolerance and **10 ms** maximum state age. Set them from real timestamp measurements before fitting. Both default to zero for exact fixtures. Inspect `sources.json` after import. Rejection counts, maximum age, maximum grid error and segment count indicate whether the training windows are usable. Do not increase tolerances simply to avoid a failed import.

```sh
export OMP_NUM_THREADS=1
PY=.venv/bin/python
$PY -m frc_world_model.drive_import --sessions artifacts/drive/sessions.json \
  --jitter-us 2000 --age-us 10000 --output artifacts/physical-01
$PY tools/train_offline.py artifacts/physical-01/drive.jsonl --config configs/swerve.json \
  --epochs 32 --batch-size 64 --patience 6 --seed 1086 --output artifacts/model-01
$PY tools/evaluate_offline.py artifacts/model-01 artifacts/physical-01/drive.jsonl \
  --config configs/swerve.json --output artifacts/validation-01.json
```

[Configuration](../configs/swerve.json) uses a nominal 20 ms tick. At each forecast cutoff it takes 16 × 6 states, 15 × 3 previous action intervals and 8 × 3 planned actions. It predicts 8 × 6 states at 20–160 ms. Training uses the subsequent accepted actions as the factual candidate. No future observations go in the input. Positions and yaw are expressed relative to the last known pose, then restored to the local map. Body velocities retain their axes.

The recurrent model has a shared two-layer GRU with 256 hidden units per layer and three ensemble members with 128-wide mean and log-standard-deviation branches. It uses AdamW, gradient clipping and validation-based checkpoint selection. Ensemble spread is a diagnostic until calibrated. The ARX comparison is a regularized linear model of next velocity from the last two measured velocities, current and previous commands and a bias. It rolls forward to pose. All learned statistics come from training data. The day split uses 60/15/15/10% for train, validation, calibration and locked test. A whole session that spans days keeps those days together.

## 3. Review approaches

Once a safe single approach works, record **200–500 independent attempts** as a starting target. Use separately seeded ASSIST or AUTO runs, allowing one attempt per origin. Randomize taped layouts across days. Cover close singles vs far groups, the reverse, two similar choices, shadows, glare, occlusions, near-empty scenes, static detours and safe soft-prop crossings. Also record no-target and no-path holds. These are critical control tests even though they have no executed approach for the outcome fit.

Use an external stationary camera or tape measurements. Before collection choose the acceptance tolerance and document it. Keep a fixed view of the marked target, robot center and heading. Record the original anchor's patch. If the controller switches track IDs, check whether it still stopped at that same physical patch. Cover every attempt, especially failures.

```sh
PY=.venv/bin/python
$PY -m frc_world_model.approaches review --sessions artifacts/attempts/sessions.json \
  --output artifacts/attempts/labels.csv
# Review the video. Fill only review and notes in the CSV.
$PY -m frc_world_model.approaches fit --sessions artifacts/attempts/sessions.json \
  --labels artifacts/attempts/labels.csv --output artifacts/attempts/report.json
```

The [extractor](../frc_world_model/approaches.py) uses `/Kitbot/TimingSource`, `/Kitbot/Decision` and `/Kitbot/PlanV1`. It records the first accepted ALIGN or APPROACH plan per pose seed. Manual and shadow proposals do not count. Start and end are FPGA microseconds. The elapsed label includes waiting after action begins. ID switches and later blocks are review context only. Re-extraction checks all original columns so preserve values and column order.

| review | notes example |
|---|---|
| `arrived` | Controller held at the original patch. Tape error 0.04 m, heading within limit. |
| `miss` | Stopped at the nearer distractor. Original anchor was still visible. |
| `exclude` | Video cut off before the stop. No independent outcome. |

An arrival also needs `ARRIVED_NO_INTAKE`. Mark incomplete or identity-changing attempts as excluded. Simulated logs can be reviewed with `--desktop` and cannot fit this model. A starter review from the controller test is in `artifacts/approach-example/labels.csv` on this laptop. Its blanks are intentional.

Regularized logistic regression estimates observed stand-off success. A separate ridge fit estimates elapsed time minus the original ETA. Compare validation Brier score with the training success rate and elapsed-time MAE with the original ETA. Keep both arrival and miss examples in the train split. Both fits are advisory and omit post-decision fields. The resulting model sees the **chosen** approach only. It cannot prove which untried cluster would have worked better. For that comparison, repeat matched layouts in randomized order with different strategies, including nearest reachable and yield per second. Compare time to verified arrival, actual yield when an intake exists, false stops, minimum measured clearance, switches and missed deadlines. Keep unsuccessful trials in the denominator.

## Desktop evidence

The laptop run used 24 simulated sessions of 260 ticks, 3,318 training windows, 948 overlapping validation windows and 1,664 optimizer steps. Epoch 30 of 32 was selected. Validation mean position error at 160 ms was 5.29 mm for the GRU, 5.06 mm for ARX and 41.05 mm for constant velocity. Removing actions raised the GRU error to 87.17 mm. Removing history raised it to 6.45 mm. The final test partition was left unscored.

A separate ten-run synthetic challenge used abrupt command switches. At slow speeds ARX averaged 3.86 mm and the GRU 4.31 mm. The GRU had the smaller slow-speed p95, 11.13 vs 12.82 mm. At higher simulated speeds ARX averaged 20.07 mm and the GRU 23.44 mm. Neither is verified on hardware. Keep the simpler baseline in the comparison. Public competition images train appearance. They lack the paired accepted commands and synchronized chassis measurements needed for these forecasts.

To reproduce, run the kitbot test with new absolute directories for `-Dfrc.drive.export` and `-Dfrc.drive.challenge`. Import each directory separately with `--simulation DIR` in place of `--sessions … --jitter-us … --age-us …`. Train on the regular sessions and evaluate the separate challenge using `tools/stress_drive.py MODEL --training TRAIN/drive.jsonl --challenge STRESS/drive.jsonl --output REPORT.json`. The laptop's original reports are `artifacts/kit-evaluation-2.json` and `artifacts/kit-stress-a/report.json`.

For a future one-piece game, use a capacity of one as a ranking experiment. A mechanism sensor must separately establish empty/held state. Eligibility then changes to available placement slots and a confirmed placement updates the slot ledger. Those state transitions belong to observed world state. A learned forecast cannot invent a held piece or mark a slot filled.
