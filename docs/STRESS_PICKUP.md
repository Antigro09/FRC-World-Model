# 1086 pickup model under uncertainty

I wanted to know whether adding more neurons would help us collect FUEL when the tracks were a little off. I ran the same training data through five networks. I would keep **12 inputs, 32 hidden units and one pickup probability** for this simulator. Before going any bigger I want to log what the rollers and the ball are actually doing.

This is the desktop planner's per-ball transition model. The [planner and evaluation](https://github.com/Antigro09/1086-On-The-Fly-A-Star/blob/main/tools/live-sim/STRESS.md) handle candidate routes, forecasts of crossings, traffic response and the score. The GRU drive predictor and physical robot code are separate. The network doesn't command motors.

## From a candidate route to a probability

One row represents one tracked ball at the start of a proposed action. All 12 values are available at decision time. Sample every 40 ms plus the endpoint. Transform each center to planned robot coordinates and subtract 0.47 m forward to reference the intake. Use the closest sample for the first five values and for closing speed and slip.

| CSV field | Meaning |
|---|---|
| near, lateral, forward | Range, absolute lateral error and signed forward error from the intake, in m |
| speed, turn, end | Chassis speed in m/s, absolute yaw rate in rad/s and final range in m |
| closing, slip | Forward and absolute lateral velocity of the robot at this offset in m/s, including rotation. Assumes stationary FUEL |
| dwell | Estimated seconds in the roller window along the candidate route |
| neighbors | Other observed tracks within 34 cm |
| age | Seconds since the last detection at decision time |
| scatter | Smoothed position residual in m |

A shared dense layer applies 32 tanh units. One sigmoid estimates the chance of capturing the piece on this approach. The sum estimates tracked pickups. Untracked balls can still be collected. A second route uses the same snapshot of measurement age and scatter, with the remaining probability as the weight. The model cannot predict where an escaped ball will roll. Tracking refreshes before the next decision.

## Test design

We requested 1,000 synthetic layouts, seeds 12000–12999, from the previous policy operating with noisy observations and the simulated roller. Only complete approaches yield rows. A guard stop can end the episode before the first approach completes. 975 layouts yielded 36,370 rows. Of those layouts, 682 went to training, 146 to validation and 147 to testing. No layout spans partitions. This is a conditional pickup test and excludes interrupted approaches. The independent full-run benchmark counts every start, including guard stops and timeouts.

Each network trained for 60 epochs in each of three initializations with Adam, binary cross entropy and batches of 512. We picked checkpoints by validation loss. We chose the smallest parameter count within 2% of the best mean validation Brier score, then its lowest validation Brier initialization. The 2% allowance is an engineering choice. Brier is the mean squared error of individual probabilities. Count MAE is the mean absolute error of the sum for tracked pieces. Both are better when lower.

| Inputs × hidden | Parameters | Mean validation Brier | Test Brier | Test count MAE |
|---|---:|---:|---:|---:|
| Frozen v1 | 97 | — | 0.03157 | 0.315 |
| 6 × 12 retrained | 97 | 0.01941 | 0.01879 | 0.289 |
| 6 × 32 | 257 | 0.01878 | 0.01822 | 0.270 |
| 12 × 12 | 169 | 0.01632 | 0.01491 | 0.226 |
| **12 × 32** | **449** | **0.01550** | **0.01422** | **0.217** |
| 12 × 64 | 897 | 0.01530 | 0.01449 | 0.213 |

On the same 545 test approaches, a closest-sample rectangle got 0.253 count MAE. The extra six inputs together helped more than widening the six-input net. We haven't isolated the contribution of each input. The 64-unit model had a small count-error advantage. At twice the parameter count it did slightly worse on held-out probability error. See [raw metrics, split and CSV digest](experiments/stress-pickup-v2.json).

## Reproduce

With the [desktop simulator](https://github.com/Antigro09/1086-On-The-Fly-A-Star/tree/main/tools/live-sim) built as a sibling, run from this repository with the training environment active. Use fresh output paths.

```sh
planner=../1086-On-The-Fly-A-Star
"$planner/build/livesim/1086-Live-Sim/Start-Mac.command" --samples 12000 1000 "$PWD/observations.csv"
python -m frc_world_model.stress_pickup observations.csv "$planner/tools/live-sim/pickup-v1.txt" artifacts/replay-v2
python -m pytest -q
```

The trainer writes each candidate, metrics.json and the selected pickup-v2.txt. Keep the previous export for comparisons. The deployment here is a Java desktop resource only. Timing-dependent planner fallbacks can change a regenerated CSV. Verify its SHA-256 before claiming exact replication. Matching Java and Python predictions were checked over 1,565 candidate-ball pairs on replays 15004 and 15085 with maximum absolute error below 1e-12.

## What I would try next

1. **Record the intake.** Collect synchronized timestamps for odometry, stereo range and variance, object track age, raw misses, robot-relative ball velocity, intake RPM, current, beam-break edges and the executed route. Save failed approaches and interrupted runs. Use side video for held, deflected, jammed or untouched labels. A bare swerve base can measure track errors and delays. It cannot label roller outcomes. Group the splits by practice day and camera setup.
2. **Make uncertainty depend on the sensor.** Measure dropout streaks and error versus range and angular speed. Fit a tracker with covariance and test it against the current smoother. [Sinopoli et al.](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2003/4079.html) study the effect of intermittent measurements on estimation uncertainty. Our current age and scatter are proxies.
3. **Predict multiple kinds of misses.** Try a small shared head for capture, escape displacement and time until the intake is free. Cluster boxes need a separate count distribution or tracked instances. Do not treat one box as one physical ball. Compare the same routes under several sampled outcomes. [PETS](https://proceedings.neurips.cc/paper_files/paper/2018/hash/3de568f8597b94bda53149c7d7f5958c-Abstract.html) motivates testing ensemble uncertainty and sampled dynamics. Keep the independent motion guard.
4. **Test memory before a big model.** Try a short history of observed 2D opponent velocity and acceleration with turn, pause and reverse hypotheses. Compare against constant velocity, then a small recurrent model. [PlaNet](https://proceedings.mlr.press/v97/hafner19a.html) combines deterministic and stochastic state. [TD-MPC2](https://arxiv.org/abs/2310.16828) found benefits from scaling models and data across many tasks. Neither gives an optimal network size for our 1086 pickup problem. Recheck full-run pickups, stops, tail latency and calibration on new days before increasing capacity.
