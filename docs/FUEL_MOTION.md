# Predicting a FUEL roll from a single camera

I want to know whether a ball will still be at the point I'm aiming for half a second from now. This is the ball-motion part of the world model. The existing learned drive predictor, PCS calibration, search policy and competition services are unchanged. This experiment cannot send commands.

[Inspector and recording instructions](https://github.com/Antigro09/Custom-Vision/blob/main/docs/DRIVEWAY.md) · [Tracker](../frc_world_model/fuel_motion.py) · [Experiment](../tools/benchmark_fuel_motion.py)

## What goes through it

```mermaid
flowchart LR
  boxes["V8 individual boxes"] --> survey["Ball-center plane + pose"]
  survey --> hits["x, y, error scale, observation index"]
  hits --> tracks["Associate by predicted position"]
  tracks --> fit["Fit recent velocity and slowing"]
  fit --> future["160, 320, 500, 1000 ms"]
  future --> rank["Score visible pickup areas"]
  future --> replay["Inspector"]
  rank --> replay
```

Use one `FuelTracker` per clip and pose epoch. Pass every capture time in strictly increasing seconds, including blank frames. Each `Hit(x, y, sigma, index)` is an individual measurement in a fixed local frame in meters. With the base stationary that's forward and left from the robot center. Moving recordings need a pose at exposure time. A missing pose or a revised coordinate frame breaks the track history. Never feed raw moving-camera coordinates to this estimator.

- The spatial grid proposes neighbors. The nearest admissible pairs get one observation each. There is no hard track count. Crossing paths and crowded piles can still swap IDs.
- A track retains up to 600 ms of measurements. A short linear fit over 220 ms picks up launches. For consistent motion, a quadratic fit estimates acceleration opposite the direction of travel. Noisy fits lean toward a surface prior of 0.65 m/s². Weak displacement evidence favors rest. A position fit with a large residual falls back to the short window.
- For speed v and slowing a, travel is v·t − a·t²/2 through t = v/a. Beyond rest, travel stays fixed. A zero drag estimate uses linear motion. This assumes straight ground rolls. Impacts, bounces, strong slope and carpet changes can defeat it.
- Each output has an ID, last observation, current x/y and vx/vy, age, sample count, recent trail and four [seconds, x, y, radius] predictions. Radius combines estimated spatial scatter, velocity error times elapsed time and a 0.28·time² term in quadrature. It grows with missed time. It is a heuristic without calibrated probability coverage.
- A mature track can coast up to 400 ms without a hit. A gap over 180 ms restarts the velocity fit when the ball is seen again. Unknown velocities are omitted from the Inspector chart. Hidden, immature and over-0.5 m radius tracks are excluded from scoring.
- At each horizon, start with the closest available predicted center and include untaken centers within 0.55 m. Sum 1/(1 + 4·radius) over those balls and divide by 0.75 + straight-line range in meters. Show the best area and alternatives. This simple score doesn't check obstacles, robot dynamics, route length or pickup success.

## Frozen synthetic check

```sh
PYTHONPATH=. .venv/bin/python tools/benchmark_fuel_motion.py --seed 424242
.venv/bin/python -m pytest -q tests/test_fuel_motion.py
```

I used seeds 1086–1089 during development. The table uses a separate set of seeds 424242–424245, 100 two-second clips per condition. All use the same generator family. Every method sees the same measurements, ages and scoring times. This evaluates position prediction after localization, with one simulated physical ball per clip. It does not measure the camera, association through piles or field performance.

| 500 ms mean center error (cm) | Times scored | Hold last | Short CV | Long CV | Tracker | Tracker p95 | Inside radius |
|---|---:|---:|---:|---:|---:|---:|---:|
| Still | 3,704 | 2.60 | 9.67 | 3.07 | **1.47** | 6.23 | 99.8% |
| Slowing roll | 3,700 | 42.85 | 15.46 | 20.23 | **6.96** | 20.18 | 75.4% |
| During a 240 ms gap | 596 | 57.38 | 22.20 | 29.93 | **8.34** | 21.54 | 80.5% |
| Constant-speed glide | 3,706 | 103.40 | 9.74 | **3.10** | 6.88 | 21.94 | 77.4% |

The short constant-velocity baseline starts at the last measurement and uses the velocity from the recent fit. Long CV fits both intercept and velocity to the retained observations. The longer fit wins on a perfect glide. At 160 ms the slowing-roll means were 15.94, 5.11, 6.33 and 2.70 cm respectively. The gap means were 30.46, 8.50, 12.01 and 3.74 cm. No eligible window was discarded for insufficient history in this run. Adjacent windows overlap and aren't independent trials.

The generator samples 20, 25 or 30 Hz, 0.5–3.5 cm per-axis Gaussian measurement noise, 4% random misses, 0.7–3.2 m/s launch speed and 0.25–1.35 m/s² slowing for rolling cases. Scoring starts after 0.5 s. Gap scores use only hidden frames. Future truth comes from the independent trajectory equation, including beyond the last input observation.

On the development Mac, the tracker and all four rankings together took 0.154/0.221 ms median/p95 with six tracks and 0.963/1.280 ms with 32 in this run. Camera, inference, geometry, logging, rendering and network time are outside those numbers. Jetson measurements are pending.

## What would change my mind

Keep the final six driveway clips untouched while tuning on the first twelve. Record misses, swaps and compression/timing issues. Compare each clip and each condition to the baselines. If the long CV fit wins on real rolls, investigate surface drag and alignment first. Check the predicted radius against observed error by distance and missed time before using it for any clearance decision. Repeat on a separate day and on field carpet.
