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
- The original c2a04f7 track retained up to 600 ms of measurements. A short linear fit over 220 ms picks up launches. For consistent motion, a quadratic fit estimates acceleration opposite the direction of travel. Noisy fits lean toward a surface prior of 0.65 m/s². Weak displacement evidence favors rest. A position fit with a large residual falls back to the short window.
- For speed v and slowing a, travel is v·t − a·t²/2 through t = v/a. Beyond rest, travel stays fixed. A zero drag estimate uses linear motion. This assumes straight ground rolls. Impacts, bounces, strong slope and carpet changes can defeat it.
- Each output has an ID, last observation, current x/y and vx/vy, age, sample count, recent trail and four [seconds, x, y, radius] predictions. Radius combines estimated spatial scatter, velocity error times elapsed time and a 0.28·time² term in quadrature. It grows with missed time. It is a heuristic without calibrated probability coverage.
- A mature track can coast up to 400 ms without a hit. In c2a04f7 a gap over 180 ms restarts the velocity fit when the ball is seen again. Unknown velocities are omitted from the Inspector chart. Hidden, immature and over-0.5 m radius tracks are excluded from scoring.
- At each horizon, start with the closest available predicted center and include untaken centers within 0.55 m. Sum 1/(1 + 4·radius) over those balls and divide by 0.75 + straight-line range in meters. Show the best area and alternatives. This simple score doesn't check obstacles, robot dynamics, route length or pickup success.

## Frozen synthetic check at c2a04f7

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

## Adaptive motion update

I had a ball disappear from the map during a roll even though the camera caught it again almost immediately. I checked the timestamps. The live estimator was processing about 20 frames a second. The saved preview was closer to 10. One missed preview frame could leave a 200 ms hole, enough to make the original estimator throw away the velocity fit. That was one source of the errors. Another was treating camera calibration error like fresh random noise in every frame. That put too much weight on the default friction value.

The tracker now fits each ball separately. No neural weights, path planner or robot outputs changed.

1. The latest 220 ms (at least three hits) capture a launch or direction change. A consistent history can grow to 1.1 s. An implausible fit discards the older samples.
2. Start with the configured surface prior, normally 0.65 m/s². With at least five hits spanning 320 ms, fit velocity and estimate deceleration along that line. Remove the position and velocity terms from squared time before fitting curvature. Use the remaining along-track scatter, with a 4 mm noise floor, to estimate the uncertainty in deceleration. Keep the separate survey uncertainty in the reported position radius.
3. Enter rolling friction above 1.65 estimated standard errors and stay there above 0.85, with a minimum 0.06 m/s². A noisy early positive estimate can still use the prior for the first 550 ms. Strong evidence gets more weight than the surface prior. Weak slowing evidence uses constant velocity. Stop travel at zero speed. The Inspector shows the selected motion equation, including when friction still uses the prior.
4. A gap longer than 180 ms normally restarts the fit. An established track can bridge up to 230 ms when the preceding two intervals total at least 160 ms and the new center lands within 12 cm of the forecast. Hidden observations remain ineligible for pickup. Tracks expire after 400 ms.
5. The output adds a model field with acquiring, rest, velocity or friction. The cv field is still a simple short-window reference. It is different from the longer constant-velocity fit chosen by the adaptive model.

### Same recording, both estimators

I kept the original 302 preview frames (30.19 seconds) private and replayed their detector boxes with the original room survey. I ran commit c2a04f7 and the adaptive tracker at identical saved timestamps. The original live predictions saw intervening camera frames and are a separate experiment. The only use of the original live tracks in selecting this sample was to keep the prior moving-frame rule of at least three samples and speed at least 0.2 m/s. I checked future positions from the yellow outline with the same camera geometry. This is a development replay with overlapping windows and shared calibration error. It cannot establish absolute field accuracy.

| Lookahead | Old mean cm | Adaptive mean cm | Matched | New closer / tied / worse | Forecast coverage old → new |
|---|---:|---:|---:|---:|---:|
| 160 ms | 3.27 | 1.89 | 27 | 16 / 9 / 2 | 27 → 44 of 52 |
| 320 ms | 5.21 | 2.30 | 22 | 14 / 8 / 0 | 22 → 39 of 47 |
| 500 ms | 7.42 | 3.81 | 19 | 12 / 7 / 0 | 19 → 35 of 42 |
| 1 s | 17.83 | 12.32 | 19 | 12 / 6 / 1 | 19 → 28 of 35 |

Mean distance uses only frames on which both trackers had three or more samples and the later reference was available. At 500 ms, including all 35 adaptive forecasts gives 5.15 cm. The longer slow roll supplied most of the improvement. The real clip exercised friction, acquisition and rest. The velocity switch was checked separately with synthetic glides. The detector sometimes labeled the same ball as a robot too. The FUEL tracker consumes only individual FUEL boxes. This test says nothing about robot avoidance.

### Synthetic regression check

Rerun the benchmark above with seed 424242. For the old numbers use c2a04f7. With the same generated observations, the mean 500 ms error in cm changed as follows.

| Condition | Previous | Adaptive | Adaptive p95 |
|---|---:|---:|---:|
| Stationary | 1.47 | 0.99 | 2.91 |
| Slowing | 6.96 | 4.65 | 15.80 |
| Hidden for 240 ms | 8.34 | 5.69 | 19.16 |
| Glide | 6.88 | 3.64 | 14.66 |

The long linear fit still wins on pure glides at 2.41 cm. Its window grew along with the tracker. No claim of universal superiority. Validate the switch and association separately with fresh rolls, then with two balls, separate paths first and crossing paths second. Use independent video and manually assigned ball IDs for crossings.

## Signed acceleration and stopping point, offline experiment

The regular tracker already estimates slowing. Its constant-velocity fallback can overshoot a ball that starts braking, and holding the earlier drag constant can stop a prediction too soon if resistance eases. The [opt-in estimator](../frc_world_model/fuel_acceleration.py) lets me compare both forecasts on the same measurements. It leaves track association, the default estimator and the robot unchanged.

```python
from frc_world_model.fuel_acceleration import accelerated_record

# Use the same Track and timestamp after adding the current camera measurements.
baseline = track.record(t)
trial = accelerated_record(track, t, default_drag=0.65)
```

- Acceleration is signed along the direction of travel in m/s². A ball moving left can have positive acceleration when it speeds up. A missing estimate means the evidence is too weak. The forecast then keeps the existing motion model.
- At least six centers spanning 320 ms are needed. Fit curvature along the path, limit outliers and check the result against the recent velocity. Prefer the latest 550 ms only when its acceleration differs clearly from the longer estimate. The reported acceleration_sigma is a fit-noise estimate. It doesn't describe calibration bias or collision risk.
- If the ball slows less as it loses speed, a cubic residual estimates how quickly resistance changes. I reduce that term when the evidence is weak and keep at least a quarter of the current braking as constant resistance. The prediction stops at zero velocity. A push can continue for at most one more observed interval, capped at 50 ms. Then the forecast uses the configured surface drag.
- Read stop_time in seconds from the current frame and stop_xy in the same local meters as the track. Both are absent when the stop is unknown. A stop_prior flag marks stops based on assumed surface resistance after a push. A new impact can invalidate that forecast immediately.

Run `.venv/bin/python -m pytest -q tests/test_fuel_acceleration.py tests/test_fuel_motion.py`. The tests check signed acceleration, stopping without reversal, a short push, missed frames, direction changes, steady glides and speed-dependent resistance. Fresh footage is still needed before changing the live predictor.

## Separating the push from the roll

On the two-ball clip, a fit through the slow start and the fast part of a throw sometimes kept adding speed after the ball left the hand. At the start of a push the opposite happened. A straight fit through the slow samples could seriously underestimate the speed. I added [forecast_record](../frc_world_model/fuel_forecast.py) to compare a different way of handling that transition offline.

```python
from frc_world_model.fuel_acceleration import accelerated_record
from frc_world_model.fuel_forecast import forecast_record

# Same timestamp, track ID, observations and surface assumption.
current = accelerated_record(track, t, default_drag=0.65)
revised = forecast_record(track, t, default_drag=0.65)
```

Both read the existing Track after association. Neither changes its history. Inputs are time in seconds, centers in the stationary local frame, measurement uncertainty in meters and a surface resistance estimate in m/s². Outputs use the original record format. Each future entry is [seconds ahead, forward m, left m, radius m]. The radius comes from the tracker and has no calibrated probability guarantee. The optional phase explains why the revised forecast changed.

| Phase | Evidence at the last observation | Forecast |
|---|---|---|
| launch | At least four observations, a large speed increase and two forward steps | Update speed from the recent slope. Correct at most 50 ms of lag at up to 3 m/s². Roll from there. |
| short | Under 320 ms of history with a moving friction estimate | Reduce assumed resistance by up to 25% at lower speed and adjust speed for the time spanned by the fit. |
| release | At least seven observations over 320 ms. Speed rose, then the rate of increase dropped by over half across three sections of the track. | Use the recent speed after a push. For a velocity fit, require additional evidence of a slope change over a straight line before blending toward rolling. |
| absent | No supported change, including established braking and rest | Keep the signed acceleration result. |

For a velocity fit I regress a piecewise linear term against the remaining position error after removing the best line. The term changes slope at the first third of the samples. I compare its magnitude with the residual noise using a 4 mm minimum. The correction grows with evidence and a weak change retains the glide. These thresholds and the 70–80% surface weights for release are engineering estimates for this experiment. A surface estimate is flagged by stop_prior when a stop exists. A missing acceleration_sigma on a revised rolling forecast means the resistance came from a prior. No independent friction measurement was made.

The predictor integrates from the last observation through the hidden interval and then to each horizon. Speed bottoms out at zero. Repeated calls during an overlap cannot restart a push. Stops use the same time origin. The code preserves the original direction, so a bad angle can still put the prediction well off to the side.

### Synthetic check after freezing the change

```sh
.venv/bin/python -m pytest -q tests/test_fuel_forecast.py tests/test_forecast_benchmark.py
.venv/bin/python -m tools.benchmark_fuel_forecast --split test --clips 100
```

The development and test seeds differ. I ran the test seed after freezing this revision. Each case uses 100 simulated clips at 20 Hz, up to 3 ms timestamp jitter, 5–25 mm observation noise and random dropped frames. Opposing balls also disappear for two frames. Identities are provided. The test measures forecasting through missing observations and cannot establish whether a detector keeps identities during an overlap.

| One second ahead | Paired | Current error cm | Revised error cm | Current overshoot cm | Revised overshoot cm |
|---|---:|---:|---:|---:|---:|
| Constant resistance | 300 | 12.67 | 12.61 | 8.12 | 8.06 |
| Speed-dependent resistance | 300 | 14.11 | 14.12 | 3.54 | 3.57 |
| Glide | 300 | 10.62 | 10.95 | 0.96 | 0.92 |
| Stop | 300 | 3.79 | 3.83 | 2.85 | 2.88 |
| Push | 300 | 33.63 | 29.34 | 12.16 | 11.19 |
| Opposing rolls | 589 | 32.12 | 27.73 | 28.37 | 23.95 |

Eleven opposing-roll origins lacked a sufficiently recent track with three observations. Mean error is the Euclidean distance to the simulated center. Overshoot is the positive component of the error in the direction of travel, averaged over every scored pair. A short prediction contributes zero overshoot.

The main benefit was around release and through missing frames. Glides, variable resistance and final stops each got slightly worse in mean error. I kept this opt-in. The [recorded comparison and replay instructions](https://github.com/Antigro09/Custom-Vision/blob/main/docs/FUEL-FORECAST.md) cover the two-ball footage, individual losses and a real stopping point. A moving camera still needs time-aligned robot pose and a fresh validation run.

## Forecasting two balls that collide

A stationary ball used to have a stationary forecast until it actually moved. Now the offline tracker can predict a hit before the camera sees that first movement. The default tracker and deployed estimator still behave as before.

```python
from frc_world_model.fuel_contact import ContactTracker, Surface
from frc_world_model.fuel_motion import Hit

# calibration_runs contains separate free rolls, each a list of (seconds, Hit)
tracker = ContactTracker(default_drag=0.65, surface=Surface.fit(calibration_runs))
for t, detections in observations:
    hits = [Hit(x, y, sigma, i) for i, (x, y, sigma) in enumerate(detections)]
    rows = tracker.step(t, hits)
tracker.reset()  # before another recording
```

Feed individual ball centers in meters in a fixed frame (+x forward, +y left), with position uncertainty in meters and strictly increasing capture times in seconds. Send an empty list for a missed frame. Each row includes the track ID, observed box index (None during a miss), current position and velocity, signed acceleration along travel, and forecasts at 160, 320, 500 and 1000 ms. A contact adds `[seconds_until_hit, other_id, own_x_at_hit, own_y_at_hit, outgoing_vx, outgoing_vy]`. A predicted velocity jump is separate from rolling acceleration.

1. **Estimate drag.** Fit the loss of speed against midpoint speed on at least three clean rolls with different speeds. The room fit was approximately 0.142 + 0.199 × speed in m/s². The estimator integrates that resistance until rest, with no reversal. Strong measured braking and pushes retain the earlier fit. Omit the surface for a different floor until it has its own calibration.
2. **Check for contact.** Find the earliest approach within 250 ms for each eligible pair. Require three samples per ball, a recent observation and a closing speed of at least 0.2 m/s along the line between centers. The model assumes 15 cm center separation at contact, equal mass and restitution 0.45. It transfers velocity along the contact normal and keeps tangential motion. These are approximations.
3. **Handle overlap.** Commit only within 75 ms. Use outgoing motion to associate returning detections for up to 220 ms, ending after two direct observations. A missed detection never adds a sample. A track can still expire or switch identity.
4. **Recover velocity.** For up to 350 ms, combine the outgoing estimate with a fit to the latest two to five post-contact observations. Weight the observations more as their time span grows. Two consistent changes can also trigger a new direction estimate when the approach was hidden.

This covers one near-term hit per ball. Spin, wall bounces and chains of impacts remain unmodeled. Pair screening is quadratic in the number of eligible balls. The radius is a heuristic, not a calibrated confidence interval. Recheck crowded scenes, timing on the Jetson and robot pose compensation before live use.

Run `python -m pytest -q tests/test_fuel_contact.py` for synthetic head-on and glancing impacts, drag, crossing passes, missing frames, track identity and reset behavior. The [recorded comparisons](https://github.com/Antigro09/Custom-Vision/blob/main/docs/FUEL-CONTACT.md) include the losses and how to reproduce the Inspector views.
