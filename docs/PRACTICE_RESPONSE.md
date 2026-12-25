# What I learned from the bare swerve base

The first RB controller made the base finish turning before it drove. In the last recording the ball started about 1.57 m forward and 27 cm left. The controller spent 3.42 seconds aiming, waited 0.10 seconds to settle and drove for 2.62 seconds. An invalid camera measurement stopped the approach. There was no drive video from that run, so I can't tell which pixels caused the rejection.

The Jetson had the simulation-trained drive ensemble running in shadow mode. Its output didn't control RB. The V5 demo also had a simulated intake, traffic, game-piece memory and multi-step target selection. The physical base has no intake. A stop near a ball is a poor label for whether an intake would have captured it.

## What changed

I fit a separate short-horizon world model for this base. The original neural weights stay frozen. The model predicts what the robot will do with a candidate command, including the delay and low-speed loss I measured on the floor. I export the six fitted values to Java so the roboRIO can score actions even when the Jetson lacks a clean 16-sample input history. The Jetson still supplies the ball observations. A missing observation still stops the approach.

The implementation lives in [practice_dynamics.py](../frc_world_model/practice_dynamics.py). The generated parameters and evaluation metrics are in [practice-response-v1.json](../exports/practice-response-v1.json).

- State is local x, y, heading, body vx, vy and angular speed. Action is body vx, vy and angular speed. Units are SI.
- For translation, subtract a fitted speed loss from the magnitude, floor it at zero, preserve direction and multiply by the fitted gain. Apply the same calculation separately to signed angular speed. Move a fitted fraction of the way from measured velocity to that equilibrium every 20 ms.
- Integrate average velocities at midpoint heading for eight steps. The output is a sequence of predicted poses through 160 ms.
- Fit each response and drag on a grid, solve for bounded gain, and choose the lowest smooth absolute velocity loss over those eight steps. The translational response reached the bottom of the search grid. Future data should test longer response times.
- At runtime the [Kitbot controller](https://github.com/Antigro09/FRC-Swerve-Kitbot/blob/main/docs/MONO-TRIAL.md) runs A* on two 80 ms action intervals with up to nine distinct speed and turn combinations each. It scores the predicted route progress, angle and space left. Each interval holds one possible command for four steps. The log evaluation below holds a single command over all eight steps to avoid using future driver inputs. Only its first interval can execute. The controller updates from measured velocity on the next tick.

## December 24 evening data, dated December 25 UTC

I used the earlier 11 WPILOGs for fitting and kept the last recording, ending in 031749, separate. Several files contained no driving. Of 4,917 enabled DriveV1 rows, 2,652 earlier and 1,778 final rows passed input checks. I excluded invalid gyro readings, simulation rows and stale odometry. Windows break at disable, E-stop, estimator change, lost sequence or timing gap. Each window must stay within 4 ms of the 20 ms grid and its final measured interval must be within 4 ms of the requested horizon. This produced 255 overlapping training windows and 231 evaluation windows. They are correlated observations from one evening.

Training uses the logged sequence of actions. Evaluation freezes the current request at the prediction cutoff. The table gives mean endpoint error against wheel and gyro odometry. No external position reference was available.

| Same evaluation windows | Count | Constant body velocity | Fitted model | Frozen ensemble |
| --- | ---: | ---: | ---: | ---: |
| 160 ms, all | 231 | 1.164 mm / 0.0499° | 0.915 mm / 0.0419° | — |
| 160 ms, unchanged request | 111 | 0.273 mm / 0.0353° | 0.179 mm / 0.0304° | — |
| 160 ms, full ensemble history | 17 | 0.551 mm / 0.0427° | 0.487 mm / 0.0336° | 11.421 mm / 0.0925° |
| 80 ms, moving and turning | 14 | 0.696 mm / 0.0842° | 0.700 mm / 0.0325° | — |

Only 17 windows had the additional 16 valid history rows the ensemble requires. The combined slice requires a request over 0.04 m/s and 0.03 rad/s at cutoff. Zero such windows passed the full 160 ms timing test. In the shorter slice yaw improved while XY worsened by 0.004 mm. This is weak evidence for simultaneous motion. The model assumes independent translation and rotation and the current fit can't establish accuracy on another floor, at competition speed or with an intake.

## Reproduce offline

Use a Python environment with NumPy, robotpy-wpiutil and ONNX Runtime. Use the original evaluated ONNX package with its checksums, reference data and normalization. The model SHA-256 is in the report. Keep the private files in an ignored local folder. From FRC-World-Model, with the original 12 logs in the folder named by LOGS, run the following.

```sh
PYTHONPATH=. python tools/fit_practice.py \
  --train "$LOGS"/FRC_20261225_0[12]*.wpilog "$LOGS"/FRC_20261225_031[03]*.wpilog \
  --test "$LOGS"/FRC_20261225_031749.wpilog --package build/retest \
  --out build/practice-response.json --java build/PracticeWeights.java
diff -u ../FRC-Swerve-Kitbot/src/main/java/frc/robot/kitbot/PracticeWeights.java build/PracticeWeights.java
python -m pytest -q tests/test_practice_dynamics.py
```

Keep any later recording as a fresh evaluation set before changing the fit. Compare both turn directions and record which surface and battery were used. The [recording guide](https://github.com/Antigro09/Custom-Vision/blob/main/docs/DRIVEWAY.md#automatic-teleop-video) describes how to match what the camera saw with actual drive requests.
