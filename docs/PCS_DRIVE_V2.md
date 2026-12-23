# PCS drive fine-tune · December 22, 2026

We got a useful real drive session. On the last run, the new model predicted the robot’s position 160 ms ahead with **5.87 mm mean error while moving**. The previous learned head averaged 18.76 mm and constant velocity averaged 22.50 mm. The reference is wheel and gyro odometry. If the wheels slipped or the carpet moved, odometry could be wrong too.

I’d keep the new prediction visible alongside constant velocity in offline review. One practice day, one sustained interruption and zero usable camera frames leave a lot to check before using predictions to guide a robot.

## What the robot recorded

Both completed PCS WPILOGs were copied read-only and matched the controller’s SHA-256 checksums. The first recorded an E-stop almost immediately and had one DriveV1 row. The second recorded seven enables. The first of those accepted no commands. The six substantial runs gave us 755.14 s of driving sessions and roughly 470 s translating at or above 0.1 m/s. Peak odometry speed was 3.52 m/s. The accumulated odometry path length was about 429 m, with no independent distance check.

| Enable in second log | Seconds | Accepted rows | Ready histories | Strict examples | Training examples |
|---|---:|---:|---:|---:|---:|
| 2 | 142.70 | 7,135 | 710 | 193 | 710 |
| 3 | 42.14 | 2,107 | 175 | 25 | 175 |
| 4 | 67.08 | 3,354 | 310 | 62 | 310 |
| 5 | 44.96 | 2,248 | 175 | 16 | 171 |
| 6 | 62.04 | 3,102 | 259 | 44 | 255 |
| 7, test only | 396.22 | 19,811 | 1,880 | 400 | 0 |
| **Total** | **755.14** | **37,757** | **3,509** | **740** | **1,621** |

The full archive contains 37,758 accepted samples. The strict and training columns overlap. A history has 16 observations and the target is the next eight positions. One bad timestamp can spoil multiple overlapping histories. We counted 3,354 stale samples across both recordings and 28 steps outside the command cadence tolerance within the six drives. The offline replay reproduced the roboRIO’s exact count of 3,509 ready histories. This calculation excludes live network delay.

The original replay rules yielded 740 strict examples, 520 moving, and 117 when taking the earliest non-overlapping 24-row blocks per run. Most windows overlap. Six enables on the same floor still represent one practice session.

The Pi and Jetson published status packets in both files. Zero packets carried a positive frame ID or reported a connected camera. There is no image supervision here for objects, stereo depth, AprilTags or other robots.

## What changed

~~~text
DriveV1 × 16 (300 ms of history)
  ├─ pose, velocity, turn rate → constant body twist in field coordinates
  ├─ states and commands → frozen simulation GRUs → hold-request forecast
  └─ recent command changes and turning
                 ↓
     9 vector features × 8 horizons
                 ↓
     72 tuned coefficients, shared across X and Y
                 ↓
     8 candidate field XY positions, every 20 ms through 160 ms
~~~

We started with the [previous head](DRIVE_TRANSFER.md). Its four terms capture the frozen model’s deviation from constant velocity, travel, the requested/measured velocity gap and recent velocity change. The five added terms describe how the request changed over the last one, two earlier and three earlier ticks, the transverse component during a turn, and whether the newest change approached the PCS acceleration limit. The ramp term uses the fourth power of the clipped fraction of 0.08 m/s per nominal tick. That scale comes from the PCS controller’s 4 m/s² limit.

The recurrent weights, normalization, stop candidate and original hold-request forecast are unchanged. The output layer starts at the v1 coefficients with zeros on the new terms. We used 24 iterations of robust least squares, a Huber transition at 0.03 m/s and a 0.03 ridge penalty toward that starting point. We fit all eight horizons directly. The method uses only the state and commands already known at the prediction cutoff. Targets follow what the driver actually did next. This does not test what would have happened under a different control action.

**Training.** All inputs pass the original History checks, including a real gyro, a 10 ms odometry age limit, consecutive sequence numbers, a consistent estimator epoch, 20 ± 4 ms command steps and a 300 ± 4 ms history. For labels only, we interpolate measured XY at the exact eight future capture times. We require a right bracket, monotonic capture times, at most 32 ms between captures, age of at most one command period, and no sequence gap, reset, pose correction or gyro change through the bracket. No extrapolation. This recovered 1,621 training windows, 969 moving and 228 non-overlapping when including the ninth possible bracket row.

**Development.** Run 7 was reserved before comparing errors. Runs 2–6 were used to compare readouts, command histories, turn and ramp terms, regularization and label timing. Each validation fold withheld one whole enable. On 221 moving validation windows the same nine-feature head trained on strict examples alone averaged 7.39 mm versus 6.76 mm with timestamped training labels. The strict-only version had a lower worst moving error, 27.13 vs 34.75 mm. These folds informed design choices.

**Test.** The frozen fit was checked against the untouched final enable. The main test reuses the [original strict evaluator](../tools/replay_drive_transfer.py). It requires every history through the eighth future row to be eligible, a ±4 ms grid and a capture span within 4 ms of 160 ms. The median observed span was 157.86 ms. No interpolation enters the main score. The prior head and the new head are compared before selection. The actual selector still returns constant velocity.

## What changed on the held-out drive

All values are errors in millimeters. Smaller is better. The first four numeric error columns are means.

| Subset | Count | Original GRU | Constant velocity | Previous head | New head | New median | New p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 400 | 38.09 | 17.61 | 15.04 | 4.74 | 2.79 | 15.91 |
| Moving | 299 | 46.35 | 22.50 | 18.76 | 5.87 | 3.69 | 18.94 |
| Moving, no overlap | 54 | 47.62 | 25.48 | 20.91 | 5.74 | 3.92 | 18.95 |
| Below 0.1 m/s | 101 | 13.65 | 3.11 | 4.02 | 1.38 | 1.00 | 3.86 |
| At least 1 m/s | 79 | 65.27 | 32.53 | 33.63 | 8.52 | 6.56 | 20.87 |
| Turning | 137 | 31.53 | 3.87 | 7.81 | 2.44 | 2.09 | 4.88 |
| Increasing request | 78 | 52.24 | 38.23 | 36.19 | 10.45 | 8.74 | 21.69 |
| Decreasing request | 53 | 45.61 | 50.62 | 25.48 | 6.38 | 5.37 | 12.71 |

Moving means at least 0.1 m/s at cutoff. Turning means at least 1 rad/s in either direction. Increasing and decreasing describe an absolute change of at least 0.05 m/s in requested speed over the preceding three ticks. Groups can overlap. The non-overlapping moving subset first selects disjoint histories plus labels, then filters on speed.

The new head beat constant velocity on 305 of 400 strict test windows and on 250 of 299 moving windows. It lost 95 comparisons overall. The biggest strict miss was 32.28 mm. The new head also trailed v1 on average at 20, 60 and 80 ms across all 400 windows. It did better at 40 ms and from 100 through 160 ms. On an extra check of the 17 disjoint windows in the older low-speed archive, constant velocity still won on mean error, 7.69 vs 8.90 mm. Those older recordings helped train v1 and are a regression check only.

## The interruption matters

A second check used interpolated future labels at exactly 160 ms on the held-out run. It yielded 1,876 windows, including 1,345 moving. The moving mean was 6.80 mm vs 19.03 mm for v1 and 22.49 mm for constant velocity. This check overlaps the main test. It also exposed a failure outside the strict set.

At about 141.82 s into run 7, requested translation reached 4 m/s while odometry read 0.035 m/s. Five predictions close together missed by more than 60 mm. The worst missed by **219.30 mm** vs **6.05 mm** for constant velocity. The robot briefly reported essentially no motion, then speed resumed and voltage dipped to 7.26 V at 142.10 s. The dip followed the slowdown. Keep that entire event in the data.

The robot recorded no E-stop on this enable. The 45 cycles from 141.45 to 142.35 s all accepted commands. Four status snapshots showed the Driver Station attached. That cannot establish whether packets were delayed, a controller stopped applying outputs, or something physical happened. The short first recording separately showed an E-stop flag 19.923 ms after the logged enable. The first enable of the second file showed a drive rejection, loop gap and PCS lockout with no E-stop flag. These events need separate diagnoses. Compare them against the Windows [Driver Station logs and events](https://docs.wpilib.org/en/stable/docs/software/driverstation/driver-station-log-viewer.html).

For the next practice, keep an entire different day for testing. Record motor output, current, controller faults and reset flags alongside Driver Station packet statistics. Include marked-distance starts and stops so we can check odometry against a tape measure. Resolve the drive interruption before another high-speed test. Evaluate command/measurement disagreement on the new session before considering any automatic use of learned motion.

## Reproduce offline

Use the private data directory and original model package. The tested Mac used Python 3.12, NumPy 2.2.6, robotpy-wpiutil 2024.3.2.1 and ONNX Runtime 1.23.2. The shorter file contributes diagnostics only. Replace PRIMARY.wpilog and SHORT.wpilog with the actual filenames in the commands below.

~~~sh
cd /path/to/FRC-World-Model
. .venv/bin/activate
logs=/path/to/1086-PCS-20261222/raw
package=/path/to/frozen/model
python -m tools.finetune_pcs fit "$logs/PRIMARY.wpilog" \
  --holdout-run 7 --package "$package" --out build/pcs
python -m tools.finetune_pcs score "$logs/PRIMARY.wpilog" \
  --diagnostic "$logs/SHORT.wpilog" --holdout-run 7 \
  --package "$package" --out build/pcs --review
python -m pytest -q
~~~

The fit receipt binds the recording, split, model package, prior and new head by checksum. Scoring verifies that receipt. The local HTML replay works offline. In the derived AdvantageScope WPILOG, plot /PCS/Requested_mps with /PCS/Measured_mps and put /PCS/Battery_V on a second axis. The four /PCS/Error160ms_mm series are sparse. Use /PCS/StrictWindow to tell which timestamps have a real score. The derived log is aligned to the run start. Keep the full originals for robot diagnostics.

The [aggregate report](evidence/pcs-drive-v2.json) and [72-coefficient head](../exports/drive-transfer-v2.json) are shareable. Raw recordings and derived replays stay local. With the updated read-only runtime, the optional --motion-review flag loads that JSON and adds pcs_candidate_xy.field_m. Both original model candidates stay available. The selected continued_motion_xy remains constant velocity because there is just one eligible PCS file. This build rejects changing the v2 allow flags to true. The new head has not been installed or timed on the Jetson. Nothing here changes the drive program, boot settings or actuators.
