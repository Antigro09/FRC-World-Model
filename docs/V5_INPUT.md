# Feeding measured observations into the V5 replay

I wanted the same decision code that picked between piles in the demo to see only what the camera measured. A front-facing camera doesn't see the entire field. A missing depth return is a reason to hold, and a robot's visible face is only an estimate of where its body starts.

This [adapter](../frc_world_model/v5_observations.py) reads local files or Python dictionaries. It has no NetworkTables connection and sends no drive commands. The [Java reader](https://github.com/Antigro09/1086-On-The-Fly-A-Star/blob/main/tools/live-sim/V5Frame.java) consumes one line per synchronized camera frame.

## Run it on the laptop

From FRC-World-Model use a Python environment with NumPy and jsonschema.

```sh
mkdir -p build
.venv/bin/python -m frc_world_model.v5_observations --example > build/v5-example.jsonl
.venv/bin/python -m frc_world_model.v5_observations --binding 1086 --simulation \
  < build/v5-example.jsonl > build/v5-measurements.txt
head -3 build/v5-measurements.txt
```

The example generates five FUEL balls in two clusters and a crossing opponent. The recorded viewpoint stays fixed. The first line is HOLD for session adoption, the next line has RB released, then 12 frames have RB held. Frames are 40 ms apart and the simulated camera delay is 30 ms. The fixture binding 1086 is arbitrary and valid only in this example. For an actual synchronized log, omit `--simulation` and pass the measured pickup binding from the commissioned profile. This value changes when the engine, geometry or relevant settings change.

For custom desktop cases use the same two steps in Python.

```python
from frc_world_model.v5_observations import Adapter, fixture

reader = Adapter(1086, simulation=True)
for seq in range(20):
    record = fixture(
        seq, 1_000_000 + seq * 40_000, (1.6, 3.5, 0), (0, 0, 0),
        balls=[(1, 2, .20), (2, 2, .45), (3, 3.7, -1.1)],
        faces=[(8, 3, -1.2 + .08 * seq, .4)], blocks=[],
        rb=seq >= 2, age_us=30_000,
    )
    print(reader.line(record))
```

`fixture` takes the latest field pose, measured body velocity and synthetic camera-relative observations already expressed in robot axes at capture. A ball is (ID, forward, left), a face adds a radius, and a depth block is (forward, left, radius). The fixture uses approximate constant velocity over the short delay for pose history. It exercises the data format without image inference.

## Inputs from a synchronized log

Each line is a JSON object. Supply a fresh pair for each unique capture. Never turn a 30 FPS stream into 50 measurements per second by repeating a frame. A live control loop would need its own watchdog, independent disable, manual override and checks on proposal age.

| Key | Meaning |
| --- | --- |
| result | Parsed schema 2 JSON from `/CustomVision/jetson-objects/intake_objects/result` |
| pickup_v1 | Double array from the same pipeline and publication. Carries metric targets, the independent depth guard and raised surfaces. |
| connection_epoch | Positive integer incremented on reconnect |
| now_us | Decision cutoff on the same NT server clock as `capture_server_us`, in microseconds |
| drive | 1–16 ordered `/WorldModel/DriveV1` rows covering capture and extending to the current measurement. Use the same pose origin, estimator revision and drive epoch throughout. |
| enabled, rb, manual | Boolean flags at cutoff. Manual means a driver override. |

The 17 DriveV1 fields are sequence, accepted request time, odometry time, reset ID, correction ID, gyro valid, simulated, x, y, heading, measured body vx, vy, omega, requested body vx, vy, omega and desaturation. Use SI units and the practice rectangle with x in 0–16.541 m and y in 0–8.0692 m. Align odometry to that frame first. A zero-at-boot pose by itself does not establish a surveyed field position.

[Custom Vision OAK setup](https://github.com/Antigro09/Custom-Vision/blob/main/docs/OAK-D-S2.md) covers mount measurement and depth checks. The initial camera-only profile cannot create metric observations. The current DriveV1 producer logs accepted drive requests, so it can have gaps at rest. Real startup needs continuous, time-aligned pose measurements even while stopped. Preserve controls at the same clock cutoff as well. Existing webcam videos cannot supply the missing OAK depth, identity or coverage.

## How the join works

1. Validate the complete JSON through the pinned Custom Vision decoder. Check that boot, packet sequence, capture timestamp, uncertainty, binding, mode and dimensions match the typed array. Compare rounded per-box and per-target values. Require on-device OAK depth, up to 8 ms pairing skew, verified timestamp correction within 10 ms, and a clear independent depth guard. Blocked or unknown returns HOLD.
2. Reject missing brackets, stale odometry, missing gyro, future images and exposure age plus uncertainty over 100 ms. Use the server capture time directly. The publisher already applied the exposure correction. Interpolate yaw on the shorter arc, then rotate and translate each measured point using that pose. Report the newest measured pose and field velocity separately.
3. Pass only individually measured OAK FUEL centers with at least three observations, confidence at least 0.50, positive forward distance, height from −0.04 to 0.19 m and position uncertainty at most 0.15 m. Image-only groups receive no invented coordinates. A valid scene can have zero eligible balls.
4. Require a fresh robot face with confidence at least 0.50 and a unique matching depth region. An unmeasured, ambiguous or temporally recovered robot causes HOLD. Keep every other raised region as an obstacle. This prevents double-counting the same opponent as a stationary block.
5. Fence previous sessions, stale sequences and camera restarts. After a fault, two advancing valid observations are needed for readoption. On HOLD discard the prior proposal. With the Python API inspect `reader.reason` for details.

The numeric record starts with version 5, session ID, packet sequence, capture and decision timestamps, enabled/RB/manual flags, x, y, yaw, field vx, field vy and angular speed, then the interpolated capture x, y and yaw. Three counted lists follow in order. They contain balls (ID, x, y), opponent faces (ID, x, y, radius) and depth obstacles (x, y, radius). All positions are now in the same field frame. A clear guard covers only the measured front corridor. It does not guarantee space for a detour.

## Verification

```sh
.venv/bin/python -m pytest -q tests/test_v5_observations.py
../Custom-Vision/.venv/bin/python -m pytest -q tests/test_v5_observations.py
```

The second environment runs the optional cross-repository check with OpenCV. Synthetic aligned depth goes through Custom Vision's OAK projection, JSON serializer and compact pickup encoder. A 2 m return projected to (3.15, 2.25) m in the field, matching the analytical projection. Other tests cover angle wrap, loss, malformed frames, held controls, a dense FUEL scene and mismatched publications. No physical camera, live timing or braking was tested.

## Close the loop

Run `bash scripts/v5-offline.sh` in the sibling FRC-Swerve-Kitbot checkout. It stages the Kitbot test classpath, checks the V5 planner and runs [the paired loop](../tools/v5_loop.py). The [replay guide and results](https://github.com/Antigro09/FRC-Swerve-Kitbot/blob/main/docs/V5.md) cover the six scenes. After staging, run a single scene from this repository with a fresh output directory.

```sh
.venv/bin/python -m tools.v5_loop "$(mktemp -d)" --scenario crossing --check
```

The worker gets three image observations per five controller ticks. A scheduled odometry-only line starts with BETWEEN and follows the version 5 layout. It preserves the previous exposure, identity and capture pose, advances decision time by 20 ms, supplies current controls and field velocity, and ends with three zero counts. This step can run feedback and clearance checks once. It cannot confirm a new contact, update the vision tracks, or replace a missing or invalid exposure. The Kitbot independently verifies the identity and expiry and retains driver priority.
