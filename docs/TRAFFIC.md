# Where is that robot going?

We’re comparing the paths we already have. If another robot is about to cross our pickup route, we’d rather take an open strafe. If there’s no other route, hold. Swerve makes one detail important. The bumper can point straight at us while the robot moves sideways. We estimate **travel direction**. Chassis yaw stays unknown.

## Try it on a laptop

Run from the world model repo with the test environment. Open the file printed by the second command. It works offline.

```sh
.venv/bin/python -m tools.traffic_replay
.venv/bin/python -m tools.traffic_view
.venv/bin/python -m pytest -q tests/test_traffic.py
```

The replay passes a synthetic two-opponent stream through the pinned Custom Vision schema, inbox and pose lookup. Both scenarios end at the same measured locations. Robot 7 moves at 3.5 m/s with 2 m/s² of acceleration along its travel direction. Robot 21 passes farther away. The fixture supplies valid candidate commands over 200 ms. The rollouts assume instantaneous velocity tracking. Real traction, reaction time and braking can change which routes are feasible.

| Case | Original choice | With opponent forecasts |
| --- | --- | --- |
| Approaching, side route available | Straight pickup | Strafe right. Straight margin −0.35 m, side margin +0.18 m |
| Approaching, no side route | Straight pickup | Hold |
| Departing | Straight pickup | Continue pickup. Margin +0.52 m |

These are margins after padding. They do not certify a route or guarantee that a stopped robot avoids contact. The strafe is an existing candidate in the fixture. The predictor doesn't invent a turn around an obstacle. A real planner needs to supply feasible alternatives.

## What goes over the wire

```mermaid
flowchart TD
    L[Jetson left image] --> D[One shared FUEL and robot detector]
    D --> T[2D robot boxes and per-camera IDs]
    L --> S[Calibrated stereo]
    R[Right image from same capture] --> S
    S --> G[Independent obstacle guard]
    S --> M[Unique matching measured face]
    T --> M
    M --> P[Coherent NT4 result]
    P --> I[Mapped capture timestamp and validated frame]
    O[Robot odometry history and optional tag corrections] --> X[Field transform at capture]
    I --> X
    X --> H[Recent field observations per ID]
    H --> F[Velocity, acceleration, travel direction and growing bounds]
    C[Eligible timed candidate paths] --> A[Swept clearance test]
    F --> A
    A --> E[Shadow trace with vetoes and alternate choice]
```

The [detector report](../../Custom-Vision/docs/OCCLUSION.md) covers the producer. With a calibrated metric stereo pipeline and temporal tracking, a robot detection can carry `robot_track_id`, `temporal_recovery` and `robot_observation`. The last field contains `source=stereo_face_v1`, `frame=robot_relative_at_capture_wpilib_nwu`, `face_xy_m=[forward,left]` and `radius_m`. This is the measured visible surface. Robot centers and orientation are unknown. Cluster and pickup topics stay separate. We never use pixel displacement alone as field velocity.

The existing independent [NT4 consumer](INTEGRATION_SHADOW.md) needs a verified server-to-robot clock mapping. Use the actual pipeline name, camera geometry and measured exposure correction. The trace needs correction uncertainty at most 10 ms. Unverified time, stale captures, a missing or invalid pose bracket, a track jump, invalid packets and connection loss can make the comparison unavailable. The source, robot epoch, configuration, camera boot and connection bound the history. A producer reset needs advancing packets again. A weak or ambiguous robot gets no fresh range. We retain other observed tracks, flag incomplete coverage and withhold the recommendation.

For an existing consumer, include the object source in its inbox and subscription. Opt in when building the runtime. The default behavior is unchanged.

```python
from frc_world_model.vision_inbox import VisionSource
from frc_world_model.shadow_runtime import ShadowRuntime

source = VisionSource("/CustomVision", "front_objects", "object")
runtime = ShadowRuntime(policy, authority=authority, now_us=robot_clock,
                        inbox=inbox, subscription=subscription, traffic_source=source)
reply = runtime.evaluate(payload)
traffic = runtime.latest_trace().get("traffic")
```

Use one source per comparison. Feed the same source to the inbox and adapter. The existing reply stays authoritative for the comparison baseline. The new advisory output lives only in the local trace. There is no motor, NetworkTables output, live planner change or actuator authority. The fixed-clock example server doesn't start a hardware subscription. This is a deterministic world-model extension. We did not retrain a neural dynamics model.

## What we estimate

We interpolate XY and wrapped yaw at the mapped capture time. Transform each relative face into field coordinates by rotating it by that yaw and adding the robot’s field position. Shared motion is removed before fitting. Each track keeps up to 32 observations within 400 ms. The service samples the latest accepted camera frame per evaluation. Repeated reads never add observations. A track can survive a missing measurement for up to 150 ms while valid packets continue. Empty packets invalidate the inbox. Never treat missing observations as proof of free space.

Velocity needs three samples spanning 60 ms. A quadratic fit needs seven spanning 240 ms. The fit reduces the acceleration estimate when residual noise explains the apparent curvature. An unknown derivative stays null. Below 0.2 m/s the travel angle is also null. Angles are radians measured counterclockwise from field +X. The acceleration term runs for at most 350 ms before continuing at constant speed. A speed limit of 7 m/s and acceleration limit of 9 m/s² are experimental assumptions. Forecasts extend one second for inspection.

For each candidate interval we compute closest approach along the relative segment. We include both radii, ego uncertainty, clearance, a 0.55 m allowance behind the visible face, increasing prediction error and curvature padding. These heuristics are uncalibrated. Existing vetoes stay in effect. HOLD remains available if eligible. Neither hidden robots nor other cameras are reconstructed.

## Noise and missing observations

[Reproducible synthetic results](evidence/traffic-synthetic.json) use seed 8627 after tuning on 1086. We simulated 1,000 independent 400 ms windows per case at 30 Hz with 3 cm independent coordinate noise and 20% random loss of previous samples. Every window has a final observation. The target is 200 ms later. This isolates motion fitting under perfect identity and ego pose. It doesn't measure stereo accuracy or multi-robot identity swaps.

| Motion | Hold last measurement, median | Forecast median | Forecast p95 |
| --- | ---: | ---: | ---: |
| Stationary | 3.5 cm | 3.7 cm | 15.4 cm |
| 2 m/s strafe | 40.0 cm | 5.8 cm | 18.7 cm |
| Accelerating | 46.1 cm | 12.9 cm | 24.2 cm |
| Braking | 14.3 cm | 13.1 cm | 24.1 cm |

Holding the last observation works slightly better for stationary robots. Braking still offers little margin. The camera face can shift as a robot turns or gets occluded. Before allowing path changes, measure errors during ego rotation, check ID swaps when two robots cross, record time-to-stop on carpet, replay measured latency and compare the vetoes with a spotter’s independent observations.

```sh
.venv/bin/python -c 'from tools.traffic_stress import stress; print(stress(n=1000, seed=8627))'
```
