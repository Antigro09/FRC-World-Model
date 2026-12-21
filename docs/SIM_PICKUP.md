# Predicting what the intake actually gets

The first thing I wanted to check was whether seeing four balls in a cluster means we get four. On the first approach in seed 1086 the selector counted four, the forecast was 2.99, and the simulated intake got three. The fourth ball stayed on the map.

The [desktop rollout selector](https://github.com/Antigro09/1086-On-The-Fly-A-Star/blob/main/tools/live-sim/MODEL.md) now uses these probabilities to rank first routes and project a follow-up. The original selector remains the comparison baseline. Physical robot code never loads these simulation weights. This is a small action-conditioned model for **one approach**. The existing GRU drive model is separate.

## Reproduce

From the extracted [LiveSim](https://github.com/Antigro09/1086-On-The-Fly-A-Star/tree/main/tools/live-sim) folder, choose new file names for each run.

```sh
./Start-Mac.command --batch 2000 600 rollouts.csv > runs.csv
```

Windows uses `Start-Windows.bat --batch 2000 600 rollouts.csv > runs.csv`. The batch uses synthetic scenes and does not start NetworkTables. In this repo with the Python 3.12 training dependencies installed, run

```sh
.venv/bin/python -m frc_world_model.sim_pickup /path/to/rollouts.csv artifacts/my-new-run
```

This writes metrics.json and pickup-v1.txt. To evaluate new weights in the desktop UI, replace tools/live-sim/pickup-v1.txt in the planner checkout and rebuild the desktop package. Keep physical datasets and this synthetic export separate.

## What goes into the model

Each row represents one remaining ball when an approach is chosen. The planned robot pose is sampled every 40 ms plus the endpoint. Rotate the ball into the robot frame at each sample and measure its distance from a point 0.47 m ahead of the robot center.

| CSV columns | Meaning |
| --- | --- |
| seed, plan, ball | Stable example key. All approaches on the same layout stay together. |
| anchor, patch, delay, duration | Target ID, geometric patch size, planned wait and drive time in seconds. Metadata only. |
| near, lateral, forward | Minimum distance, absolute lateral offset and signed longitudinal offset at the closest sample in meters. |
| speed, turn, end | Speed in m/s and absolute angular speed in rad/s at that sample, then distance at the endpoint in meters. |
| picked | 1 if the ball was removed by the executed intake sweep by the end of that approach, 0 otherwise. |

A shared 6 → 12 tanh → 1 network uses the six geometry and motion features. Sigmoid gives a pickup probability per ball. The sum estimates the count and each complement estimates whether that ball remains. Training uses binary cross-entropy and Adam. Validation loss selects the checkpoint. The label comes from the executed follower, with 20 ms steps subdivided for contact checks. Interrupted approaches are excluded. Always check runs.csv for incomplete episodes.

## First desktop run

Seeds 2000–2419 trained the model, 2420–2509 selected the epoch, and 2510–2599 were held out. See [run metrics and input digest](sim-pickup-v1.json). Mean absolute count error on 733 held-out approaches was 0.559 for the selector's patch count, 0.146 for a rectangular test at the nearest planned sample, and 0.033 for this model. The patch count estimates local opportunity and may omit balls intercepted along the route. These comparisons measure prediction, not the effect of changing the selector.

These layouts share a generator, intake geometry, scripted traffic and idealized follower. They don't measure actual ball bounce, camera error, jams or robot motion. The separate desktop comparison evaluated whole runs on 200 additional layouts. Physical validation still requires real intake events paired with tracks, pose, timestamps and planned actions. The bare swerve base can't provide confirmed pickup labels.

See [the noisy tracking and intake experiment](STRESS_PICKUP.md) for the v2 training procedure, input comparison and research notes.
