# Two futures on the Jetson

The question I wanted to answer was whether the robot could keep looking for FUEL while checking where its own drive command would take it. V8 runs the camera. A separate process runs our frozen motion model. The dashboard draws what the model predicts if we keep the last request or request zero. A zero request still lets the chassis coast in the prediction.

The model learned from simulated drive logs. Both paths are estimates. The real driver and the roboRIO stay in control. Target ranking, A* and the drivetrain never wait for this service. It cannot publish a motor command or select an autonomous routine.

## OAK-D S2 fixed focus

The [OAK configuration and device checks](https://github.com/Antigro09/Custom-Vision/blob/main/docs/OAK-D-S2.md) use the same `/CustomVision/jetson-objects/intake_objects/result` topic. This service validates the pinned schema in `frc_world_model/_contracts/custom-vision-schema2`. Keep it and the digest in `vision_inbox.py` together. The Jetson packaging script copies both. Restart the service after changing the contract because the validator is cached.

The receiver accepts the `oak_aligned_depth` method only with positive optical depth and uncertainty at the box center. A disparity field is invalid for that method. Camera-only surface coordinates are diagnostic. The traffic tracker still needs a current uniquely matched robot face, capture-time drive pose and verified timing. The byte limit applies to the complete message. No fixed FUEL count is required and a multi-ball box cannot become a single metric target.

For an offline check, run `PYTHONPATH=.:../FRC-World-Model .venv/bin/python -m scripts.check_oak_bridge` from the Custom-Vision checkout. It uses generated depth and simulated clock and pose data. The local test face at (2, −0.5) m appears at (3, 1.5) m in the test field. The sparse depth image leaves the approach corridor unknown. This checks the reader and coordinate conversions. It provides no physical accuracy measurement. The motion weights and command permissions stay unchanged.

## What to open

| On the Jetson | What you should see |
| --- | --- |
| [Camera on 5801](http://127.0.0.1:5801/) | V8 detections or a waiting message for the configured camera. The OAK and original Brio profiles limit preview to 10 FPS separately from processing. |
| [Motion on 5802](http://127.0.0.1:5802/) | NT connection, count of valid drive rows, two trajectories and deadline misses |
| [Diagnostic JSON](http://127.0.0.1:5802/api/status) | Model backend, numeric startup check, counters, most recent timings, traffic observation status and a fresh forecast when available |

Both pages listen only on loopback. From a laptop, forward both ports with `ssh -N -L 15801:127.0.0.1:5801 -L 15802:127.0.0.1:5802 USER@JETSON` and open [vision](http://127.0.0.1:15801) and [motion](http://127.0.0.1:15802). Substitute the board login and hostname.

The private Kitbot services start without a browser or a login after the first JetPack setup. `waiting for NT4` means the team 1086 server is absent. `waiting for DriveV1` means the server is there but no valid drive requests are arriving. The [Kitbot project](https://github.com/Antigro09/FRC-Swerve-Kitbot) ships in TRACK, which constructs no drive motors. An uncommissioned base, a disabled robot or an older robot program won't provide a stream of accepted requests. Keep it in TRACK for camera checks.

## Where the numbers go

```mermaid
flowchart LR
 Camera["Brio 1280 × 720"] --> V8["V8 TensorRT FP16<br/>512 × 512"]
 V8 --> Display["Boxes, tracks and groups<br/>localhost 5801"]
 V8 -->|NT4 result| Inbox["Check timestamps<br/>and source identity"]
 Stereo["Optional calibrated stereo"] -. range .-> Inbox
 RIO["roboRIO 2<br/>accepted commands"] -->|DriveV1 at 50 Hz| Window["16 consecutive states<br/>and previous requests"]
 Window -->|measured pose at capture| Traffic["Opponent motion<br/>when range is valid"]
 Inbox --> Traffic
 Window --> Local["Center and rotate<br/>at newest pose"]
 Local --> GRU["Shared GRU<br/>2 layers × 256 units"]
 GRU --> Each["3 mean heads<br/>2 candidate requests"]
 Each --> Roll["8 future states per request<br/>160 ms"]
 Roll --> View["Local motion display<br/>localhost 5802"]
 Traffic --> View
```

* The [Java sender](https://github.com/Antigro09/FRC-Swerve-Kitbot/blob/main/src/main/java/frc/robot/subsystems/drive/DriveTrainingLog.java) enqueues the same doubles it writes to the robot log. [Indices and units](KITBOT.md#1-record-motion) include the acceptance time, odometry sample time, estimator revisions, gyro validity, measured twist and desaturated request. The server must use the robot FPGA time domain. The Jetson uses the NT server offset, independent of its wall clock.
* The model sees x, y, yaw, forward velocity, left velocity and turn rate. The last action in the window becomes the candidate's first action. Both candidates see the same earlier 15 commands. Each ensemble member evolves independently after the first prediction. The [CUDA implementation](../native/forecast.cu) reuses gate weights across sequences and replays the fixed computation with a CUDA graph. It uses FP32 throughout.
* Each output is an 8 × 6 array of mean states in the robot estimator's coordinate system. The view rotates the predictions into the current robot frame. Green means keep the request. Amber means request zero. This mean-only comparison has no calibrated confidence interval.
* [Traffic](TRAFFIC.md) uses the separate `/CustomVision/jetson-objects/intake_objects/result` stream. A measured stereo face, trusted timestamps, track identity and a bracketing pose history are required. The tracker estimates course, velocity and, with enough history, acceleration. Course is direction of travel. The other robot's chassis yaw stays unknown. A monocular box cannot establish metric clearance. Missing observations never authorize motion.

## What gets discarded

A reset, correction, gap or non-advancing odometry timestamp breaks history. Valid live rows require a valid gyro, a real source, odometry at most 10 ms old when accepted, and drive timestamps within 4 ms of the 20 ms grid. A full native queue is discarded. Checking the next camera packet happens outside the motion reader lock. A disconnect, overflow, loss or expired observation during that check still fences the old result. If several rows arrived together, all valid transitions enter history and only the newest forecast is evaluated.

Processing at or above 15 ms produces no displayed result. Source data expires 60 ms after request acceptance. A disconnect, missing clock mapping or stale input invalidates the view. The browser is a sampled diagnostic display. Neither it nor a fast prediction is a collision interlock.

## Run the one-minute bench demo

Use an off-robot Jetson with the private V8 and motion package, a running camera, and an SSH host key you have already verified. Leave the team network disconnected. On the laptop run the following from the repository with Python 3.9+ and OpenSSH. This launcher needs only the Python standard library.

```sh
python3 -m tools.bench_laptop USER@JETSON
```

The launcher sends only the three test scripts and an empty package marker to a temporary folder. The Jetson checks the installed motion files, uses the real V8 camera, then runs a second motion process with its own loopback NT4 server. The preview on [port 16837](http://127.0.0.1:16837/) says **Loopback simulation**. The two colored lines are our own simulated paths. The robot tracks counter counts two simulated opponents. Camera detections do not drive those tracks. The installed motion page stays separate on 5802.

The launcher checks that the installed team subscribers are offline before loading and at each camera sample poll, roughly every four seconds. This is a bench convenience, never a safety interlock. If the team service connects, the test stops. Use `--no-browser` to run without opening a tab, or `--out DIR` to choose a destination. The test writes a fresh folder in Downloads with `summary.txt` and `timings.json`. Compare p95, peak and the count at or above 15 ms. Check for missing rows and camera skips. The preview closes its connection after the minute and clears its paths. If SSH fails, check your trusted host entry before retrying.

## Reproduce the measurements

Use the private, checksum-verified `artifacts/kit-model-2` from the [training workflow](KITBOT.md). In a separate laptop export environment we used Python 3.12, torch 2.8.0, onnx 1.19.1, NumPy 1.26.4 and jsonschema. From this repository run

```sh
python -m tools.export_shadow --out build/cuda
python -m tools.validate_forecast build/check.npz --generate --samples 512
```

Copy the checkout, export directory and test fixture to an isolated working directory on the Orin. The service needs the exported data and library only. Keep the training environment off the device. Use the board's native CUDA toolkit with the Orin SM 87 target.

```sh
bash tools/build_forecast.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -m tools.validate_forecast build/check.npz --package build/cuda --cuda-library build/libforecast.so
python3 -m tools.bench_pair --package build/cuda --cuda-library build/libforecast.so --seconds 90
taskset -c 4,5 uclampset -m 896 -- python3 -m tools.bench_nt_pair --package build/cuda --cuda-library build/libforecast.so --traffic --seconds 180
```

Use the two-core affinity command on the tested six-core board. The launcher checks for that topology and attempts the scheduler hint only if supported. The bench requires an active `intake_objects` TensorRT camera at localhost port 5801 with CUDA preprocessing. The NT test uses a temporary server bound to localhost and simulation flags. It cannot feed the team server. It injects two artificial stereo faces at 25 Hz and 50 drive rows per second. The Brio processes its own live scene simultaneously. The measured world-model processing time includes history, both predictions, the opponent motion calculation and JSON serialization. The source-age measurement includes localhost queueing. Neither measures field radio delay.

## Build a private runtime

The deployed interpreter is JetPack's Python 3.10. The application is staged as a small standalone subset. A normal project install still targets Python 3.12. The bundled CUDA path needs no PyTorch, TensorRT conversion of the GRU or ONNX Runtime. For CPU comparisons install ONNX Runtime in a separate test environment and omit `--cuda-library`. Keep NVIDIA's system packages intact.

1. Use [the vision SD recipe](https://github.com/Antigro09/Custom-Vision/tree/main/deploy/jetson/sd) for the pinned CPython 3.10 AArch64 NumPy and RobotPy wheels. Point `--network` at the resulting wheels directory. Use `deploy/jetson/wheels.sha256` for the other six wheel names.
2. Put those six wheels in `build/armwheels`. The packaging command checks both lists, the model hashes and the AArch64 library header. Copy the verified Orin library to `build/libforecast.so` if staging on the laptop.
3. Run `python -m tools.package_jetson build/private-root --network PATH_TO_NETWORK_WHEELS`. This creates an offline tree for the SD user `cv1086`. For an existing desktop use a separate output directory with `--user YOUR_NONROOT_LOGIN`. Keep that tree private. Only the unit and its checksummed `/opt/1086-world` tree are installed.
4. On the board check `systemctl is-enabled world-model custom-vision`, `systemctl is-active world-model custom-vision` and `journalctl -b -u world-model -u custom-vision`. The service checks all deployed files and compares eight full forecasts against PyTorch before going ready. It will fail closed on a changed package. `sudo systemctl disable --now world-model` stops just the forecast service. Keep its vendor directory available while the desktop vision profile uses it.

To collect the six schema wheels from a connected laptop without installing them on the host, run the following in a Python environment with pip. The two manifests in `deploy/jetson` are checked again when staging.

```sh
python -m pip download --only-binary=:all: --no-deps --platform manylinux2014_aarch64 --python-version 310 --implementation cp --abi cp310 -d build/armwheels attrs==25.3.0 jsonschema==4.25.1 jsonschema-specifications==2025.4.1 referencing==0.36.2 rpds-py==0.27.1 typing-extensions==4.14.1
(cd build/armwheels && shasum -a 256 -c ../../deploy/jetson/wheels.sha256)
```

See [timing evidence](JETSON_RESULTS.md) and the [next real-data collection plan](KITBOT.md). Create the interactive comparison on a laptop with `python -m tools.jetson_report build/Timing.html` and open that file in a browser. It uses the aggregate results in the repository and needs no camera or network. Never use the artificial samples as field validation.

## See the Java program feed the Jetson without a robot

This check starts a second, isolated forecast process with simulated drive rows. The team service on 5802 can keep waiting. Use it on a bench. The sample server listens on the laptop's loopback interface and the simulation client rejects real-mode samples. Stop the demo before recording normal performance.

1. On the laptop build the [Kitbot test classes](https://github.com/Antigro09/FRC-Swerve-Kitbot#motion-demo-without-a-robot). Forward a dedicated NT4 port to the laptop and the demo page to the Jetson with `ssh -N -R 127.0.0.1:15836:127.0.0.1:15836 -L 127.0.0.1:15837:127.0.0.1:15837 USER@JETSON`. Leave that session open.
2. Start the Java demo on the laptop. Run the receiver below on the Jetson from a checkout that contains `tools/preview_kitbot.py`. The service install intentionally omits these test tools.

```sh
export PYTHONPATH=/opt/1086-world:/opt/1086-world/vendor:/opt/1086-world/python:$PWD
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /opt/1086-world
taskset -c 4,5 uclampset -m 896 -- /usr/bin/python3 -m tools.preview_kitbot --package model --cuda-library libforecast.so
```

3. Open [the simulation](http://127.0.0.1:15837/). Look for the simulation label, 16 history rows, and eight points on each path. The Java program deliberately interrupts its sequence halfway through. The new forecast has to wait for 16 consecutive samples. After the last command the page clears and the receiver exits. Close the forwarding session.
4. For a laptop-only run start `python -m tools.preview_kitbot --package build/cuda` in this checkout with the CPU dependencies, JSON Schema support and pyntcore 2024.3.2.1. No forwarding is necessary. The separate `tools.bench_nt_pair` command also accepts `--preview-port 15837` to view generated stereo tracks with the Python simulation server.

The Java demo mirrors WPILib 2026's end-of-cycle `flushLocal()`. Omitting it in a standalone publisher left our samples arriving in bursts. Keep that step out of the drive callback. The normal TimedRobot loop already handles it.
