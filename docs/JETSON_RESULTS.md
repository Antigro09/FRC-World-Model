# Can the Jetson run both models within 15 ms?

[Setup and data flow](JETSON.md) · [Measurement data](jetson-results.json) · [Vision tests](https://github.com/Antigro09/Custom-Vision/blob/main/docs/JETSON_GPU.md)

## Installed software, ten minutes

We ran V8 on a **real Brio 101** and ran the two-candidate motion predictor at the same time. The drive and stereo inputs were **simulated**. The vision pipeline processed **29.93 FPS** with 0 reported reader skips. Of 17,957 camera results, 0 took at least 15 ms. Of 29,985 motion updates, 0 hit that processing deadline and were withheld. A percentile cannot guarantee the next cycle.

Times are in ms. The camera rows are nested measurements. The last three rows describe the separate motion pipeline. Both run concurrently. Adding their percentiles would misrepresent elapsed time.

| Work | Samples | Median | p95 | p99 | Maximum | ≥15 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vision GPU preparation + inference | 17,957 | 4.02 | 5.97 | 7.38 | 10.87 | 0 |
| Detector | 17,957 | 4.58 | 6.59 | 8.04 | 11.51 | 0 |
| Camera read complete → result | 17,957 | 4.90 | 6.93 | 8.40 | 11.78 | 0 |
| Both motion candidates | 29,985 | 2.68 | 4.48 | 5.63 | 11.80 | 0 |
| Motion processing with traffic | 29,985 | 3.95 | 5.96 | 7.17 | 14.58 | 0 |
| Synthetic acceptance → result | 29,985 | 5.01 | 7.41 | 8.67 | 17.84 | 3 |

* **Hardware.** Jetson Orin Nano Super 8 GB, Jetson Linux 36.4.7, TensorRT 10.3, MAXN_SUPER, local Chromium dashboard and a guarded 1020 MHz GPU minimum. The Brio delivered 1280 × 720 color MJPEG. The preview was limited to 10 Hz. Camera exposure, delivery over USB, the dashboard and the robot network are outside the host camera timing.
* **Detector.** One FP16 512 × 512 V8 pass for FUEL and robots with CUDA preprocessing, temporal robot tracking and FUEL grouping. Confidence 0.25 and NMS 0.45 were unchanged. The camera saw a bench scene. No accuracy labels were collected in this run. See [the V8 report](https://github.com/Antigro09/Custom-Vision/blob/main/docs/OCCLUSION.md) for the longer replay where detection got worse.
* **Motion.** The live team subscriber was waiting for the robot. An isolated process ran the installed model, library and receiver with a local NT4 simulation server on the same Jetson. It received 30,000 of 30,000 synthetic drive rows at 50 Hz, with 0 coalesced predictions and 0 rejected rows. The first 15 rows fill history. Every timed attempt is counted. The test injected two moving stereo faces at 25 Hz. The receiver observed 14,999 of the 15,000 offered packets. Both tracks appeared on 29,985 forecasts. Results expired on silence and cleared on disconnect.
* **Timing.** The motion service measures the drive queue read through history checks, model execution, tracking, JSON validation and clock/connection checks. It checks the 15 ms deadline before storing a result. The input age also includes local transport, polling and scheduling. The separate camera packet decoder and HTTP response are outside the timed section.
* **Power.** The 598 one-second samples averaged 7.41 W at VDD_IN with a peak sampled value of 7.70 W and 47.8 °C peak reported junction temperature. These samples cannot capture short transients or establish power wiring requirements.

## What made it faster

The original single-thread PyTorch benchmark took 76.25 ms median and 78.93 ms p95 for 60 requests. It included a different request, stochastic outputs and serialization. Its harness did not verify simultaneous camera load. Use the table below for a closer comparison. These independent trials ran an active Brio with the same two candidate requests, a rolling synthetic drive history and no NT traffic simulation. They time one update including history handling and serialization.

| Work | Samples | Median | p95 | p99 | Maximum | ≥15 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ONNX CPU, original | 3,000 | 12.68 | 13.87 | 15.02 | 16.79 | 33 |
| ONNX CPU, grouped continuations | 3,000 | 12.42 | 13.80 | 14.67 | 18.03 | 16 |
| Grouped, CPUs 4–5, utilization hint 768 | 4,500 | 8.65 | 9.74 | 10.79 | 16.51 | 2 |
| Grouped, CPU 5, hint 1024 | 6,000 | 7.99 | 8.93 | 10.30 | 17.63 | 7 |
| Dedicated CUDA graph | 4,500 | 2.51 | 4.05 | 5.61 | 10.57 | 0 |

The CUDA kernels batch the two histories, reuse GRU rows across candidates and roll out all three mean heads with independent hidden states. One graph reuses fixed buffers, pinned transfers and the same FP32 weights. This deployment computes mean trajectories only. It does not estimate calibrated risk. On 512 independent input windows, all 147,456 predicted scalar values agreed with the frozen PyTorch member trajectories within 0.000020 absolute error. Maximum observed error was 0.000002265 in normalized units. NVIDIA Compute Sanitizer memcheck reported zero errors on this run. This is numerical agreement, independent of how well the model predicts a real robot.

## Where the slow frames went

Motion service processing time with the two synthetic opponents and a live camera changed as follows.

| Work | Samples | Median | p95 | p99 | Maximum | ≥15 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First short trial | 985 | 3.73 | 5.93 | 7.07 | 11.20 | 0 |
| Before GC adjustment | 8,985 | 3.71 | 5.99 | 7.18 | 30.71 | 1 |
| After GC adjustment | 8,985 | 3.75 | 5.90 | 7.29 | 12.34 | 0 |
| After reboot | 14,985 | 4.01 | 6.24 | 7.84 | 17.96 | 1 |
| Separate packet validation | 14,985 | 3.95 | 5.97 | 7.25 | 20.16 | 3 |
| CPU split trial | 8,985 | 3.92 | 5.76 | 6.88 | 10.97 | 0 |
| Installed package, 10 min | 29,985 | 3.95 | 5.96 | 7.17 | 14.58 | 0 |

We kept Python collection enabled for new objects and excluded stable imports from cyclic scans. We also shortened the interpreter switching interval. The 17.96 ms post-reboot outlier used 2.83 ms for the model. A change to camera validation lets the reader take the last verified, unexpired packet while a newer one is checked. The next test improved p95 but still saw a 20.16 ms motion update and a 16.41 ms camera result. In the 180-second CPU split trial we finished assigning the camera workers nine seconds in and counted the entire trial. The installed launcher applies the split before creating workers. Vision uses CPUs 0–3 and motion uses 4–5 on the six-core board. Utilization hints are per process. The final package also retries a camera snapshot once if a newer one replaces it while checking timestamps.

We observed both services enabled and active after rebooting the existing Jetson. We then installed the final scheduling and validation changes, restarted the services and checked the new process settings. The prepared SD and recovery USB files have separate offline readback checks. A fresh boot from either new disk and automatic failover remain untested.

## Real WPILib publisher, simulated drive

We also used the Kitbot Java serializer with WPILib 2026 on a Mac. The Java server and the Jetson client used Wi-Fi through an SSH tunnel. Each 60-second trial sent 3,000 simulated rows with one deliberate gap. The Brio ran concurrently. This test had no injected stereo. The two trials were taken at different times and the CPU settings changed. They cannot isolate a causal Wi-Fi improvement.

| Work | Samples | Median | p95 | p99 | Maximum | ≥15 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard delivery, processing | 2,913 | 3.15 | 4.65 | 5.61 | 8.70 | 0 |
| Background send, processing | 2,968 | 3.08 | 4.53 | 5.53 | 13.70 | 0 |
| Standard, acceptance → result | 2,913 | 15.36 | 22.06 | 24.95 | 34.21 | 1,543 |
| Background, acceptance → result | 2,968 | 12.77 | 17.28 | 22.08 | 29.55 | 560 |

All 3,000 rows reached the receiver in each test. In the standard test 15 rows failed the freshness checks and 2 predictions were coalesced. In the second trial there were no rejected rows and 2 coalesced predictions. The model rebuilt its 16-row history after the gap. Both runs passed silence and disconnect checks. The 17.28 ms p95 including wireless delivery still exceeds 15 ms. The background sender requests [an early NT update](https://github.wpilib.org/allwpilib/docs/release/java/edu/wpi/first/networktables/NetworkTableInstance.html#flush()) from a separate thread only when it has a new sample and has seen a motion client. This affects all pending values on the NT instance. Measure full radio traffic before competition.

## Does a second detector change any boxes?

In a separate 65-second trial we kept the Brio and simulated motion workload running, then added a second copy of the same V8 TensorRT engine for 21.1 seconds. We checked the engine and source hashes and used [the replay comparison](https://github.com/Antigro09/Custom-Vision/blob/main/scripts/profile_v8_gpu.py) to compare the entire grouped output, including tracking IDs. **All 1,171 frames matched** the saved reference, covering 1,142 detections in 1,061 video frames and 110 stills. The videos included turns, occlusion and motion. This checks repeatability. Errors in the saved detections would also repeat.

The times below cover the entire separate trial, including the interval with the extra detector. The motion service withheld two late results. The bench setup runs just one V8 instance during normal use.

| Work | Samples | Median | p95 | p99 | Maximum | ≥15 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Live Brio read complete → result | 1,945 | 4.97 | 8.56 | 10.65 | 13.72 | 0 |
| Motion processing with traffic | 3,235 | 4.12 | 6.75 | 8.40 | 18.55 | 2 |

## One-minute laptop demo

We repeated the [laptop test](JETSON.md#run-the-one-minute-bench-demo) using the private installation. We opened the simulation preview in a separate automated browser during the test. The Jetson received all 3,000 artificial drive rows and tracked both simulated opponents in all 2,985 forecasts. The Brio processed 1,796 frames at 29.93 FPS. No frames were skipped. No processing samples reached 15 ms. The camera p95 was 6.82 ms with an 11.87 ms peak. Motion p95 was 5.99 ms with a 14.09 ms peak. The browser showed both predictions, updated the path coordinates and cleared them on disconnect. The installed team subscriber remained idle.

## Limits before driving

The forecast is read-only. The trained motion data was simulated. We have not measured field accuracy, true stereo range, hardware capture timing, radio load on the robot or stopping distance. TRACK creates no motor objects and cannot supply accepted drive samples. Start with [commissioning](https://github.com/Antigro09/FRC-Swerve-Kitbot/blob/main/docs/COMMISSIONING.md) and [training logs](KITBOT.md). AprilTags remain on the Orange Pi for the split setup.
