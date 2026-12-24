# Distortion corrector benchmark results

- baseline: `fa32400a8a89258c641dc95d213773cab7b478c9`
- candidate: `155c15552277b4cb4b34e45a428e1d5a4a4498fa`
- date: 2026-12-24T06:20:55Z
- machine: NVIDIA DRIVE AGX Thor devkit, CPU and GPU clocks fixed at their maximum
- pinned core: 4
- rounds: 3
- compiler: c++ (Ubuntu 13.3.0-6ubuntu2~24.04) 13.3.0
- CUDA compiler: Cuda compilation tools, release 13.0, V13.0.88
- kernel: 6.1.132-rt49-rt-tegra

## Accuracy

Distance between each corrected point and the exact correction of `reference.hpp`. The float32 floor is what remains of the exact result after rounding it to the pointcloud's float32.

| Scenario | Point order | Points | Corrector | Baseline max | Baseline mean | Candidate max | Candidate mean | Candidate max at | float32 floor |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| twist-steps | sorted | 10 | 2D | 37.2 mm | 21.4 mm | 0.001 mm | <0.001 mm | 60.000 ms | <0.001 mm |
| twist-steps | sorted | 10 | 3D | 37.1 mm | 21.4 mm | 0.001 mm | <0.001 mm | 60.000 ms | <0.001 mm |
| twist-steps | sorted | 230,400 | 2D | 5.9 mm | 1.5 mm | 0.306 mm | 0.005 mm | 66.983 ms | 0.005 mm |
| twist-steps | sorted | 230,400 | 3D | 1.0 mm | 0.125 mm | 0.306 mm | 0.005 mm | 66.983 ms | 0.005 mm |
| braking-phase-0ms | sorted | 230,400 | 2D | 2.8 mm | 0.629 mm | 0.041 mm | 0.002 mm | 80.000 ms | 0.004 mm |
| braking-phase-0ms | sorted | 230,400 | 3D | 2.8 mm | 0.629 mm | 0.041 mm | 0.002 mm | 80.000 ms | 0.004 mm |
| braking-phase-5ms | sorted | 230,400 | 2D | 1.9 mm | 0.557 mm | 0.033 mm | 0.001 mm | 5.002 ms | 0.004 mm |
| braking-phase-5ms | sorted | 230,400 | 3D | 1.9 mm | 0.557 mm | 0.033 mm | 0.001 mm | 5.002 ms | 0.004 mm |
| braking-phase-10ms | sorted | 230,400 | 2D | 1.9 mm | 0.641 mm | 0.044 mm | 0.002 mm | 9.998 ms | 0.004 mm |
| braking-phase-10ms | sorted | 230,400 | 3D | 1.9 mm | 0.641 mm | 0.044 mm | 0.002 mm | 9.998 ms | 0.004 mm |
| braking-phase-15ms | sorted | 230,400 | 2D | 3.2 mm | 0.450 mm | 0.045 mm | 0.002 mm | 55.004 ms | 0.004 mm |
| braking-phase-15ms | sorted | 230,400 | 3D | 3.2 mm | 0.450 mm | 0.045 mm | 0.002 mm | 55.004 ms | 0.004 mm |
| turning-imu | sorted | 230,400 | 2D | 7.0 mm | 1.5 mm | 0.603 mm | 0.013 mm | 52.999 ms | 0.005 mm |
| turning-imu | sorted | 230,400 | 3D | 77.5 mm | 11.4 mm | 0.637 mm | 0.014 mm | 52.999 ms | 0.006 mm |
| issue-13631-100ms | sorted | 16,384 | 2D | 1.9 mm | 0.584 mm | 0.007 mm | 0.001 mm | 77.051 ms | 0.002 mm |
| issue-13631-100ms | sorted | 16,384 | 3D | 0.042 mm | 0.013 mm | 0.010 mm | 0.001 mm | 43.555 ms | 0.002 mm |
| issue-13631-100ms | ring-by-ring | 16,384 | 2D | 28.22 m | 7.38 m | 0.007 mm | 0.001 mm | 77.051 ms | 0.002 mm |
| issue-13631-100ms | ring-by-ring | 16,384 | 3D | 28.22 m | 7.38 m | 0.010 mm | 0.001 mm | 43.555 ms | 0.002 mm |
| issue-13631-100ms | newest-first | 16,384 | 2D | 2.02 m | 1.03 m | 0.007 mm | 0.001 mm | 77.051 ms | 0.002 mm |
| issue-13631-100ms | newest-first | 16,384 | 3D | 2.02 m | 1.03 m | 0.010 mm | 0.001 mm | 43.555 ms | 0.002 mm |
| issue-13631-70ms | sorted | 16,384 | 2D | 1.9 mm | 0.583 mm | 0.007 mm | 0.001 mm | 49.697 ms | 0.002 mm |
| issue-13631-70ms | sorted | 16,384 | 3D | 0.052 mm | 0.012 mm | 0.008 mm | 0.001 mm | 32.539 ms | 0.002 mm |
| issue-13631-70ms | ring-by-ring | 16,384 | 2D | 93.5 mm | 45.9 mm | 0.007 mm | 0.001 mm | 49.697 ms | 0.002 mm |
| issue-13631-70ms | ring-by-ring | 16,384 | 3D | 0.613 mm | 0.239 mm | 0.008 mm | 0.001 mm | 32.539 ms | 0.002 mm |
| issue-13631-70ms | newest-first | 16,384 | 2D | 1.41 m | 0.72 m | 0.007 mm | 0.001 mm | 49.697 ms | 0.002 mm |
| issue-13631-70ms | newest-first | 16,384 | 3D | 1.41 m | 0.72 m | 0.008 mm | 0.001 mm | 32.539 ms | 0.002 mm |

## CPU latency

`undistort_pointcloud()` for 230,400 points, median of 60 runs on one pinned core, then median over the rounds.

| Case | Point order | Corrector | Baseline median | Candidate median | Speed-up |
| --- | --- | --- | ---: | ---: | ---: |
| base frame | sorted | 2D | 9.70 ms | 1.42 ms | 6.8x |
| base frame | sorted | 3D | 15.91 ms | 2.65 ms | 6.0x |
| lidar frame | sorted | 2D | 11.45 ms | 2.94 ms | 3.9x |
| lidar frame | sorted | 3D | 17.35 ms | 4.11 ms | 4.2x |
| lidar frame, azimuth update | sorted | 2D | 13.03 ms | 6.33 ms | 2.1x |
| lidar frame, azimuth update | sorted | 3D | 24.28 ms | 7.65 ms | 3.2x |
| base frame | ring-by-ring | 2D | 9.80 ms | 1.42 ms | 6.9x |
| base frame | ring-by-ring | 3D | 18.97 ms | 2.66 ms | 7.1x |
| lidar frame | ring-by-ring | 2D | 11.47 ms | 2.94 ms | 3.9x |
| lidar frame | ring-by-ring | 3D | 20.09 ms | 4.11 ms | 4.9x |
| lidar frame, azimuth update | ring-by-ring | 2D | 13.40 ms | 6.34 ms | 2.1x |
| lidar frame, azimuth update | ring-by-ring | 3D | 27.14 ms | 7.67 ms | 3.5x |

## CUDA latency

Baseline → candidate, median of 300 runs, then median over the rounds. The undistortion stage is the host setup plus the kernel, measured on its own. `process()` is the whole preprocessor, with a crop box and the ring outlier filter.

| Points | IMU | Type | Host setup | Undistortion stage | `process()` |
| ---: | --- | --- | ---: | ---: | ---: |
| 230,400 | yes | 2D | 2.5 → 9.4 µs (+271 %) | 133.6 → 56.0 µs (-58 %) | 1387.1 → 1296.6 µs (-7 %) |
| 230,400 | yes | 3D | 4.2 → 29.9 µs (+613 %) | 322.1 → 83.0 µs (-74 %) | 1579.3 → 1308.4 µs (-17 %) |
| 230,400 | no | 2D | 2.2 → 8.6 µs (+284 %) | 131.7 → 54.4 µs (-59 %) | 1387.5 → 1303.1 µs (-6 %) |
| 230,400 | no | 3D | 2.8 → 31.7 µs (+1019 %) | 185.5 → 85.0 µs (-54 %) | 1441.4 → 1308.1 µs (-9 %) |
| 36,000 | yes | 2D | 2.6 → 9.0 µs (+250 %) | 48.0 → 37.9 µs (-21 %) | 372.6 → 362.2 µs (-3 %) |
| 36,000 | yes | 3D | 4.1 → 29.6 µs (+619 %) | 79.8 → 60.4 µs (-24 %) | 406.2 → 359.8 µs (-11 %) |
| 36,000 | no | 2D | 2.6 → 8.3 µs (+215 %) | 47.3 → 36.9 µs (-22 %) | 371.7 → 362.2 µs (-3 %) |
| 36,000 | no | 3D | 2.7 → 31.5 µs (+1084 %) | 57.3 → 62.2 µs (+9 %) | 381.5 → 359.2 µs (-6 %) |
