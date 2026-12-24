# Distortion corrector benchmark results

- baseline: `fa32400a8a89258c641dc95d213773cab7b478c9`
- candidate: `155c15552277b4cb4b34e45a428e1d5a4a4498fa`
- date: 2026-12-24T06:26:57Z
- machine: Intel Core i9-14900K, NVIDIA RTX PRO 6000 Blackwell (workstation, clocks not fixed)
- pinned core: 4
- rounds: 3
- compiler: c++ (Ubuntu 11.4.0-1ubuntu1~22.04.5) 11.4.0
- CUDA compiler: Cuda compilation tools, release 12.8, V12.8.93
- kernel: 6.5.0-41-generic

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
| turning-imu | sorted | 230,400 | 3D | 77.5 mm | 11.4 mm | 0.641 mm | 0.014 mm | 52.999 ms | 0.006 mm |
| issue-13631-100ms | sorted | 16,384 | 2D | 1.9 mm | 0.584 mm | 0.010 mm | 0.001 mm | 50.098 ms | 0.002 mm |
| issue-13631-100ms | sorted | 16,384 | 3D | 0.044 mm | 0.013 mm | 0.010 mm | 0.001 mm | 43.555 ms | 0.002 mm |
| issue-13631-100ms | ring-by-ring | 16,384 | 2D | 28.22 m | 7.38 m | 0.010 mm | 0.001 mm | 50.098 ms | 0.002 mm |
| issue-13631-100ms | ring-by-ring | 16,384 | 3D | 28.22 m | 7.38 m | 0.010 mm | 0.001 mm | 43.555 ms | 0.002 mm |
| issue-13631-100ms | newest-first | 16,384 | 2D | 2.02 m | 1.03 m | 0.010 mm | 0.001 mm | 50.098 ms | 0.002 mm |
| issue-13631-100ms | newest-first | 16,384 | 3D | 2.02 m | 1.03 m | 0.010 mm | 0.001 mm | 43.555 ms | 0.002 mm |
| issue-13631-70ms | sorted | 16,384 | 2D | 1.9 mm | 0.583 mm | 0.008 mm | 0.001 mm | 32.539 ms | 0.002 mm |
| issue-13631-70ms | sorted | 16,384 | 3D | 0.052 mm | 0.012 mm | 0.008 mm | 0.001 mm | 32.539 ms | 0.002 mm |
| issue-13631-70ms | ring-by-ring | 16,384 | 2D | 93.5 mm | 45.9 mm | 0.008 mm | 0.001 mm | 32.539 ms | 0.002 mm |
| issue-13631-70ms | ring-by-ring | 16,384 | 3D | 0.613 mm | 0.239 mm | 0.008 mm | 0.001 mm | 32.539 ms | 0.002 mm |
| issue-13631-70ms | newest-first | 16,384 | 2D | 1.41 m | 0.72 m | 0.008 mm | 0.001 mm | 32.539 ms | 0.002 mm |
| issue-13631-70ms | newest-first | 16,384 | 3D | 1.41 m | 0.72 m | 0.008 mm | 0.001 mm | 32.539 ms | 0.002 mm |

## CPU latency

`undistort_pointcloud()` for 230,400 points, median of 60 runs on one pinned core, then median over the rounds.

| Case | Point order | Corrector | Baseline median | Candidate median | Speed-up |
| --- | --- | --- | ---: | ---: | ---: |
| base frame | sorted | 2D | 6.95 ms | 1.18 ms | 5.9x |
| base frame | sorted | 3D | 9.49 ms | 2.01 ms | 4.7x |
| lidar frame | sorted | 2D | 8.23 ms | 2.07 ms | 4.0x |
| lidar frame | sorted | 3D | 10.60 ms | 2.95 ms | 3.6x |
| lidar frame, azimuth update | sorted | 2D | 11.05 ms | 4.53 ms | 2.4x |
| lidar frame, azimuth update | sorted | 3D | 17.66 ms | 5.46 ms | 3.2x |
| base frame | ring-by-ring | 2D | 7.01 ms | 1.18 ms | 5.9x |
| base frame | ring-by-ring | 3D | 12.24 ms | 2.01 ms | 6.1x |
| lidar frame | ring-by-ring | 2D | 8.29 ms | 2.07 ms | 4.0x |
| lidar frame | ring-by-ring | 3D | 12.41 ms | 2.95 ms | 4.2x |
| lidar frame, azimuth update | ring-by-ring | 2D | 11.58 ms | 4.55 ms | 2.5x |
| lidar frame, azimuth update | ring-by-ring | 3D | 19.26 ms | 5.48 ms | 3.5x |

## CUDA latency

Baseline → candidate, median of 300 runs, then median over the rounds. The undistortion stage is the host setup plus the kernel, measured on its own. `process()` is the whole preprocessor, with a crop box and the ring outlier filter.

| Points | IMU | Type | Host setup | Undistortion stage | `process()` |
| ---: | --- | --- | ---: | ---: | ---: |
| 230,400 | yes | 2D | 1.5 → 8.2 µs (+445 %) | 25.5 → 19.4 µs (-24 %) | 559.6 → 544.3 µs (-3 %) |
| 230,400 | yes | 3D | 2.7 → 23.3 µs (+773 %) | 42.4 → 33.0 µs (-22 %) | 570.8 → 541.2 µs (-5 %) |
| 230,400 | no | 2D | 1.4 → 7.6 µs (+456 %) | 27.2 → 16.0 µs (-41 %) | 564.4 → 545.9 µs (-3 %) |
| 230,400 | no | 3D | 1.5 → 28.6 µs (+1771 %) | 37.2 → 38.4 µs (+3 %) | 574.6 → 548.9 µs (-4 %) |
| 36,000 | yes | 2D | 1.5 → 7.6 µs (+399 %) | 10.8 → 16.2 µs (+50 %) | 196.7 → 191.5 µs (-3 %) |
| 36,000 | yes | 3D | 2.8 → 22.3 µs (+691 %) | 17.3 → 28.4 µs (+64 %) | 200.6 → 194.6 µs (-3 %) |
| 36,000 | no | 2D | 1.3 → 7.0 µs (+433 %) | 10.2 → 12.8 µs (+26 %) | 196.5 → 190.8 µs (-3 %) |
| 36,000 | no | 3D | 1.5 → 28.7 µs (+1773 %) | 12.0 → 34.5 µs (+188 %) | 197.2 → 198.8 µs (+1 %) |
