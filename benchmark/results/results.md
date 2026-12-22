# Distortion corrector benchmark results

- baseline: `fa32400a8a89258c641dc95d213773cab7b478c9`
- candidate: `cc7a3a7bbf87d47e2f0d1b6f1c3f392fea2284b5`
- date: 2026-12-22T04:02:16Z
- cpu: Intel(R) Core(TM) i9-14900K
- pinned core: 4
- compiler: c++ (Ubuntu 11.4.0-1ubuntu1~22.04.5) 11.4.0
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

## Latency

`undistort_pointcloud()` for 230,400 points, median of 60 runs on one pinned core.

| Case | Point order | Corrector | Baseline median | Candidate median | Speed-up |
| --- | --- | --- | ---: | ---: | ---: |
| base frame | sorted | 2D | 6.94 ms | 1.17 ms | 5.9x |
| base frame | sorted | 3D | 9.51 ms | 2.00 ms | 4.8x |
| lidar frame | sorted | 2D | 8.22 ms | 2.09 ms | 3.9x |
| lidar frame | sorted | 3D | 10.60 ms | 2.95 ms | 3.6x |
| lidar frame, azimuth update | sorted | 2D | 11.05 ms | 4.53 ms | 2.4x |
| lidar frame, azimuth update | sorted | 3D | 17.59 ms | 5.46 ms | 3.2x |
| base frame | ring-by-ring | 2D | 7.00 ms | 1.17 ms | 6.0x |
| base frame | ring-by-ring | 3D | 12.13 ms | 2.00 ms | 6.1x |
| lidar frame | ring-by-ring | 2D | 8.29 ms | 2.09 ms | 4.0x |
| lidar frame | ring-by-ring | 3D | 12.26 ms | 2.95 ms | 4.2x |
| lidar frame, azimuth update | ring-by-ring | 2D | 11.57 ms | 4.55 ms | 2.5x |
| lidar frame, azimuth update | ring-by-ring | 3D | 19.14 ms | 5.48 ms | 3.5x |
