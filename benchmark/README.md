# Distortion corrector benchmark

Accuracy and latency of the distortion correction before and after it reads its motion from the time-quantized motion table, on the CPU (`autoware_pointcloud_preprocessor`, [autowarefoundation/autoware_universe#13634](https://github.com/autowarefoundation/autoware_universe/pull/13634)) and on the GPU (`autoware_cuda_pointcloud_preprocessor`, [#13635](https://github.com/autowarefoundation/autoware_universe/pull/13635)).

The numbers in these pull requests come from here:

- [DRIVE Thor](results/thor/results.md)
- [Workstation](results/workstation/results.md)

## How to run

Source a ROS 2 environment with an Autoware workspace, then:

```bash
[GPU_ARCH=120] ./run.sh <autoware_universe checkout> <baseline ref> <candidate ref> [core to pin to]
```

For the pull requests, the baseline is the merge base with `main` and the candidate is the head of the stack:

```bash
repo=~/autoware/src/universe/autoware_universe
head=origin/fix/cuda-distortion-corrector-point-order
GPU_ARCH=120 ./run.sh $repo "$(git -C $repo merge-base origin/main $head)" $head
```

`GPU_ARCH` is the architecture to compile the CUDA benchmark for, which is left out without it. The script exports both refs with `git archive`, so it does not touch the checkout. It needs `sensor_msgs`, `geometry_msgs`, `tf2`, `tl_expected`, `autoware_point_types`, `autoware_utils` and `autoware_utils_math` from the environment, Sophus for the baseline, and `autoware_cuda_utils` and `cuda_blackboard` for the CUDA benchmark.

On a DRIVE Thor, `./run_on_thor.sh <ssh host> <checkout> <baseline ref> <candidate ref>` does the same in an exclusive Slurm job. The Thor needs an Autoware workspace; the script's header explains the two environment variables that point to it.

## What is measured

Each benchmark is one source file that is compiled twice, each time together with the sources of one of the two refs. Nothing else differs between the two binaries, and they take turns over several rounds.

- `benchmark.cpp` only uses the public interface of `DistortionCorrector2D` and `DistortionCorrector3D`, which is the same in both versions.
- `cuda/benchmark_cuda.cu` calls the undistortion functions and `CudaPointcloudPreprocessor::process()`. Their interface differs slightly, which `USES_TWIST_STRUCTS` handles.

### Accuracy

Each corrected point is compared with the exact correction, and the largest and the mean distance are reported.

The exact correction is in `reference.hpp`. It shares no code with the corrector and works in double precision. It follows the corrector's documented sample policy: a time takes its velocity from the first motion sample stamped at or after it. The velocity is therefore constant between two sample stamps, and the pose over such an interval is the exponential of a constant twist, which has a closed form. The reference splits the motion at every sample stamp, so it has no step size and no integration error.

All points are in the base frame, and all are corrected to the header stamp.

| Scenario | Cloud | Motion |
| --- | --- | --- |
| `twist-steps`, 10 points | The ten points of the unit tests, 10 ms apart | The twists of the unit tests: 24 ms apart, each 2 m/s and 0.01 rad/s above the one before |
| `twist-steps`, 230,400 points | 128 rings by 1800 columns over 90 ms, every point with its own time, ranges of 5 m to 120 m | Same |
| `braking-phase-*` | Same dense cloud | Braking at 8 m/s² from 30 m/s, 50 Hz twist. The four phases shift the twist stamps against the header stamp |
| `turning-imu` | Same dense cloud | 15 m/s, yaw rate rising by 2 rad/s² from 0.3 rad/s, 50 Hz twist and 100 Hz IMU, IMU used |
| `issue-13631-*` | 16 rings by 1024 columns over 100 ms or 70 ms, in three point orders | A constant 8.33 m/s and 0.3 rad/s, a twist every 10 ms, stamped 5 ms off the header stamp |

The header stamp is 1,700,000,000 s, the size of stamp that real pointclouds carry.

### CPU latency

`undistort_pointcloud()` is timed on the dense cloud, with a 50 Hz twist and a 100 Hz IMU. Each run gets a fresh copy of the cloud, which is made outside the timed section. The process is pinned to one core. Five warm-up runs are discarded, and the median of the following 60 is reported.

### CUDA latency

Two clouds of 230,400 and 36,000 points over 90 ms, with a 50 Hz twist, with and without a 100 Hz IMU. The motion samples are queued and pruned the way each version's node does it. 20 warm-up runs are discarded, and the median of the following 300 is reported for:

- **Host setup**: preparing the motion on the CPU, until its copy to the device has been started.
- **Undistortion stage**: the host setup and the kernel, until the points are done, on an otherwise idle GPU. The points are in ring order, as `process()` sorts them first.
- **`process()`**: the whole preprocessor, from the pointcloud in host memory to the output on the device, with one crop box and the ring outlier filter. The host setup can run while the GPU is still busy with the stages before it, so its time does not simply add to the total.

## Reading the results

- **The error of the motion table is bounded per bin and does not accumulate.** Within a bin of width $h$ (about 1 ms) the pose is linear in time. A velocity jump of $\Delta v$ at a time $\tau$ into the bin leaves an error of at most $\Delta v \, \tau (h - \tau) / h$, which peaks at $h \Delta v / 4$. The largest errors are therefore at the bins that hold a sample stamp, which the "max at" column shows.
- **A sparse cloud hides this error.** The ten points of the unit tests fall into bins without a sample stamp, so they only show float rounding. A dense cloud has points in every bin.
- **The float32 floor** is what is left of the exact result after rounding it to the pointcloud's float32. No corrector can do better than that.
- **The baseline's errors depend on the point spacing and the point order.** It applies a new velocity from the first point after a sample, and to the whole gap since the previous point. With points out of time order it steps back with the wrong velocity, or not at all.
