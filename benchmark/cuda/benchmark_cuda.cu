// Copyright 2026 TIER IV, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Latency of the undistortion of autoware_cuda_pointcloud_preprocessor, on its own and within
// `CudaPointcloudPreprocessor::process()`.
//
// This file is compiled once against each version of the package (see CMakeLists.txt). Where the
// two versions differ in their interface, `USES_TWIST_STRUCTS` marks the one before the motion
// table. All inputs and all measured sections are the same.

#include <autoware/cuda_pointcloud_preprocessor/cuda_pointcloud_preprocessor.hpp>
#include <autoware/cuda_pointcloud_preprocessor/queue_bounds.hpp>
#include <autoware/cuda_pointcloud_preprocessor/undistort_kernels.hpp>
#include <autoware/point_types/memory.hpp>

#include <sensor_msgs/msg/imu.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
using namespace autoware::cuda_pointcloud_preprocessor;  // NOLINT
using geometry_msgs::msg::TwistWithCovarianceStamped;
using geometry_msgs::msg::Vector3Stamped;
using Clock = std::chrono::steady_clock;

constexpr std::int64_t ms = 1'000'000;
constexpr std::int64_t header_stamp_ns = 1'700'000'000LL * 1'000'000'000LL;
constexpr int warm_up_count = 20;

void check(const cudaError_t error)
{
  if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

builtin_interfaces::msg::Time to_stamp(const std::int64_t offset_ns)
{
  builtin_interfaces::msg::Time stamp;
  stamp.sec = static_cast<std::int32_t>((header_stamp_ns + offset_ns) / 1'000'000'000LL);
  stamp.nanosec = static_cast<std::uint32_t>((header_stamp_ns + offset_ns) % 1'000'000'000LL);
  return stamp;
}

struct Queues
{
  std::deque<TwistWithCovarianceStamped> twists;
  std::deque<Vector3Stamped> angular_velocities;
};

/// What the node has queued when it processes a pointcloud: a 50 Hz twist and, if used, a 100 Hz
/// IMU, from before the header stamp until 120 ms after it. Each version prunes them its own way.
Queues make_queues(const bool use_imu)
{
  std::vector<std::shared_ptr<const TwistWithCovarianceStamped>> twists;
  std::vector<std::shared_ptr<const Vector3Stamped>> angular_velocities;
  for (std::int64_t stamp_ns = -33 * ms; stamp_ns <= 120 * ms; stamp_ns += 20 * ms) {
    auto twist = std::make_shared<TwistWithCovarianceStamped>();
    twist->header.stamp = to_stamp(stamp_ns);
    twist->twist.twist.linear.x = 15.0 + 1e-9 * static_cast<double>(stamp_ns);
    twist->twist.twist.angular.z = 0.3;
    twists.push_back(twist);
  }
  for (std::int64_t stamp_ns = -37 * ms; use_imu && stamp_ns <= 120 * ms; stamp_ns += 10 * ms) {
    auto sample = std::make_shared<Vector3Stamped>();
    sample->header.stamp = to_stamp(stamp_ns);
    sample->vector.x = 0.02;
    sample->vector.y = -0.03;
    sample->vector.z = 0.3 + 2e-9 * static_cast<double>(stamp_ns);
    angular_velocities.push_back(sample);
  }

  Queues queues;
  detail::prepare_queue_update(queues.twists, twists, 100U, header_stamp_ns);
  detail::prepare_queue_update(queues.angular_velocities, angular_velocities, 100U, header_stamp_ns);
  for (const auto & twist : twists) queues.twists.push_back(*twist);
  for (const auto & sample : angular_velocities) queues.angular_velocities.push_back(*sample);
  return queues;
}

/// One revolution of a spinning lidar over 90 ms, column by column, which is in time order.
std::vector<InputPointType> make_points(const int ring_count, const int column_count)
{
  std::vector<InputPointType> points;
  points.reserve(static_cast<std::size_t>(ring_count) * column_count);
  for (int column = 0; column < column_count; ++column) {
    for (int ring = 0; ring < ring_count; ++ring) {
      const auto index = static_cast<std::uint32_t>(column * ring_count + ring);
      const double azimuth = 2.0 * M_PI * column / column_count;
      const double elevation = (-25.0 + 40.0 * ring / ring_count) * M_PI / 180.0;
      const double range = 5.0 + 115.0 * static_cast<double>((index * 2654435761U) >> 16U) / 65535.0;
      InputPointType point{};
      point.x = static_cast<float>(range * std::cos(elevation) * std::cos(azimuth));
      point.y = static_cast<float>(range * std::cos(elevation) * std::sin(azimuth));
      point.z = static_cast<float>(range * std::sin(elevation));
      point.channel = static_cast<std::uint16_t>(ring);
      point.azimuth = static_cast<float>(azimuth);
      point.distance = static_cast<float>(range);
      point.time_stamp = static_cast<std::uint32_t>(
        90.0 * ms * index / static_cast<double>(ring_count * column_count - 1));
      points.push_back(point);
    }
  }
  return points;
}

sensor_msgs::msg::PointCloud2 make_pointcloud(const std::vector<InputPointType> & points)
{
  sensor_msgs::msg::PointCloud2 cloud;
  cloud.header.frame_id = "lidar";
  cloud.header.stamp = to_stamp(0);
  cloud.fields = autoware::point_types::create_fields_point_xyzircaedt();
  cloud.height = 1;
  cloud.width = static_cast<std::uint32_t>(points.size());
  cloud.is_dense = true;
  cloud.point_step = sizeof(InputPointType);
  cloud.row_step = cloud.width * cloud.point_step;
  cloud.data.resize(cloud.row_step);
  std::memcpy(cloud.data.data(), points.data(), cloud.data.size());
  return cloud;
}

struct Statistics
{
  double median_us{0.0};
  double p90_us{0.0};
};

Statistics summarize(std::vector<double> & durations_us)
{
  std::sort(durations_us.begin(), durations_us.end());
  return {durations_us[durations_us.size() / 2], durations_us[durations_us.size() * 9 / 10]};
}

double microseconds(const Clock::time_point start, const Clock::time_point end)
{
  return std::chrono::duration<double, std::micro>(end - start).count();
}

struct StageLatency
{
  Statistics host;   // preparing the motion on the host, including the start of its copy
  Statistics total;  // that plus the kernel, until the points are done
};

/// The undistortion alone, on points in ring order: `process()` sorts them by ring before it.
StageLatency measure_stage(
  std::vector<InputPointType> points, const Queues & queues, const bool is_3d,
  [[maybe_unused]] const bool use_imu, const int run_count)
{
  std::stable_sort(points.begin(), points.end(), [](const auto & lhs, const auto & rhs) {
    return lhs.channel < rhs.channel;
  });
  const int point_count = static_cast<int>(points.size());
  const thrust::device_vector<InputPointType> pristine(points.begin(), points.end());
  thrust::device_vector<InputPointType> working(points.size());
  thrust::device_vector<std::uint8_t> mismatch_mask(points.size());
  auto * const point_data = thrust::raw_pointer_cast(working.data());
  auto * const mask_data = thrust::raw_pointer_cast(mismatch_mask.data());

  constexpr int threads_per_block = 256;
  const int blocks_per_grid = (point_count + threads_per_block - 1) / threads_per_block;
  cudaStream_t stream{};
  check(cudaStreamCreate(&stream));

#ifdef USES_TWIST_STRUCTS
  thrust::device_vector<TwistStruct2D> device_2d(200);
  thrust::device_vector<TwistStruct3D> device_3d(200);
#else
  using autoware::pointcloud_preprocessor::motion_table::max_bin_count;
  std::vector<MotionBin2D> host_2d;
  std::vector<MotionBin3D> host_3d;
  thrust::device_vector<MotionBin2D> device_2d(max_bin_count);
  thrust::device_vector<MotionBin3D> device_3d(max_bin_count);
#endif

  std::vector<double> host_us;
  std::vector<double> total_us;
  for (int run = 0; run < warm_up_count + run_count; ++run) {
    check(cudaMemcpyAsync(
      point_data, thrust::raw_pointer_cast(pristine.data()), points.size() * sizeof(InputPointType),
      cudaMemcpyDeviceToDevice, stream));
    check(cudaStreamSynchronize(stream));

    const auto start = Clock::now();
#ifdef USES_TWIST_STRUCTS
    const std::size_t count =
      is_3d ? setupTwist3DStructs(
                queues.twists, queues.angular_velocities, header_stamp_ns, 0U, device_3d, stream)
            : setupTwist2DStructs(
                queues.twists, queues.angular_velocities, header_stamp_ns, 0U, device_2d, stream);
    const auto motion_argument = static_cast<int>(count);
#else
    const std::uint32_t motion_argument =
      is_3d ? setupMotionBins3D(
                queues.twists, queues.angular_velocities, use_imu, header_stamp_ns, host_3d,
                device_3d, stream)
            : setupMotionBins2D(
                queues.twists, queues.angular_velocities, use_imu, header_stamp_ns, host_2d,
                device_2d, stream);
#endif
    const auto host_done = Clock::now();
    if (is_3d) {
      undistort3DLaunch(
        point_data, point_count, thrust::raw_pointer_cast(device_3d.data()), motion_argument,
        mask_data, threads_per_block, blocks_per_grid, stream);
    } else {
      undistort2DLaunch(
        point_data, point_count, thrust::raw_pointer_cast(device_2d.data()), motion_argument,
        mask_data, threads_per_block, blocks_per_grid, stream);
    }
    check(cudaStreamSynchronize(stream));
    const auto end = Clock::now();

    if (run >= warm_up_count) {
      host_us.push_back(microseconds(start, host_done));
      total_us.push_back(microseconds(start, end));
    }
  }
  check(cudaStreamDestroy(stream));
  return {summarize(host_us), summarize(total_us)};
}

/// The whole of `process()`, from the pointcloud in host memory to the output on the device, with
/// a crop box and the ring outlier filter.
Statistics measure_process(
  const std::vector<InputPointType> & points, const Queues & queues, const bool is_3d,
  [[maybe_unused]] const bool use_imu, const int run_count)
{
  PreprocessorCapacity capacity;
  capacity.max_input_point_count = points.size();
#ifdef USES_TWIST_STRUCTS
  capacity.max_twist_struct_count = 200;
#endif
  CudaPointcloudPreprocessor preprocessor(
    capacity, CudaPointcloudPreprocessor::OutputPointFormat::XYZIRC);
  CropBoxParameters crop_box{};
  crop_box.min_x = -2.0F;
  crop_box.max_x = 6.0F;
  crop_box.min_y = -2.0F;
  crop_box.max_y = 2.0F;
  crop_box.min_z = -1.0F;
  crop_box.max_z = 4.0F;
  crop_box.negative = true;
  preprocessor.setCropBoxParameters({crop_box});
  RingOutlierFilterParameters ring_outlier_parameters{};
  ring_outlier_parameters.distance_ratio = 1.03F;
  ring_outlier_parameters.object_length_threshold = 0.05F;
  preprocessor.setRingOutlierFilterParameters(ring_outlier_parameters);
  preprocessor.setRingOutlierFilterActive(true);
  preprocessor.setUndistortionType(
    is_3d ? CudaPointcloudPreprocessor::UndistortionType::Undistortion3D
          : CudaPointcloudPreprocessor::UndistortionType::Undistortion2D);
#ifndef USES_TWIST_STRUCTS
  preprocessor.setUseImu(use_imu);
#endif

  const auto cloud = make_pointcloud(points);
  geometry_msgs::msg::TransformStamped transform;
  transform.transform.translation.x = 0.9;
  transform.transform.translation.z = 2.0;
  transform.transform.rotation.z = std::sqrt(0.5);
  transform.transform.rotation.w = std::sqrt(0.5);

  std::vector<double> durations_us;
  for (int run = 0; run < warm_up_count + run_count; ++run) {
    const auto start = Clock::now();
#ifdef USES_TWIST_STRUCTS
    const auto output =
      preprocessor.process(cloud, transform, queues.twists, queues.angular_velocities, 0U);
#else
    const auto output =
      preprocessor.process(cloud, transform, queues.twists, queues.angular_velocities);
#endif
    const auto end = Clock::now();
    if (preprocessor.getProcessingStats().mismatch_count != 0) {
      throw std::runtime_error("the motion samples do not cover the pointcloud");
    }
    preprocessor.preallocateOutput();
    if (run >= warm_up_count) durations_us.push_back(microseconds(start, end));
  }
  return summarize(durations_us);
}
}  // namespace

int main(int argc, char ** argv)
{
  std::string label = "unlabelled";
  std::string output_path = "/dev/stdout";
  int run_count = 300;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string option = argv[i];
    if (option == "--label") label = argv[i + 1];
    if (option == "--out") output_path = argv[i + 1];
    if (option == "--runs") run_count = std::stoi(argv[i + 1]);
  }

  std::string rows;
  for (const auto & [ring_count, column_count] : {std::pair{128, 1800}, std::pair{32, 1125}}) {
    const auto points = make_points(ring_count, column_count);
    for (const bool use_imu : {true, false}) {
      const auto queues = make_queues(use_imu);
      for (const bool is_3d : {false, true}) {
        const auto stage = measure_stage(points, queues, is_3d, use_imu, run_count);
        const auto process = measure_process(points, queues, is_3d, use_imu, run_count);
        char row[512];
        std::snprintf(
          row, sizeof(row),
          "{\"points\": %zu, \"imu\": %s, \"type\": \"%s\", \"host_us\": %.2f, "
          "\"host_p90_us\": %.2f, \"stage_us\": %.2f, \"stage_p90_us\": %.2f, "
          "\"process_us\": %.2f, \"process_p90_us\": %.2f}",
          points.size(), use_imu ? "true" : "false", is_3d ? "3D" : "2D", stage.host.median_us,
          stage.host.p90_us, stage.total.median_us, stage.total.p90_us, process.median_us,
          process.p90_us);
        std::fprintf(stderr, "%s\n", row);
        rows += (rows.empty() ? "\n    " : ",\n    ") + std::string(row);
      }
    }
  }
  std::ofstream(output_path) << "{\n  \"label\": \"" << label << "\",\n  \"runs\": " << run_count
                             << ",\n  \"latency\": [" << rows << "\n  ]\n}\n";
  return 0;
}
