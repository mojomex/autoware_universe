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

// Accuracy and latency of the CPU distortion corrector of autoware_pointcloud_preprocessor.
//
// This file only uses the public interface of `DistortionCorrector2D` and `DistortionCorrector3D`,
// which is the same before and after the motion table, so it is compiled once against each
// version of the corrector (see CMakeLists.txt and run.sh). Every corrected point is compared with
// the exact motion of `reference.hpp`.

#include "reference.hpp"

#include <autoware/point_types/types.hpp>
#include <autoware/pointcloud_preprocessor/distortion_corrector/distortion_corrector.hpp>

#include <geometry_msgs/msg/transform_stamped.hpp>
#include <geometry_msgs/msg/twist_with_covariance_stamped.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/point_field.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace
{
using autoware::point_types::PointXYZIRCAEDT;
using autoware::pointcloud_preprocessor::AngleConversion;
using autoware::pointcloud_preprocessor::DistortionCorrector2D;
using autoware::pointcloud_preprocessor::DistortionCorrector3D;

// A stamp of the size that real pointclouds carry. `main` adds the points' time stamps to it in
// double precision, where it leaves a resolution of 238 ns.
constexpr std::int64_t header_stamp_ns = 1'700'000'000LL * 1'000'000'000LL;
constexpr std::int64_t ms = 1'000'000;

// ---------------------------------------------------------------------------------------------
// Inputs

struct Point
{
  Eigen::Vector3f position;  // in the frame of the pointcloud
  std::uint32_t time_ns;     // after the header stamp
  std::uint16_t ring;
};

struct Twist
{
  std::int64_t stamp_ns;  // after the header stamp
  Eigen::Vector3d linear;
  Eigen::Vector3d angular;
};

struct Motion
{
  std::vector<Twist> twists;
  std::vector<reference::Sample> angular_velocities;  // from the IMU, in the base frame
};

builtin_interfaces::msg::Time to_stamp(const std::int64_t offset_ns)
{
  const std::int64_t stamp_ns = header_stamp_ns + offset_ns;
  builtin_interfaces::msg::Time stamp;
  stamp.sec = static_cast<std::int32_t>(stamp_ns / 1'000'000'000LL);
  stamp.nanosec = static_cast<std::uint32_t>(stamp_ns % 1'000'000'000LL);
  return stamp;
}

sensor_msgs::msg::PointCloud2 make_pointcloud(
  const std::vector<Point> & points, const std::vector<std::size_t> & order,
  const std::string & frame_id)
{
  using sensor_msgs::msg::PointField;
  const auto field = [](const char * name, const std::size_t offset, const std::uint8_t datatype) {
    PointField point_field;
    point_field.name = name;
    point_field.offset = static_cast<std::uint32_t>(offset);
    point_field.datatype = datatype;
    point_field.count = 1;
    return point_field;
  };

  sensor_msgs::msg::PointCloud2 cloud;
  cloud.header.frame_id = frame_id;
  cloud.header.stamp = to_stamp(0);
  cloud.height = 1;
  cloud.width = static_cast<std::uint32_t>(points.size());
  cloud.fields = {
    field("x", offsetof(PointXYZIRCAEDT, x), PointField::FLOAT32),
    field("y", offsetof(PointXYZIRCAEDT, y), PointField::FLOAT32),
    field("z", offsetof(PointXYZIRCAEDT, z), PointField::FLOAT32),
    field("intensity", offsetof(PointXYZIRCAEDT, intensity), PointField::UINT8),
    field("return_type", offsetof(PointXYZIRCAEDT, return_type), PointField::UINT8),
    field("channel", offsetof(PointXYZIRCAEDT, channel), PointField::UINT16),
    field("azimuth", offsetof(PointXYZIRCAEDT, azimuth), PointField::FLOAT32),
    field("elevation", offsetof(PointXYZIRCAEDT, elevation), PointField::FLOAT32),
    field("distance", offsetof(PointXYZIRCAEDT, distance), PointField::FLOAT32),
    field("time_stamp", offsetof(PointXYZIRCAEDT, time_stamp), PointField::UINT32)};
  cloud.is_bigendian = false;
  cloud.is_dense = true;
  cloud.point_step = sizeof(PointXYZIRCAEDT);
  cloud.row_step = cloud.point_step * cloud.width;
  cloud.data.resize(cloud.row_step);

  auto * const out = reinterpret_cast<PointXYZIRCAEDT *>(cloud.data.data());
  for (std::size_t i = 0; i < order.size(); ++i) {
    const Point & point = points[order[i]];
    PointXYZIRCAEDT stored{};
    stored.x = point.position.x();
    stored.y = point.position.y();
    stored.z = point.position.z();
    stored.channel = point.ring;
    stored.azimuth = std::atan2(point.position.y(), point.position.x());
    stored.distance = point.position.norm();
    stored.time_stamp = point.time_ns;
    out[i] = stored;
  }
  return cloud;
}

geometry_msgs::msg::TransformStamped make_transform(
  const Eigen::Isometry3d & lidar_to_base, const bool is_lidar_frame)
{
  const Eigen::Quaterniond rotation(lidar_to_base.linear());
  geometry_msgs::msg::TransformStamped transform;
  transform.header.frame_id = "base_link";
  transform.child_frame_id = is_lidar_frame ? "lidar" : "base_link";
  transform.transform.translation.x = lidar_to_base.translation().x();
  transform.transform.translation.y = lidar_to_base.translation().y();
  transform.transform.translation.z = lidar_to_base.translation().z();
  transform.transform.rotation.x = rotation.x();
  transform.transform.rotation.y = rotation.y();
  transform.transform.rotation.z = rotation.z();
  transform.transform.rotation.w = rotation.w();
  return transform;
}

template <typename CorrectorT>
void insert_motion(CorrectorT & corrector, const Motion & motion)
{
  for (const auto & twist : motion.twists) {
    auto message = std::make_shared<geometry_msgs::msg::TwistWithCovarianceStamped>();
    message->header.stamp = to_stamp(twist.stamp_ns);
    message->header.frame_id = "base_link";
    message->twist.twist.linear.x = twist.linear.x();
    message->twist.twist.linear.y = twist.linear.y();
    message->twist.twist.linear.z = twist.linear.z();
    message->twist.twist.angular.x = twist.angular.x();
    message->twist.twist.angular.y = twist.angular.y();
    message->twist.twist.angular.z = twist.angular.z();
    corrector.insert_twist(message);
  }

  geometry_msgs::msg::TransformStamped imu_to_base;
  imu_to_base.header.frame_id = "base_link";
  imu_to_base.child_frame_id = "base_link";
  imu_to_base.transform.rotation.w = 1.0;
  corrector.set_imu_transform(imu_to_base);
  for (const auto & sample : motion.angular_velocities) {
    auto message = std::make_shared<sensor_msgs::msg::Imu>();
    message->header.stamp = to_stamp(sample.stamp_ns);
    message->header.frame_id = "base_link";
    message->angular_velocity.x = sample.value.x();
    message->angular_velocity.y = sample.value.y();
    message->angular_velocity.z = sample.value.z();
    corrector.insert_imu(message);
  }
}

reference::Motion make_reference(const Motion & motion, const bool use_imu, const bool is_planar)
{
  std::vector<reference::Sample> linear;
  std::vector<reference::Sample> angular;
  for (const auto & twist : motion.twists) {
    linear.push_back({twist.stamp_ns, twist.linear});
    angular.push_back({twist.stamp_ns, twist.angular});
  }
  if (use_imu) {
    angular = motion.angular_velocities;
  }
  return reference::Motion(linear, angular, is_planar);
}

// ---------------------------------------------------------------------------------------------
// Clouds

std::vector<std::size_t> identity_order(const std::size_t size)
{
  std::vector<std::size_t> order(size);
  std::iota(order.begin(), order.end(), 0);
  return order;
}

/// The ten points of the unit tests, 10 ms apart.
std::vector<Point> make_unit_test_points()
{
  const std::vector<Eigen::Vector3f> positions = {
    {0.0F, 0.0F, 0.0F},   {0.0F, 0.0F, 0.0F},   {10.0F, 0.0F, 1.0F},  {5.0F, -5.0F, 2.0F},
    {0.0F, -10.0F, 3.0F}, {-5.0F, -5.0F, 4.0F}, {-10.0F, 0.0F, 5.0F}, {-5.0F, 5.0F, -5.0F},
    {0.0F, 10.0F, -4.0F}, {5.0F, 5.0F, -3.0F}};
  std::vector<Point> points;
  for (std::size_t i = 0; i < positions.size(); ++i) {
    points.push_back({positions[i], static_cast<std::uint32_t>(i * 10 * ms), 0});
  }
  return points;
}

/// One revolution of a spinning lidar: `ring_count` rings by `column_count` columns over
/// `scan_ns`, stored column by column, which is in time order. All points of a column share its
/// time unless `stagger_rings` gives every point its own, in storage order. Ranges are
/// scattered over `min_range` to `max_range`, without any structure in time.
std::vector<Point> make_scan(
  const std::size_t ring_count, const std::size_t column_count, const std::int64_t scan_ns,
  const float min_range, const float max_range, const bool stagger_rings)
{
  std::vector<Point> points;
  points.reserve(ring_count * column_count);
  const std::size_t point_count = ring_count * column_count;
  for (std::size_t column = 0; column < column_count; ++column) {
    for (std::size_t ring = 0; ring < ring_count; ++ring) {
      const std::size_t index = column * ring_count + ring;
      const double time_fraction =
        stagger_rings ? static_cast<double>(index) / static_cast<double>(point_count - 1)
                      : static_cast<double>(column) / static_cast<double>(column_count);
      const double azimuth =
        2.0 * M_PI * static_cast<double>(column) / static_cast<double>(column_count);
      const double elevation =
        (-25.0 + 40.0 * static_cast<double>(ring) / static_cast<double>(ring_count)) * M_PI / 180.0;
      const double scatter =
        static_cast<double>((static_cast<std::uint32_t>(index) * 2654435761U) >> 16U) / 65535.0;
      const double range = min_range + (max_range - min_range) * scatter;

      Point point;
      point.position =
        Eigen::Vector3d(
          range * std::cos(elevation) * std::cos(azimuth),
          range * std::cos(elevation) * std::sin(azimuth), range * std::sin(elevation))
          .cast<float>();
      point.time_ns =
        static_cast<std::uint32_t>(std::llround(time_fraction * static_cast<double>(scan_ns)));
      point.ring = static_cast<std::uint16_t>(ring);
      points.push_back(point);
    }
  }
  return points;
}

/// 230,400 points with distinct, ascending times over 90 ms.
std::vector<Point> make_dense_points()
{
  return make_scan(128, 1800, 90 * ms, 5.0F, 120.0F, true);
}

/// The order that stores a column-major scan ring by ring.
std::vector<std::size_t> ring_by_ring_order(
  const std::size_t ring_count, const std::size_t column_count)
{
  std::vector<std::size_t> order;
  order.reserve(ring_count * column_count);
  for (std::size_t ring = 0; ring < ring_count; ++ring) {
    for (std::size_t column = 0; column < column_count; ++column) {
      order.push_back(column * ring_count + ring);
    }
  }
  return order;
}

std::vector<std::size_t> reversed_order(const std::size_t size)
{
  auto order = identity_order(size);
  std::reverse(order.begin(), order.end());
  return order;
}

// ---------------------------------------------------------------------------------------------
// Motions

/// The twists of the unit tests: 6 samples, 24 ms apart from 5 ms before the header stamp, each
/// 2 m/s and 0.01 rad/s above the one before.
Motion make_unit_test_motion()
{
  Motion motion;
  for (int i = 0; i < 6; ++i) {
    motion.twists.push_back(
      {(-5 + 24 * i) * ms, Eigen::Vector3d(10.0 + 2.0 * i, 0.0, 0.0),
       Eigen::Vector3d(0.0, 0.0, 0.02 + 0.01 * i)});
  }
  return motion;
}

/// Braking at 8 m/s^2 from 30 m/s at the header stamp. The twist is sampled at 50 Hz, with a
/// sample `phase_ns` after the header stamp, and reports the true speed at its stamp.
Motion make_braking_motion(const std::int64_t phase_ns)
{
  Motion motion;
  for (int i = -2; i <= 8; ++i) {
    const std::int64_t stamp_ns = phase_ns + i * 20 * ms;
    const double speed = 30.0 - 8.0 * 1e-9 * static_cast<double>(stamp_ns);
    motion.twists.push_back({stamp_ns, Eigen::Vector3d(speed, 0.0, 0.0), Eigen::Vector3d::Zero()});
  }
  return motion;
}

/// Turning into a curve at 15 m/s: the yaw rate rises by 2 rad/s^2 from 0.3 rad/s, with some roll
/// and pitch rate. The twist is sampled at 50 Hz and the IMU at 100 Hz, both reporting the true
/// rates at their stamps.
Motion make_turning_motion()
{
  const auto angular_at = [](const std::int64_t stamp_ns) {
    const double t = 1e-9 * static_cast<double>(stamp_ns);
    return Eigen::Vector3d(0.02 + 0.5 * t, -0.03 + 0.3 * t, 0.3 + 2.0 * t);
  };

  Motion motion;
  for (int i = -2; i <= 8; ++i) {
    const std::int64_t stamp_ns = 7 * ms + i * 20 * ms;
    motion.twists.push_back({stamp_ns, Eigen::Vector3d(15.0, 0.0, 0.0), angular_at(stamp_ns)});
  }
  for (int i = -2; i <= 16; ++i) {
    const std::int64_t stamp_ns = 3 * ms + i * 10 * ms;
    motion.angular_velocities.push_back({stamp_ns, angular_at(stamp_ns)});
  }
  return motion;
}

/// The motion of autowarefoundation/autoware_universe#13631: a constant 8.33 m/s and 0.3 rad/s,
/// with a twist every 10 ms. As on a vehicle, the twists are not aligned with the pointcloud:
/// they are stamped 5 ms after every full 10 ms.
Motion make_constant_motion()
{
  Motion motion;
  for (int i = -2; i <= 20; ++i) {
    motion.twists.push_back(
      {5 * ms + i * 10 * ms, Eigen::Vector3d(8.33, 0.0, 0.0), Eigen::Vector3d(0.0, 0.0, 0.3)});
  }
  return motion;
}

// ---------------------------------------------------------------------------------------------
// Accuracy

struct Accuracy
{
  double max_error_m{0.0};
  double mean_error_m{0.0};
  std::uint32_t time_of_max_ns{0};
  // What is left of the reference itself after rounding it to the float32 of the pointcloud
  double float_floor_m{0.0};
  int mismatch_count{0};
};

template <typename CorrectorT>
Accuracy measure_accuracy(
  const std::vector<Point> & points, const std::vector<std::size_t> & order, const Motion & motion,
  const bool use_imu, const bool is_planar)
{
  CorrectorT corrector;
  insert_motion(corrector, motion);
  auto cloud = make_pointcloud(points, order, "base_link");
  corrector.undistort_pointcloud(
    use_imu, std::nullopt, make_transform(Eigen::Isometry3d::Identity(), false), cloud);

  const reference::Motion exact = make_reference(motion, use_imu, is_planar);
  const auto * const corrected = reinterpret_cast<const PointXYZIRCAEDT *>(cloud.data.data());

  Accuracy accuracy;
  double error_sum = 0.0;
  for (std::size_t i = 0; i < order.size(); ++i) {
    const Point & point = points[order[i]];
    const Eigen::Vector3d expected = exact.pose_at(point.time_ns) * point.position.cast<double>();
    const Eigen::Vector3d actual(corrected[i].x, corrected[i].y, corrected[i].z);

    const double error = (actual - expected).norm();
    error_sum += error;
    if (error > accuracy.max_error_m) {
      accuracy.max_error_m = error;
      accuracy.time_of_max_ns = point.time_ns;
    }
    accuracy.float_floor_m =
      std::max(accuracy.float_floor_m, (expected.cast<float>().cast<double>() - expected).norm());
  }
  accuracy.mean_error_m = error_sum / static_cast<double>(order.size());
  accuracy.mismatch_count = corrector.get_timestamp_mismatch_count();
  return accuracy;
}

// ---------------------------------------------------------------------------------------------
// Latency

struct Latency
{
  double median_ms{0.0};
  double min_ms{0.0};
  double p90_ms{0.0};
};

template <typename CorrectorT>
Latency measure_latency(
  const std::vector<Point> & points, const std::vector<std::size_t> & order, const Motion & motion,
  const bool is_lidar_frame, const bool update_azimuth, const int run_count)
{
  // A lidar on the roof, turned by 90 degrees and slightly tilted
  Eigen::Isometry3d lidar_to_base = Eigen::Isometry3d::Identity();
  lidar_to_base.translate(Eigen::Vector3d(0.9, 0.0, 2.0));
  lidar_to_base.rotate(
    Eigen::AngleAxisd(M_PI / 2.0, Eigen::Vector3d::UnitZ()) *
    Eigen::AngleAxisd(0.02, Eigen::Vector3d::UnitY()));
  const auto transform = make_transform(lidar_to_base, is_lidar_frame);
  const std::optional<AngleConversion> angle_conversion =
    update_azimuth ? std::optional<AngleConversion>(AngleConversion{}) : std::nullopt;

  CorrectorT corrector;
  insert_motion(corrector, motion);
  const auto cloud = make_pointcloud(points, order, is_lidar_frame ? "lidar" : "base_link");

  constexpr int warm_up_count = 5;
  std::vector<double> durations_ms;
  for (int run = 0; run < warm_up_count + run_count; ++run) {
    auto working_cloud = cloud;
    const auto start = std::chrono::steady_clock::now();
    corrector.undistort_pointcloud(true, angle_conversion, transform, working_cloud);
    const auto end = std::chrono::steady_clock::now();
    if (run >= warm_up_count) {
      durations_ms.push_back(std::chrono::duration<double, std::milli>(end - start).count());
    }
  }

  std::sort(durations_ms.begin(), durations_ms.end());
  Latency latency;
  latency.min_ms = durations_ms.front();
  latency.median_ms = durations_ms[durations_ms.size() / 2];
  latency.p90_ms = durations_ms[durations_ms.size() * 9 / 10];
  return latency;
}

// ---------------------------------------------------------------------------------------------
// Output

class JsonRows
{
public:
  void add(const std::string & row)
  {
    rows_ << (is_empty_ ? "\n    " : ",\n    ") << row;
    is_empty_ = false;
  }

  [[nodiscard]] std::string str() const { return "[" + rows_.str() + "\n  ]"; }

private:
  std::ostringstream rows_;
  bool is_empty_{true};
};

std::string accuracy_row(
  const std::string & scenario, const std::string & order, const std::size_t point_count,
  const std::string & corrector, const bool use_imu, const Accuracy & accuracy)
{
  char buffer[512];
  std::snprintf(
    buffer, sizeof(buffer),
    "{\"scenario\": \"%s\", \"order\": \"%s\", \"points\": %zu, \"corrector\": \"%s\", "
    "\"use_imu\": %s, \"max_error_mm\": %.6f, \"mean_error_mm\": %.6f, \"time_of_max_ms\": %.6f, "
    "\"float_floor_mm\": %.6f, \"mismatch_count\": %d}",
    scenario.c_str(), order.c_str(), point_count, corrector.c_str(), use_imu ? "true" : "false",
    1e3 * accuracy.max_error_m, 1e3 * accuracy.mean_error_m, 1e-6 * accuracy.time_of_max_ns,
    1e3 * accuracy.float_floor_m, accuracy.mismatch_count);
  return buffer;
}

std::string latency_row(
  const std::string & scenario, const std::string & order, const std::size_t point_count,
  const std::string & corrector, const Latency & latency)
{
  char buffer[512];
  std::snprintf(
    buffer, sizeof(buffer),
    "{\"case\": \"%s\", \"order\": \"%s\", \"points\": %zu, \"corrector\": \"%s\", "
    "\"median_ms\": %.4f, \"min_ms\": %.4f, \"p90_ms\": %.4f}",
    scenario.c_str(), order.c_str(), point_count, corrector.c_str(), latency.median_ms,
    latency.min_ms, latency.p90_ms);
  return buffer;
}

/// Runs `measure` for the 2D and the 3D corrector.
template <typename MeasureT>
void for_both_correctors(const MeasureT & measure)
{
  measure("2D", true, static_cast<DistortionCorrector2D *>(nullptr));
  measure("3D", false, static_cast<DistortionCorrector3D *>(nullptr));
}

}  // namespace

int main(int argc, char ** argv)
{
  std::string label = "unlabelled";
  std::string output_path;
  int run_count = 60;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string option = argv[i];
    if (option == "--label") label = argv[i + 1];
    if (option == "--out") output_path = argv[i + 1];
    if (option == "--runs") run_count = std::stoi(argv[i + 1]);
  }

  JsonRows accuracy_rows;
  const auto add_accuracy = [&accuracy_rows](
                              const std::string & scenario, const std::string & order_name,
                              const std::vector<Point> & points,
                              const std::vector<std::size_t> & order, const Motion & motion,
                              const bool use_imu) {
    for_both_correctors([&](const char * name, const bool is_planar, auto * corrector_type) {
      using CorrectorT = std::remove_pointer_t<decltype(corrector_type)>;
      const auto accuracy = measure_accuracy<CorrectorT>(points, order, motion, use_imu, is_planar);
      accuracy_rows.add(accuracy_row(scenario, order_name, order.size(), name, use_imu, accuracy));
      std::fprintf(
        stderr, "%-34s %-14s %s  max %10.4f mm  mean %10.4f mm\n", scenario.c_str(),
        order_name.c_str(), name, 1e3 * accuracy.max_error_m, 1e3 * accuracy.mean_error_m);
    });
  };

  // Accuracy on time-sorted clouds spanning 90 ms
  const auto unit_test_points = make_unit_test_points();
  const auto dense_points = make_dense_points();
  const auto dense_order = identity_order(dense_points.size());
  add_accuracy(
    "twist-steps", "sorted", unit_test_points, identity_order(unit_test_points.size()),
    make_unit_test_motion(), false);
  add_accuracy("twist-steps", "sorted", dense_points, dense_order, make_unit_test_motion(), false);
  for (const int phase_ms : {0, 5, 10, 15}) {
    add_accuracy(
      "braking-phase-" + std::to_string(phase_ms) + "ms", "sorted", dense_points, dense_order,
      make_braking_motion(phase_ms * ms), false);
  }
  add_accuracy("turning-imu", "sorted", dense_points, dense_order, make_turning_motion(), true);

  // The clouds of autowarefoundation/autoware_universe#13631, in three point orders
  for (const int scan_ms : {100, 70}) {
    const std::size_t ring_count = 16;
    const std::size_t column_count = 1024;
    const auto points = make_scan(ring_count, column_count, scan_ms * ms, 10.0F, 40.0F, false);
    const std::string scenario = "issue-13631-" + std::to_string(scan_ms) + "ms";
    add_accuracy(
      scenario, "sorted", points, identity_order(points.size()), make_constant_motion(), false);
    add_accuracy(
      scenario, "ring-by-ring", points, ring_by_ring_order(ring_count, column_count),
      make_constant_motion(), false);
    add_accuracy(
      scenario, "newest-first", points, reversed_order(points.size()), make_constant_motion(),
      false);
  }

  // Latency for the dense cloud, with a 50 Hz twist and a 100 Hz IMU
  JsonRows latency_rows;
  if (run_count > 0) {
    struct Case
    {
      const char * name;
      bool is_lidar_frame;
      bool update_azimuth;
    };
    const std::vector<Case> cases = {
      {"base frame", false, false},
      {"lidar frame", true, false},
      {"lidar frame, azimuth update", true, true}};
    const std::vector<std::pair<std::string, std::vector<std::size_t>>> orders = {
      {"sorted", dense_order}, {"ring-by-ring", ring_by_ring_order(128, 1800)}};

    for (const auto & [order_name, order] : orders) {
      for (const auto & latency_case : cases) {
        for_both_correctors([&](const char * name, bool /*is_planar*/, auto * corrector_type) {
          using CorrectorT = std::remove_pointer_t<decltype(corrector_type)>;
          const auto latency = measure_latency<CorrectorT>(
            dense_points, order, make_turning_motion(), latency_case.is_lidar_frame,
            latency_case.update_azimuth, run_count);
          latency_rows.add(latency_row(latency_case.name, order_name, order.size(), name, latency));
          std::fprintf(
            stderr, "%-34s %-14s %s  median %8.3f ms\n", latency_case.name, order_name.c_str(),
            name, latency.median_ms);
        });
      }
    }
  }

  std::ostringstream json;
  json << "{\n  \"label\": \"" << label << "\",\n  \"latency_runs\": " << run_count
       << ",\n  \"accuracy\": " << accuracy_rows.str() << ",\n  \"latency\": " << latency_rows.str()
       << "\n}\n";
  if (output_path.empty()) {
    std::cout << json.str();
  } else {
    std::ofstream(output_path) << json.str();
  }
  return 0;
}
