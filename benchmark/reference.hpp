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

#ifndef REFERENCE_HPP_
#define REFERENCE_HPP_

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

/// The exact ego motion that a set of motion samples describes, in double precision and with no
/// code shared with the distortion corrector.
///
/// The sample policy is the documented one of the corrector: the velocity at a time `t` is that of
/// the first sample stamped at or after `t`, or of the last sample if there is none. The velocity
/// is therefore constant between two sample stamps, and the pose over such an interval is the
/// exponential of a constant twist, which has a closed form. Whether a sample is close enough to
/// count is not modelled: the scenarios keep every point within reach of its samples.
namespace reference
{

struct Sample
{
  std::int64_t stamp_ns;  // relative to the header stamp of the pointcloud
  Eigen::Vector3d value;
};

/// exp of the twist (linear, angular), held for `dt` seconds, in the body frame.
inline Eigen::Isometry3d exp_twist(
  const Eigen::Vector3d & linear, const Eigen::Vector3d & angular, const double dt)
{
  const Eigen::Vector3d phi = angular * dt;
  const double theta = phi.norm();

  Eigen::Matrix3d hat;
  hat << 0.0, -phi.z(), phi.y(), phi.z(), 0.0, -phi.x(), -phi.y(), phi.x(), 0.0;

  // Coefficients of the rotation and of the left Jacobian, with their series near zero
  double a = 1.0 - theta * theta / 6.0;          // sin(theta) / theta
  double b = 0.5 - theta * theta / 24.0;         // (1 - cos(theta)) / theta^2
  double c = 1.0 / 6.0 - theta * theta / 120.0;  // (theta - sin(theta)) / theta^3
  if (theta > 1e-4) {
    a = std::sin(theta) / theta;
    b = (1.0 - std::cos(theta)) / (theta * theta);
    c = (theta - std::sin(theta)) / (theta * theta * theta);
  }

  const Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity() + a * hat + b * hat * hat;
  const Eigen::Matrix3d jacobian = Eigen::Matrix3d::Identity() + b * hat + c * hat * hat;

  Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
  transform.linear() = rotation;
  transform.translation() = jacobian * linear * dt;
  return transform;
}

class Motion
{
public:
  /// `linear` and `angular` must each be sorted by stamp and non-empty. With `is_planar`, only the
  /// linear velocity along x and the angular velocity around z are used, as in the 2D corrector.
  Motion(std::vector<Sample> linear, std::vector<Sample> angular, const bool is_planar)
  : linear_(std::move(linear)), angular_(std::move(angular)), is_planar_(is_planar)
  {
    // The velocity can only change at a sample stamp
    for (const auto & sample : linear_) breaks_ns_.push_back(sample.stamp_ns);
    for (const auto & sample : angular_) breaks_ns_.push_back(sample.stamp_ns);
    breaks_ns_.push_back(0);
    std::sort(breaks_ns_.begin(), breaks_ns_.end());
    breaks_ns_.erase(std::unique(breaks_ns_.begin(), breaks_ns_.end()), breaks_ns_.end());
    breaks_ns_.erase(breaks_ns_.begin(), std::lower_bound(breaks_ns_.begin(), breaks_ns_.end(), 0));

    poses_.push_back(Eigen::Isometry3d::Identity());
    for (std::size_t i = 0; i + 1 < breaks_ns_.size(); ++i) {
      poses_.push_back(poses_.back() * step(breaks_ns_[i], breaks_ns_[i + 1]));
    }
  }

  /// The pose of the base frame at `time_ns` after the header stamp, in the base frame at the
  /// header stamp. A point seen at that time is undistorted by applying this pose to it.
  [[nodiscard]] Eigen::Isometry3d pose_at(const std::int64_t time_ns) const
  {
    const auto it = std::upper_bound(breaks_ns_.begin(), breaks_ns_.end(), time_ns);
    const std::size_t index = static_cast<std::size_t>(it - breaks_ns_.begin()) - 1;
    return poses_[index] * step(breaks_ns_[index], time_ns);
  }

private:
  static const Sample & sample_at(const std::vector<Sample> & samples, const std::int64_t time_ns)
  {
    const auto it = std::lower_bound(
      samples.begin(), samples.end(), time_ns,
      [](const Sample & sample, const std::int64_t time) { return sample.stamp_ns < time; });
    return it != samples.end() ? *it : samples.back();
  }

  /// The motion from `start_ns` to `end_ns`, between which no sample is stamped.
  [[nodiscard]] Eigen::Isometry3d step(const std::int64_t start_ns, const std::int64_t end_ns) const
  {
    if (end_ns <= start_ns) return Eigen::Isometry3d::Identity();

    // Every time in (start, end] takes its velocity from the first sample at or after `end`
    Eigen::Vector3d linear = sample_at(linear_, end_ns).value;
    Eigen::Vector3d angular = sample_at(angular_, end_ns).value;
    if (is_planar_) {
      linear = Eigen::Vector3d(linear.x(), 0.0, 0.0);
      angular = Eigen::Vector3d(0.0, 0.0, angular.z());
    }
    return exp_twist(linear, angular, 1e-9 * static_cast<double>(end_ns - start_ns));
  }

  std::vector<Sample> linear_;
  std::vector<Sample> angular_;
  bool is_planar_;
  std::vector<std::int64_t> breaks_ns_;
  std::vector<Eigen::Isometry3d> poses_;  // at each of `breaks_ns_`
};

}  // namespace reference

#endif  // REFERENCE_HPP_
