// Copyright 2026 The Autoware Contributors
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

#ifndef TYPED_COVARIANCE_HPP_
#define TYPED_COVARIANCE_HPP_

#include <autoware/typed_linear_algebra/typed_linear_algebra.hpp>

#include <tuple>

// The typed covariances of this package, over Autoware's adapter of the
// libraries
namespace autoware::lidar_marker_localizer::typed
{
using namespace autoware::typed_linear_algebra;  // NOLINT(build/namespaces)

using InverseLength = Quantity<mp_units::one / mp_units::si::metre>;

// The pose of the messages, x, y, z then roll, pitch, yaw, and its covariance:
// m², m·rad, and rad² blocks
using PoseIndexes = std::tuple<Length, Length, Length, Angle, Angle, Angle>;
using PoseCovariance = fcarouge::typed_matrix<Dense<6, 6>, PoseIndexes, PoseIndexes>;

// The position, its covariance in m², and a rotation of positions: elements
// of a length by a length, dimensionless
using PositionIndexes = std::tuple<Length, Length, Length>;
using PositionCovariance = fcarouge::typed_matrix<Dense<3, 3>, PositionIndexes, PositionIndexes>;
using Rotation = fcarouge::typed_matrix<
  Dense<3, 3>, PositionIndexes, std::tuple<InverseLength, InverseLength, InverseLength>>;

// The position block of a pose covariance, and its assignment
[[nodiscard]] constexpr PositionCovariance position_block(const PoseCovariance & pose)
{
  PositionCovariance result{};
  for_each_element<PositionCovariance>([&]<std::size_t Row, std::size_t Column>() {
    result.template at<Row, Column>(pose.template at<Row, Column>());
  });
  return result;
}

constexpr void set_position_block(PoseCovariance & pose, const PositionCovariance & position)
{
  for_each_element<PositionCovariance>([&]<std::size_t Row, std::size_t Column>() {
    pose.template at<Row, Column>(position.template at<Row, Column>());
  });
}

// The pose covariance with its position block rotated, R C R^T, in the order of
// the products of the former Eigen code: (R C) R^T. The orientation block and
// the cross terms are kept as they are, as before.
[[nodiscard]] constexpr PoseCovariance rotate_position(
  const PoseCovariance & covariance, const Rotation & rotation)
{
  PoseCovariance result{covariance};
  set_position_block(
    result, rotation * position_block(covariance) * fcarouge::transposed(rotation));
  return result;
}

// The pose covariance with the z row and column replaced: no correlation, and
// the variance of the given standard deviation
[[nodiscard]] constexpr PoseCovariance with_z_uncorrelated(
  const PoseCovariance & covariance, const Length z_stddev)
{
  PoseCovariance result{covariance};
  for_each_element<PoseCovariance>([&]<std::size_t Row, std::size_t Column>() {
    if constexpr (Row == 2 || Column == 2) {
      set<Row, Column>(result, 0.0);
    }
  });
  result.template at<2, 2>(z_stddev * z_stddev);
  return result;
}
}  // namespace autoware::lidar_marker_localizer::typed

#endif  // TYPED_COVARIANCE_HPP_
