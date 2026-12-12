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

#include "typed_covariance.hpp"

#include <Eigen/Geometry>

#include <gtest/gtest.h>

#include <array>
#include <cstddef>

namespace autoware::lidar_marker_localizer
{
namespace
{
// A pose covariance with every element distinct, cross terms included
std::array<double, 36> pose_covariance()
{
  std::array<double, 36> values{};
  for (std::size_t row = 0; row < 6; ++row) {
    for (std::size_t column = 0; column < 6; ++column) {
      values[row * 6 + column] = row == column
                                   ? 0.04 * static_cast<double>(row + 1)
                                   : 1e-3 * static_cast<double>((row + 1) * (column + 1)) / 7.0;
    }
  }
  return values;
}

Eigen::Matrix3d rotation_matrix()
{
  return Eigen::Quaterniond(0.9, 0.1, -0.2, 0.37).normalized().toRotationMatrix();
}

typed::Rotation typed_rotation(const Eigen::Matrix3d & matrix)
{
  typed::Rotation rotation{};
  typed::for_each_element<typed::Rotation>([&]<std::size_t Row, std::size_t Column>() {
    typed::set<Row, Column>(rotation, matrix(Row, Column));
  });
  return rotation;
}
}  // namespace

// A pose covariance read from row-major numbers reads back the same numbers.
TEST(TypedCovariance, RoundTripsThroughRowMajorNumbers)
{
  const auto values = pose_covariance();
  EXPECT_EQ(typed::to_row_major(typed::from_row_major<typed::PoseCovariance>(values)), values);
}

// The position block rotates as the former Eigen product (R C) R^T, to
// rounding (Eigen's vectorized products round differently); the orientation
// block and the cross terms are kept as they are.
TEST(TypedCovariance, RotatesThePositionBlockAsBefore)
{
  const auto values = pose_covariance();
  const Eigen::Matrix3d rotation = rotation_matrix();
  Eigen::Matrix3d position;
  for (Eigen::Index row = 0; row < 3; ++row) {
    for (Eigen::Index column = 0; column < 3; ++column) {
      position(row, column) = values[row * 6 + column];
    }
  }
  const Eigen::Matrix3d rotated = rotation * position * rotation.transpose();

  const auto result = typed::to_row_major(
    typed::rotate_position(
      typed::from_row_major<typed::PoseCovariance>(values), typed_rotation(rotation)));
  for (std::size_t row = 0; row < 6; ++row) {
    for (std::size_t column = 0; column < 6; ++column) {
      if (row < 3 && column < 3) {
        EXPECT_NEAR(
          result[row * 6 + column],
          rotated(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)), 1e-16)
          << row << ", " << column;
      } else {
        EXPECT_EQ(result[row * 6 + column], values[row * 6 + column]) << row << ", " << column;
      }
    }
  }
}

// The z row and column are cleared but for the variance of the given deviation.
TEST(TypedCovariance, MakesZUncorrelated)
{
  const auto values = pose_covariance();
  const auto result = typed::to_row_major(
    typed::with_z_uncorrelated(
      typed::from_row_major<typed::PoseCovariance>(values),
      typed::Length{3.0 * mp_units::si::metre}));
  for (std::size_t row = 0; row < 6; ++row) {
    for (std::size_t column = 0; column < 6; ++column) {
      const double expected = row == 2 && column == 2   ? 9.0
                              : row == 2 || column == 2 ? 0.0
                                                        : values[row * 6 + column];
      EXPECT_EQ(result[row * 6 + column], expected) << row << ", " << column;
    }
  }
}
}  // namespace autoware::lidar_marker_localizer
