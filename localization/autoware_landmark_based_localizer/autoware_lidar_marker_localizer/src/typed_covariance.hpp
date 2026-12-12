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

#include <fcarouge/sparse_linear_algebra.hpp>
#include <fcarouge/typed_linear_algebra.hpp>

#include <mp-units/framework/quantity.h>
#include <mp-units/systems/si.h>

#include <array>
#include <concepts>
#include <cstddef>
#include <type_traits>
#include <utility>

// The adapter of the typed linear algebra library to typed matrices of mp-units
// quantities over dense sparse-linear-algebra storage, for this package.
namespace fcarouge
{
// A quantity element is stored as its numerical value in its own unit, and a
// stored value is read back as a quantity of that unit.
template <typename To, mp_units::Quantity From>
struct element_caster<To, From>
{
  [[nodiscard]] static constexpr auto operator()(From value) -> To
  {
    static_assert(std::same_as<typename From::rep, std::remove_cvref_t<To>>);
    return value.numerical_value_in(From::unit);
  }
};

template <mp_units::Quantity To, typename From>
struct element_caster<To, From>
{
  [[nodiscard]] static constexpr auto operator()(From value) -> To
  {
    static_assert(std::same_as<typename To::rep, std::remove_cvref_t<From>>);
    return value * To::reference;
  }
};

// A quantity reference cannot be materialized out of a stored number: a
// reference read yields the quantity by value.
template <mp_units::Quantity To, typename From>
struct element_caster<To &, From &>
{
  [[nodiscard]] static constexpr auto operator()(From value) -> const To
  {
    static_assert(std::same_as<typename To::rep, std::remove_cvref_t<From>>);
    return value * To::reference;
  }
};
}  // namespace fcarouge

// A typed matrix of quantities is never a quantity's representation: without
// this, `quantity * typed_matrix` tests the matrix as a representation.
template <typename Matrix, typename RowIndexes, typename ColumnIndexes>
inline constexpr bool
  mp_units::disable_representation<fcarouge::typed_matrix<Matrix, RowIndexes, ColumnIndexes>>{true};

namespace autoware::lidar_marker_localizer::typed
{
template <auto Reference>
using Quantity = mp_units::quantity<Reference, double>;

using Length = Quantity<mp_units::si::metre>;
using InverseLength = Quantity<mp_units::one / mp_units::si::metre>;
using Angle = Quantity<mp_units::si::radian>;

template <std::size_t Rows, std::size_t Columns>
using Dense = fcarouge::sparse_matrix<double, fcarouge::sparse::dense<Rows, Columns>>;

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

template <typename Typed, std::size_t Row, std::size_t Column>
using Element = fcarouge::tla::element_at<Typed, Row, Column>;

// The numerical value of an element, in its own unit, and its assignment: the
// boundary with the plain numbers of the messages and the parameters
template <std::size_t Row, std::size_t Column, typename Typed>
[[nodiscard]] constexpr double get(const Typed & matrix)
{
  return matrix.template at<Row, Column>().numerical_value_in(Element<Typed, Row, Column>::unit);
}

template <std::size_t Row, std::size_t Column, typename Typed>
constexpr void set(Typed & matrix, const double value)
{
  matrix.template at<Row, Column>(value * Element<Typed, Row, Column>::reference);
}

// Every element of a typed matrix by its row and column, in row-major order
template <typename Typed, typename Function>
constexpr void for_each_element(Function && function)
{
  [&]<std::size_t... Index>(std::index_sequence<Index...>) {
    (function.template operator()<Index / Typed::columns, Index % Typed::columns>(), ...);
  }(std::make_index_sequence<Typed::rows * Typed::columns>{});
}

// A covariance from the row-major numbers of a message or a parameter, in the
// units of its elements, and back
template <typename Typed>
[[nodiscard]] constexpr Typed from_row_major(
  const std::array<double, Typed::rows * Typed::columns> & values)
{
  Typed result{};
  for_each_element<Typed>([&]<std::size_t Row, std::size_t Column>() {
    set<Row, Column>(result, values[Row * Typed::columns + Column]);
  });
  return result;
}

template <typename Typed>
[[nodiscard]] constexpr std::array<double, Typed::rows * Typed::columns> to_row_major(
  const Typed & matrix)
{
  std::array<double, Typed::rows * Typed::columns> result{};
  for_each_element<Typed>([&]<std::size_t Row, std::size_t Column>() {
    result[Row * Typed::columns + Column] = get<Row, Column>(matrix);
  });
  return result;
}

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
