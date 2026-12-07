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

#ifndef AUTOWARE__IMU_CORRECTOR__TYPED_LINEAR_ALGEBRA_HPP_
#define AUTOWARE__IMU_CORRECTOR__TYPED_LINEAR_ALGEBRA_HPP_

#include <fcarouge/kalman.hpp>
#include <fcarouge/sparse_linear_algebra.hpp>
#include <fcarouge/typed_linear_algebra.hpp>

#include <mp-units/framework/quantity.h>
#include <mp-units/systems/si.h>

#include <concepts>
#include <cstddef>
#include <type_traits>

// The adapter of the Kalman filter library to typed matrices of mp-units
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

// The type of the quotient of two column vectors, a Jacobian such as the state
// transition or the output model, which the Kalman filter library deduces by
// division: declared only, never evaluated.
template <typename Type, auto Lhs, auto Rhs>
  requires(Lhs.columns == 1 && Rhs.columns == 1 && Rhs.rows > 1)
auto operator/(const sparse_matrix<Type, Lhs> &, const sparse_matrix<Type, Rhs> &)
  -> sparse_matrix<Type, sparse::dense<Lhs.rows, Rhs.rows>>;
}  // namespace fcarouge

// A typed matrix of quantities is never a quantity's representation: without
// this, `quantity * typed_matrix` tests the matrix as a representation.
template <typename Matrix, typename RowIndexes, typename ColumnIndexes>
inline constexpr bool
  mp_units::disable_representation<fcarouge::typed_matrix<Matrix, RowIndexes, ColumnIndexes>>{true};

namespace fcarouge::kalman_filter::internal
{
// The transposes: of a sparse storage, through its free transposed(); of a
// typed matrix, its storage's with the indexes exchanged; of a quantity, itself.
template <typename Type, auto Pattern>
struct transposes<sparse_matrix<Type, Pattern>>
{
  [[nodiscard]] static constexpr auto operator()(const sparse_matrix<Type, Pattern> & value)
  {
    return transposed(value);
  }
};

template <typename Matrix, typename RowIndexes, typename ColumnIndexes>
struct transposes<typed_matrix<Matrix, RowIndexes, ColumnIndexes>>
{
  [[nodiscard]] static constexpr auto operator()(
    const typed_matrix<Matrix, RowIndexes, ColumnIndexes> & value)
  {
    return typed_matrix<evaluate<transpose<Matrix>>, ColumnIndexes, RowIndexes>{t(value.data())};
  }
};

template <auto Reference, typename Representation>
struct transposes<mp_units::quantity<Reference, Representation>>
{
  [[nodiscard]] static constexpr auto operator()(
    const mp_units::quantity<Reference, Representation> & value)
  {
    return value;
  }
};

// The zero and one: of a sparse storage, zero initialized and ones on its
// stored diagonal; of a typed matrix, of its storage; of a quantity, in its unit.
template <typename Type, auto Pattern>
inline constexpr sparse_matrix<Type, Pattern> zero<sparse_matrix<Type, Pattern>>{};

template <typename Type, auto Pattern>
inline constexpr sparse_matrix<Type, Pattern> one<sparse_matrix<Type, Pattern>>{[] {
  sparse_matrix<Type, Pattern> value;
  for (std::size_t i{0}; i < Pattern.rows && i < Pattern.columns; ++i) {
    if (Pattern.stores(i, i)) {
      value.data()[Pattern.index_of(i, i)] = Type{1};
    }
  }
  return value;
}()};

template <typename Matrix, typename RowIndexes, typename ColumnIndexes>
inline constexpr typed_matrix<Matrix, RowIndexes, ColumnIndexes>
  zero<typed_matrix<Matrix, RowIndexes, ColumnIndexes>>{zero<Matrix>};

template <typename Matrix, typename RowIndexes, typename ColumnIndexes>
inline constexpr typed_matrix<Matrix, RowIndexes, ColumnIndexes>
  one<typed_matrix<Matrix, RowIndexes, ColumnIndexes>>{one<Matrix>};

template <typename Representation, auto Reference>
inline constexpr mp_units::quantity<Reference, Representation>
  one<mp_units::quantity<Reference, Representation>>{Representation{1}, Reference};
}  // namespace fcarouge::kalman_filter::internal

namespace autoware::imu_corrector::typed
{
template <auto Reference>
using Quantity = mp_units::quantity<Reference, double>;

template <typename... Types>
using Vector = fcarouge::typed_column_vector<
  fcarouge::sparse_matrix<double, fcarouge::sparse::dense<sizeof...(Types), 1>>, Types...>;

template <typename Rows, typename Columns>
using Matrix = fcarouge::typed_matrix<
  fcarouge::sparse_matrix<double, fcarouge::sparse::dense<Rows::rows, Columns::rows>>,
  typename Rows::row_indexes, typename Columns::row_indexes>;

template <typename Typed, std::size_t Row, std::size_t Column = 0>
using Element = fcarouge::tla::element_at<Typed, Row, Column>;
}  // namespace autoware::imu_corrector::typed

#endif  // AUTOWARE__IMU_CORRECTOR__TYPED_LINEAR_ALGEBRA_HPP_
