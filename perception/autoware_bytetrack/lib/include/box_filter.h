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

#pragma once

#include <fcarouge/kalman.hpp>
#include <fcarouge/sparse_linear_algebra.hpp>
#include <fcarouge/typed_linear_algebra.hpp>

#include <mp-units/framework.h>
#include <mp-units/systems/si.h>

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <type_traits>
#include <utility>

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
// typed matrix, its storage's with the indexes exchanged.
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

// The zero and one: of a sparse storage, zero initialized and ones on its
// stored diagonal; of a typed matrix, of its storage.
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
}  // namespace fcarouge::kalman_filter::internal

namespace autoware::bytetrack::typed
{
// Pixel counts along the image's columns and rows: both are counts, but adding
// a horizontal count to a vertical one is a defect.
inline constexpr struct pixel_x
: mp_units::quantity_spec<mp_units::dimensionless, mp_units::strict_kind>
{
} pixel_x;
inline constexpr struct pixel_y
: mp_units::quantity_spec<mp_units::dimensionless, mp_units::strict_kind>
{
} pixel_y;

// Their units, of the kinds above. Units rather than the references
// pixel_x[one] and pixel_y[one]: Clang 22 rejects a quantity of a named
// quantity specification, which Clang 20 and 21 accept.
inline constexpr struct horizontal_pixel final
: mp_units::named_unit<"px_x", mp_units::one, mp_units::kind_of<pixel_x>>
{
} horizontal_pixel;
inline constexpr struct vertical_pixel final
: mp_units::named_unit<"px_y", mp_units::one, mp_units::kind_of<pixel_y>>
{
} vertical_pixel;

template <auto Reference>
using Quantity = mp_units::quantity<Reference, double>;

using Duration = Quantity<mp_units::si::second>;
using HorizontalPixels = Quantity<horizontal_pixel>;
using VerticalPixels = Quantity<vertical_pixel>;
using HorizontalSpeed = Quantity<horizontal_pixel / mp_units::si::second>;
using VerticalSpeed = Quantity<vertical_pixel / mp_units::si::second>;

template <typename... Types>
using Vector = fcarouge::typed_column_vector<
  fcarouge::sparse_matrix<double, fcarouge::sparse::dense<sizeof...(Types), 1>>, Types...>;

// The covariance of two column vectors: elements of the products of their units
template <typename Rows, typename Columns>
using Matrix = fcarouge::typed_matrix<
  fcarouge::sparse_matrix<double, fcarouge::sparse::dense<Rows::rows, Columns::rows>>,
  typename Rows::row_indexes, typename Columns::row_indexes>;

// The Jacobian of a column vector by another: elements of the quotients of their units
template <typename To, typename From>
using Jacobian = fcarouge::kalman_filter::internal::evaluate<
  fcarouge::kalman_filter::internal::quotient<To, From>>;

template <typename Typed, std::size_t Row, std::size_t Column = 0>
using Element = fcarouge::tla::element_at<Typed, Row, Column>;

// A box, its top left corner and its size, as the detector gives it.
using Box = Vector<HorizontalPixels, VerticalPixels, HorizontalPixels, VerticalPixels>;

// The box and the rates of change of its four values.
using State = Vector<
  HorizontalPixels, VerticalPixels, HorizontalPixels, VerticalPixels, HorizontalSpeed,
  VerticalSpeed, HorizontalSpeed, VerticalSpeed>;

using StateCovariance = Matrix<State, State>;
using BoxCovariance = Matrix<Box, Box>;
using StateTransition = Jacobian<State, State>;
using Observation = Jacobian<Box, State>;

// The numerical value of an element, in its own unit, and its assignment: the
// boundary with the plain numbers of the detections and the parameters
template <std::size_t Row, std::size_t Column, typename Typed>
[[nodiscard]] constexpr double get(const Typed & matrix)
{
  return matrix.template at<Row, Column>().numerical_value_in(Element<Typed, Row, Column>::unit);
}

template <std::size_t Row, typename Typed>
[[nodiscard]] constexpr double get(const Typed & vector)
{
  return vector.template at<Row>().numerical_value_in(Element<Typed, Row>::unit);
}

template <std::size_t Row, std::size_t Column, typename Typed>
constexpr void set(Typed & matrix, const double value)
{
  matrix.template at<Row, Column>(value * Element<Typed, Row, Column>::reference);
}

template <std::size_t Row, typename Typed>
constexpr void set(Typed & vector, const double value)
{
  vector.template at<Row>(value * Element<Typed, Row>::reference);
}

// A diagonal matrix of plain numbers, each in the unit of its element
template <typename Typed, typename... Values>
[[nodiscard]] constexpr Typed diagonal(const Values... values)
{
  static_assert(sizeof...(Values) == Typed::rows && Typed::rows == Typed::columns);
  Typed result{};
  [&]<std::size_t... Index>(std::index_sequence<Index...>) {
    (set<Index, Index>(result, static_cast<double>(values...[Index])), ...);
  }(std::make_index_sequence<sizeof...(Values)>{});
  return result;
}

// Whether every element is finite
template <typename Typed>
[[nodiscard]] bool all_finite(const Typed & matrix)
{
  for (const double value : matrix.data().data()) {
    if (!std::isfinite(value)) {
      return false;
    }
  }
  return true;
}

// Whether a symmetric matrix is positive definite: its Cholesky factorization,
// on the numerical values, succeeds, as Eigen's LLT
template <typename Typed>
[[nodiscard]] bool positive_definite(const Typed & matrix)
{
  constexpr std::size_t size = Typed::rows;
  const auto values = matrix.data().data();
  std::array<double, size * size> lower{};
  for (std::size_t j = 0; j < size; ++j) {
    double pivot = values[j * size + j];
    for (std::size_t k = 0; k < j; ++k) {
      pivot -= lower[j * size + k] * lower[j * size + k];
    }
    if (!(pivot > 0.0)) {
      return false;
    }
    lower[j * size + j] = std::sqrt(pivot);
    for (std::size_t i = j + 1; i < size; ++i) {
      double value = values[i * size + j];
      for (std::size_t k = 0; k < j; ++k) {
        value -= lower[i * size + k] * lower[j * size + k];
      }
      lower[i * size + j] = value / lower[j * size + j];
    }
  }
  return true;
}

// The output model: the state's box
inline const Observation observation{[] {
  Observation h{};
  set<0, 0>(h, 1.0);
  set<1, 1>(h, 1.0);
  set<2, 2>(h, 1.0);
  set<3, 3>(h, 1.0);
  return h;
}()};

// A filter of a constant-velocity box in the simple form, (I - K H) P, as the
// former linear Kalman filter: F set by the elapsed time before each
// prediction, Q and R constant.
[[nodiscard]] inline auto make_box_filter()
{
  return fcarouge::kalman{
    fcarouge::state{State{}},
    fcarouge::output<Box>,
    fcarouge::estimate_uncertainty{StateCovariance{}},
    fcarouge::process_uncertainty{StateCovariance{}},
    fcarouge::output_uncertainty{BoxCovariance{}},
    fcarouge::output_model{observation},
    fcarouge::state_transition{fcarouge::kalman_filter::internal::one<StateTransition>},
    fcarouge::simple_form};
}

using BoxFilterBase = decltype(make_box_filter());

// A box tracked at constant velocity in the image. An update whose innovation
// covariance is not positive definite, or whose gain is not finite, leaves the
// estimate unchanged and is reported, as the former linear Kalman filter.
class BoxFilter
{
public:
  void init(
    const State & x, const StateCovariance & p, const StateCovariance & q, const BoxCovariance & r)
  {
    filter_.x(x);
    filter_.p(p);
    filter_.q(q);
    filter_.r(r);
  }

  [[nodiscard]] const State & x() const { return filter_.x(); }
  [[nodiscard]] const StateCovariance & p() const { return filter_.p(); }

  void predict(const Duration elapsed)
  {
    StateTransition f{fcarouge::kalman_filter::internal::one<StateTransition>};
    f.at<0, 4>(elapsed);
    f.at<1, 5>(elapsed);
    f.at<2, 6>(elapsed);
    f.at<3, 7>(elapsed);
    filter_.f(f);
    filter_.predict();
  }

  [[nodiscard]] bool update(const Box & y)
  {
    const State x{filter_.x()};
    const StateCovariance p{filter_.p()};
    filter_.update(y);
    if (!positive_definite(filter_.s()) || !all_finite(filter_.k())) {
      filter_.x(x);
      filter_.p(p);
      return false;
    }
    return true;
  }

private:
  BoxFilterBase filter_{make_box_filter()};
};
}  // namespace autoware::bytetrack::typed
