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

#ifndef AUTOWARE__MULTI_OBJECT_TRACKER__TYPED_KALMAN_FILTER_HPP_
#define AUTOWARE__MULTI_OBJECT_TRACKER__TYPED_KALMAN_FILTER_HPP_

#include <fcarouge/kalman.hpp>
#include <fcarouge/sparse_linear_algebra.hpp>
#include <fcarouge/typed_linear_algebra.hpp>

#include <mp-units/framework/quantity.h>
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

namespace autoware::multi_object_tracker::typed
{
template <auto Reference>
using Quantity = mp_units::quantity<Reference, double>;

using Length = Quantity<mp_units::si::metre>;
using Angle = Quantity<mp_units::si::radian>;
using Speed = Quantity<mp_units::si::metre / mp_units::si::second>;
using AngularSpeed = Quantity<mp_units::si::radian / mp_units::si::second>;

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

// The numerical value of an element, in its own unit, and its assignment: the
// boundary with the plain numbers of the messages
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

// A column vector of plain numbers, each in the unit of its element
template <typename Typed, typename... Values>
[[nodiscard]] constexpr Typed from_values(const Values... values)
{
  static_assert(sizeof...(Values) == Typed::rows);
  Typed result{};
  [&]<std::size_t... Index>(std::index_sequence<Index...>) {
    (set<Index>(result, static_cast<double>(values...[Index])), ...);
  }(std::make_index_sequence<sizeof...(Values)>{});
  return result;
}

// The transpose of a typed matrix
template <typename Typed>
[[nodiscard]] constexpr auto transposed(const Typed & matrix)
{
  return fcarouge::kalman_filter::internal::transposes<Typed>{}(matrix);
}

// The identity of a Jacobian of a vector by itself
template <typename Typed>
inline constexpr Typed identity{fcarouge::kalman_filter::internal::one<Typed>};

namespace detail
{
// The storage index of every row and column of a pattern, computed once at
// compile time: a pattern's index_of called at run time is not folded
template <auto Pattern>
inline constexpr auto index_table{[] {
  std::array<std::size_t, Pattern.rows * Pattern.columns> table{};
  for (std::size_t row = 0; row < Pattern.rows; ++row) {
    for (std::size_t column = 0; column < Pattern.columns; ++column) {
      table[row * Pattern.columns + column] = Pattern.index_of(row, column);
    }
  }
  return table;
}()};

template <typename Type, auto Pattern>
[[nodiscard]] constexpr std::size_t index_of(
  const fcarouge::sparse_matrix<Type, Pattern> &, const std::size_t row, const std::size_t column)
{
  return index_table<Pattern>[row * Pattern.columns + column];
}
}  // namespace detail

// The numerical value of an element located at run time, in its own unit
template <typename Typed>
[[nodiscard]] double value_at(
  const Typed & matrix, const std::size_t row, const std::size_t column = 0)
{
  return matrix.data().data()[detail::index_of(matrix.data(), row, column)];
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

// The symmetric part of a covariance, 0.5 (P + P^T): its mirrored elements
// share their unit
template <typename Typed>
[[nodiscard]] Typed symmetrized(const Typed & matrix)
{
  Typed result{matrix};
  auto & storage = result.data();
  const auto & source = matrix.data();
  constexpr std::size_t size = Typed::rows;
  for (std::size_t i = 0; i < size; ++i) {
    for (std::size_t j = 0; j < size; ++j) {
      storage.data()[detail::index_of(storage, i, j)] =
        0.5 * (source.data()[detail::index_of(source, i, j)] +
               source.data()[detail::index_of(source, j, i)]);
    }
  }
  return result;
}

// Exchange two axes of a covariance, rows and columns, of the same unit
template <std::size_t First, std::size_t Second, typename State, typename Typed>
void swap_axes(Typed & covariance)
{
  static_assert(std::same_as<Element<State, First>, Element<State, Second>>);
  auto & storage = covariance.data();
  constexpr std::size_t size = Typed::rows;
  for (std::size_t k = 0; k < size; ++k) {
    std::swap(
      storage.data()[detail::index_of(storage, First, k)],
      storage.data()[detail::index_of(storage, Second, k)]);
  }
  for (std::size_t k = 0; k < size; ++k) {
    std::swap(
      storage.data()[detail::index_of(storage, k, First)],
      storage.data()[detail::index_of(storage, k, Second)]);
  }
}

// Reverse the sign of an axis of a covariance, its row and column
template <std::size_t Axis, typename Typed>
void negate_axis(Typed & covariance)
{
  auto & storage = covariance.data();
  constexpr std::size_t size = Typed::rows;
  for (std::size_t k = 0; k < size; ++k) {
    storage.data()[detail::index_of(storage, Axis, k)] *= -1.0;
  }
  for (std::size_t k = 0; k < size; ++k) {
    storage.data()[detail::index_of(storage, k, Axis)] *= -1.0;
  }
}
}  // namespace autoware::multi_object_tracker::typed

namespace autoware::multi_object_tracker
{
/**
 * @brief A Kalman filter of a typed state shared by updates of several output types
 *
 * The state and its covariance are held by a filter predicting through the
 * Jacobian F, the predicted state given by the motion model. Each update
 * builds a filter of its output type from the shared state, in the Joseph
 * form, its covariance and the output covariance symmetrized before, and its
 * covariance symmetrized after; the result is kept only when finite.
 */
template <typename State>
class TypedKalmanFilter
{
public:
  using StateVec = State;
  using StateMat = typed::Matrix<State, State>;
  using ProcessMat = typed::Jacobian<State, State>;
  template <typename Output>
  using MeasModelMat = typed::Jacobian<Output, State>;
  template <typename Output>
  using MeasMat = typed::Matrix<Output, Output>;

  void init(const StateVec & x, const StateMat & p)
  {
    filter_.x(x);
    filter_.p(p);
  }

  void getX(StateVec & x) const { x = filter_.x(); }
  void getP(StateMat & p) const { p = filter_.p(); }
  [[nodiscard]] const StateVec & x() const { return filter_.x(); }
  [[nodiscard]] const StateMat & p() const { return filter_.p(); }
  [[nodiscard]] double getXelement(const unsigned int i) const
  {
    return typed::value_at(filter_.x(), i);
  }
  [[nodiscard]] double getPelement(const unsigned int i, const unsigned int j) const
  {
    return typed::value_at(filter_.p(), i, j);
  }

  // The covariance predicted through the Jacobian, P = A P A^T + Q, and the
  // state predicted by the motion model
  bool predict(const StateVec & x_next, const ProcessMat & a, const StateMat & q)
  {
    filter_.f(a);
    filter_.q(q);
    filter_.predict();
    filter_.x(x_next);
    return true;
  }

  template <typename Output>
  bool update(const Output & y, const MeasModelMat<Output> & c, const MeasMat<Output> & r)
  {
    if (
      !typed::all_finite(filter_.x()) || !typed::all_finite(filter_.p()) || !typed::all_finite(y) ||
      !typed::all_finite(c) || !typed::all_finite(r)) {
      return false;
    }
    auto filter = fcarouge::kalman{
      fcarouge::state{filter_.x()},
      fcarouge::output<Output>,
      fcarouge::estimate_uncertainty{typed::symmetrized(filter_.p())},
      fcarouge::process_uncertainty{StateMat{}},
      fcarouge::output_uncertainty{typed::symmetrized(r)},
      fcarouge::output_model{c},
      fcarouge::state_transition{ProcessMat{}},
      fcarouge::symmetrize};
    filter.update(y);
    if (!typed::all_finite(filter.x()) || !typed::all_finite(filter.p())) {
      return false;
    }
    filter_.x(filter.x());
    filter_.p(filter.p());
    return true;
  }

private:
  [[nodiscard]] static auto make_filter()
  {
    return fcarouge::kalman{
      fcarouge::state{StateVec{}},
      fcarouge::output<StateVec>,
      fcarouge::estimate_uncertainty{StateMat{}},
      fcarouge::process_uncertainty{StateMat{}},
      fcarouge::output_uncertainty{StateMat{}},
      fcarouge::output_model{ProcessMat{}},
      fcarouge::state_transition{ProcessMat{}}};
  }

  decltype(make_filter()) filter_{make_filter()};
};
}  // namespace autoware::multi_object_tracker

#endif  // AUTOWARE__MULTI_OBJECT_TRACKER__TYPED_KALMAN_FILTER_HPP_
