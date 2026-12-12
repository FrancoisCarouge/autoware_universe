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

#ifndef AUTOWARE_RADAR_OBJECT_TRACKER__TRACKER__MODEL__TYPED_KALMAN_FILTER_HPP_
#define AUTOWARE_RADAR_OBJECT_TRACKER__TRACKER__MODEL__TYPED_KALMAN_FILTER_HPP_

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

namespace autoware::radar_object_tracker::typed
{
template <auto Reference>
using Quantity = mp_units::quantity<Reference, double>;

using Length = Quantity<mp_units::si::metre>;
using Angle = Quantity<mp_units::si::radian>;
using Speed = Quantity<mp_units::si::metre / mp_units::si::second>;
using Acceleration = Quantity<mp_units::si::metre / (mp_units::si::second * mp_units::si::second)>;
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
// boundary with the plain numbers of the messages and the parameters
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

// A 2 x 2 block of numbers, row-major: of a pair of axes of the same unit, as
// the x and y of a position, a velocity, or an acceleration
using Block = std::array<double, 4>;

template <std::size_t Row, std::size_t Column, typename Typed>
[[nodiscard]] constexpr Block get_block(const Typed & matrix)
{
  return {
    get<Row, Column>(matrix), get<Row, Column + 1>(matrix), get<Row + 1, Column>(matrix),
    get<Row + 1, Column + 1>(matrix)};
}

template <std::size_t Row, std::size_t Column, typename Typed>
constexpr void set_block(Typed & matrix, const Block & block)
{
  set<Row, Column>(matrix, block[0]);
  set<Row, Column + 1>(matrix, block[1]);
  set<Row + 1, Column>(matrix, block[2]);
  set<Row + 1, Column + 1>(matrix, block[3]);
}

// The rotation of a plane by an angle, its sines and cosines computed in the
// precision of the angle as the former code (a float yaw rotates in float),
// and a block rotated by it, R M R^T, in the order of the products of the
// former Eigen code: (R M) R^T
template <std::floating_point Angle>
[[nodiscard]] inline Block rotation(const Angle angle)
{
  return {std::cos(angle), -std::sin(angle), std::sin(angle), std::cos(angle)};
}

[[nodiscard]] constexpr Block product(const Block & a, const Block & b)
{
  return {
    a[0] * b[0] + a[1] * b[2], a[0] * b[1] + a[1] * b[3], a[2] * b[0] + a[3] * b[2],
    a[2] * b[1] + a[3] * b[3]};
}

[[nodiscard]] constexpr Block transposed(const Block & a)
{
  return {a[0], a[2], a[1], a[3]};
}

[[nodiscard]] constexpr Block rotated(const Block & r, const Block & m)
{
  return product(product(r, m), transposed(r));
}

// A vector of two components rotated: R v
[[nodiscard]] constexpr std::array<double, 2> rotated_vector(
  const Block & r, const std::array<double, 2> & v)
{
  return {r[0] * v[0] + r[1] * v[1], r[2] * v[0] + r[3] * v[1]};
}

// The identity of a Jacobian of a vector by itself
template <typename Typed>
inline constexpr Typed identity{fcarouge::kalman_filter::internal::one<Typed>};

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
}  // namespace autoware::radar_object_tracker::typed

namespace autoware::radar_object_tracker
{
/**
 * @brief A Kalman filter of a typed state updated by outputs of several types
 *
 * The state and its covariance are held by a filter predicting through the
 * Jacobian F, the predicted state given by the motion model. Each update
 * builds a filter of its output type from the shared state, in the simple
 * form, (I - K C) P, as the former linear Kalman filter: an update whose
 * innovation covariance is not positive definite, or whose gain is not
 * finite, leaves the estimate unchanged and returns false.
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

  [[nodiscard]] const StateVec & x() const { return filter_.x(); }
  [[nodiscard]] const StateMat & p() const { return filter_.p(); }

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
    auto filter = fcarouge::kalman{
      fcarouge::state{filter_.x()},
      fcarouge::output<Output>,
      fcarouge::estimate_uncertainty{filter_.p()},
      fcarouge::process_uncertainty{StateMat{}},
      fcarouge::output_uncertainty{r},
      fcarouge::output_model{c},
      fcarouge::state_transition{ProcessMat{}},
      fcarouge::simple_form};
    filter.update(y);
    if (!typed::positive_definite(filter.s()) || !typed::all_finite(filter.k())) {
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
}  // namespace autoware::radar_object_tracker

#endif  // AUTOWARE_RADAR_OBJECT_TRACKER__TRACKER__MODEL__TYPED_KALMAN_FILTER_HPP_
