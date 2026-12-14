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

#include <autoware/typed_linear_algebra/cholesky.hpp>
#include <autoware/typed_linear_algebra/kalman.hpp>
#include <autoware/typed_linear_algebra/typed_linear_algebra.hpp>

#include <cstddef>
#include <utility>

// The typed linear algebra of this package, over Autoware's adapter of the
// libraries
namespace autoware::multi_object_tracker::typed
{
using namespace autoware::typed_linear_algebra;  // NOLINT(build/namespaces)

// Exchange two axes of a covariance, rows and columns, of the same unit
template <std::size_t First, std::size_t Second, typename State, typename Typed>
void swap_axes(Typed & covariance)
{
  static_assert(std::same_as<Element<State, First>, Element<State, Second>>);
  auto & storage = covariance.data();
  constexpr std::size_t size = Typed::rows;
  for (std::size_t k = 0; k < size; ++k) {
    std::swap(
      storage.data()[autoware::typed_linear_algebra::detail::index_of(storage, First, k)],
      storage.data()[autoware::typed_linear_algebra::detail::index_of(storage, Second, k)]);
  }
  for (std::size_t k = 0; k < size; ++k) {
    std::swap(
      storage.data()[autoware::typed_linear_algebra::detail::index_of(storage, k, First)],
      storage.data()[autoware::typed_linear_algebra::detail::index_of(storage, k, Second)]);
  }
}

// Reverse the sign of an axis of a covariance, its row and column
template <std::size_t Axis, typename Typed>
void negate_axis(Typed & covariance)
{
  auto & storage = covariance.data();
  constexpr std::size_t size = Typed::rows;
  for (std::size_t k = 0; k < size; ++k) {
    storage.data()[autoware::typed_linear_algebra::detail::index_of(storage, Axis, k)] *= -1.0;
  }
  for (std::size_t k = 0; k < size; ++k) {
    storage.data()[autoware::typed_linear_algebra::detail::index_of(storage, k, Axis)] *= -1.0;
  }
}
}  // namespace autoware::multi_object_tracker::typed

namespace autoware::multi_object_tracker
{
/**
 * @brief A Kalman filter of a typed state shared by updates of several output types
 *
 * The state and its covariance are held by a Kalman filter predicting through
 * the Jacobian F, the predicted state given by the motion model. Each update
 * is the former KalmanFilterTemplate's: the covariance and the output
 * covariance symmetrized, the inverse of the innovation covariance by its LDLT,
 * the Joseph form, the covariance symmetrized after; the result is kept only
 * when the factorization succeeds and the gain, the state, and the covariance
 * are finite. The Kalman filter library computes its gain by Gaussian
 * elimination: the update is typed linear algebra until the library lets a
 * filter choose its factorization.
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
    const StateVec & x = filter_.x();
    if (
      !typed::all_finite(x) || !typed::all_finite(filter_.p()) || !typed::all_finite(y) ||
      !typed::all_finite(c) || !typed::all_finite(r)) {
      return false;
    }
    const StateMat p = typed::symmetrized(filter_.p());
    const MeasMat<Output> r_sym = typed::symmetrized(r);
    const Output y_pred{c * x};
    const typed::Matrix<State, Output> p_c_t{p * typed::transposed(c)};
    const MeasMat<Output> s{c * p_c_t + r_sym};
    const auto s_inverse = typed::ldlt_inverse(s);
    if (!s_inverse) {
      return false;
    }
    const typed::Jacobian<State, Output> k{p_c_t * *s_inverse};
    if (!typed::all_finite(k)) {
      return false;
    }
    const StateVec x_new{x + k * (y - y_pred)};
    if (!typed::all_finite(x_new)) {
      return false;
    }
    const ProcessMat i_kc{typed::identity<ProcessMat> - k * c};
    const StateMat p_new = typed::symmetrized(
      StateMat{i_kc * p * typed::transposed(i_kc) + k * r_sym * typed::transposed(k)});
    if (!typed::all_finite(p_new)) {
      return false;
    }
    filter_.x(x_new);
    filter_.p(p_new);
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
