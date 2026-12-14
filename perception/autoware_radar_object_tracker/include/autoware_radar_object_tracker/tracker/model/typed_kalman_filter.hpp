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

#include <autoware/typed_linear_algebra/kalman.hpp>
#include <autoware/typed_linear_algebra/kalman_update.hpp>
#include <autoware/typed_linear_algebra/typed_linear_algebra.hpp>

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>

// The typed linear algebra of this package, over Autoware's adapter of the
// libraries
namespace autoware::radar_object_tracker::typed
{
using namespace autoware::typed_linear_algebra;  // NOLINT(build/namespaces)
using autoware::typed_linear_algebra::transposed;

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
}  // namespace autoware::radar_object_tracker::typed

namespace autoware::radar_object_tracker
{
/**
 * @brief A Kalman filter of a typed state updated by outputs of several types
 *
 * The state and its covariance are held by a Kalman filter predicting through
 * the Jacobian F, the predicted state given by the motion model. Each update is
 * the former linear Kalman filter's: the gain by the LLT of the innovation
 * covariance, the simple form P - K C P; an update whose innovation covariance
 * is not positive definite, or whose gain is not finite, leaves the estimate
 * unchanged and returns false.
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
    StateVec x{filter_.x()};
    StateMat p{filter_.p()};
    if (!typed::update_by_llt(x, p, y, Output{c * x}, c, r)) {
      return false;
    }
    filter_.x(x);
    filter_.p(p);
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
