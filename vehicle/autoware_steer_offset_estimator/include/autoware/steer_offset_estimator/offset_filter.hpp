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

#ifndef AUTOWARE__STEER_OFFSET_ESTIMATOR__OFFSET_FILTER_HPP_
#define AUTOWARE__STEER_OFFSET_ESTIMATOR__OFFSET_FILTER_HPP_

#include "autoware/steer_offset_estimator/kalman_adapter.hpp"

#include <fcarouge/kalman.hpp>

#include <mp-units/systems/si.h>

namespace autoware::steer_offset_estimator::offset_filter
{
using mp_units::one;
using mp_units::si::radian;
using mp_units::si::second;

using Offset = mp_units::quantity<radian, double>;                                        // theta
using OffsetVariance = mp_units::quantity<radian * radian, double>;                       // P, Q
using YawRate = mp_units::quantity<radian / second, double>;                              // y
using YawRateVariance = mp_units::quantity<radian * radian / (second * second), double>;  // R
using Regressor = mp_units::quantity<one / second, double>;  // phi = v / L

// The output of the regression y = phi * theta, and its Jacobian, phi
struct observe
{
  [[nodiscard]] constexpr YawRate operator()(const Offset & offset, const Regressor & phi) const
  {
    return phi * offset;
  }
};

struct observation_jacobian
{
  [[nodiscard]] constexpr Regressor operator()(const Offset &, const Regressor & phi) const
  {
    return phi;
  }
};

// The steering offset, a random walk observed through the yaw rate unexplained
// by the measured steering angle, with the regressor an argument of the update.
// The gain and covariance in the simple form, (1 - K phi) P, as the original.
[[nodiscard]] inline auto make_filter(const double offset, const double covariance)
{
  return fcarouge::kalman{
    fcarouge::state{Offset{offset * radian}},
    fcarouge::output<YawRate>,
    fcarouge::estimate_uncertainty{OffsetVariance{covariance * radian * radian}},
    fcarouge::process_uncertainty{OffsetVariance{}},
    fcarouge::output_uncertainty{YawRateVariance{}},
    fcarouge::output_model{observation_jacobian{}},
    fcarouge::observation{observe{}},
    fcarouge::update_types<Regressor>,
    fcarouge::simple_form};
}

using Filter = decltype(make_filter(0.0, 0.0));
}  // namespace autoware::steer_offset_estimator::offset_filter

#endif  // AUTOWARE__STEER_OFFSET_ESTIMATOR__OFFSET_FILTER_HPP_
