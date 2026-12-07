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

#ifndef AUTOWARE__STEER_OFFSET_ESTIMATOR__KALMAN_ADAPTER_HPP_
#define AUTOWARE__STEER_OFFSET_ESTIMATOR__KALMAN_ADAPTER_HPP_

#include <fcarouge/kalman.hpp>

#include <mp-units/framework/quantity.h>

// The customizations of the Kalman filter library for a filter of a single
// quantity: the transpose of a quantity is that quantity, and its identity is
// one in its own unit.
namespace fcarouge::kalman_filter::internal
{
template <auto Reference, typename Representation>
struct transposes<mp_units::quantity<Reference, Representation>>
{
  [[nodiscard]] static constexpr auto operator()(
    const mp_units::quantity<Reference, Representation> & value)
  {
    return value;
  }
};

template <typename Representation, auto Reference>
inline constexpr mp_units::quantity<Reference, Representation>
  one<mp_units::quantity<Reference, Representation>>{Representation{1}, Reference};
}  // namespace fcarouge::kalman_filter::internal

#endif  // AUTOWARE__STEER_OFFSET_ESTIMATOR__KALMAN_ADAPTER_HPP_
