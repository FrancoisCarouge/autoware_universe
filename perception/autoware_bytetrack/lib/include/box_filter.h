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

#include <autoware/typed_linear_algebra/kalman.hpp>
#include <autoware/typed_linear_algebra/kalman_update.hpp>
#include <autoware/typed_linear_algebra/typed_linear_algebra.hpp>

#include <mp-units/framework.h>
#include <mp-units/systems/si.h>

// The typed Kalman filter of a box, over Autoware's adapter of the libraries
namespace autoware::bytetrack::typed
{
using namespace autoware::typed_linear_algebra;  // NOLINT(build/namespaces)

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

using HorizontalPixels = Quantity<horizontal_pixel>;
using VerticalPixels = Quantity<vertical_pixel>;
using HorizontalSpeed = Quantity<horizontal_pixel / mp_units::si::second>;
using VerticalSpeed = Quantity<vertical_pixel / mp_units::si::second>;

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

// A box tracked at constant velocity in the image, predicted by a Kalman
// filter. An update whose innovation covariance is not positive definite, or
// whose gain is not finite, leaves the estimate unchanged and is reported, as
// the former linear Kalman filter.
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

  // The update of the former linear Kalman filter, its gain by the LLT of the
  // innovation covariance: the Kalman filter library computes its gain by
  // Gaussian elimination
  [[nodiscard]] bool update(const Box & y)
  {
    State x{filter_.x()};
    StateCovariance p{filter_.p()};
    if (!update_by_llt(x, p, y, Box{observation * x}, observation, filter_.r())) {
      return false;
    }
    filter_.x(x);
    filter_.p(p);
    return true;
  }

private:
  BoxFilterBase filter_{make_box_filter()};
};
}  // namespace autoware::bytetrack::typed
