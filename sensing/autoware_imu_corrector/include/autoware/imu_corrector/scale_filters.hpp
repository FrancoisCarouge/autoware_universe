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

#ifndef AUTOWARE__IMU_CORRECTOR__SCALE_FILTERS_HPP_
#define AUTOWARE__IMU_CORRECTOR__SCALE_FILTERS_HPP_

#include "autoware/imu_corrector/typed_linear_algebra.hpp"

#include <fcarouge/kalman.hpp>

#include <mp-units/systems/si.h>

#include <type_traits>
#include <utility>

namespace autoware::imu_corrector
{
using Angle = typed::Quantity<mp_units::si::radian>;
using AngleVariance = typed::Quantity<mp_units::si::radian * mp_units::si::radian>;
using Rate = typed::Quantity<mp_units::si::radian / mp_units::si::second>;
using RateVariance = typed::Quantity<
  mp_units::si::radian * mp_units::si::radian / (mp_units::si::second * mp_units::si::second)>;
using Scale = typed::Quantity<mp_units::one>;

namespace detail
{
// The rate filter observes the gyro yaw rate as the scale times the pose yaw rate
struct observe_rate
{
  [[nodiscard]] constexpr Rate operator()(const Scale & scale, const Rate & pose_rate) const
  {
    return scale * pose_rate;
  }
};

struct observe_rate_jacobian
{
  [[nodiscard]] constexpr Rate operator()(const Scale &, const Rate & pose_rate) const
  {
    return pose_rate;
  }
};

[[nodiscard]] inline auto make_rate_filter()
{
  return fcarouge::kalman{
    fcarouge::state{Scale{}},
    fcarouge::output<Rate>,
    fcarouge::estimate_uncertainty{Scale{}},
    fcarouge::process_uncertainty{Scale{}},
    fcarouge::output_uncertainty{RateVariance{}},
    fcarouge::output_model{observe_rate_jacobian{}},
    fcarouge::observation{observe_rate{}},
    fcarouge::update_types<Rate>,
    fcarouge::simple_form};
}

using AngleState = typed::Vector<Angle, Scale>;
using AngleOutput = typed::Vector<Angle>;
using AngleOutputModel = fcarouge::kalman_filter::internal::evaluate<
  fcarouge::kalman_filter::internal::quotient<AngleOutput, AngleState>>;

// The angle filter's state is given by the caller: the prediction keeps it
struct keep_angle_state
{
  [[nodiscard]] constexpr AngleState operator()(const AngleState & x) const { return x; }
};

// The angle filter observes the yaw, H = [1, 0]
struct observe_yaw
{
  [[nodiscard]] constexpr AngleOutput operator()(const AngleState & x) const
  {
    return AngleOutput{x.at<0>()};
  }
};

struct observe_yaw_jacobian
{
  [[nodiscard]] constexpr AngleOutputModel operator()(const AngleState &) const
  {
    AngleOutputModel h{};
    h.at<0>(1.0 * typed::Element<AngleOutputModel, 0, 0>::reference);
    return h;
  }
};

[[nodiscard]] inline auto make_angle_filter()
{
  return fcarouge::kalman{
    fcarouge::state{AngleState{}},
    fcarouge::output<AngleOutput>,
    fcarouge::estimate_uncertainty{typed::Matrix<AngleState, AngleState>{}},
    fcarouge::process_uncertainty{typed::Matrix<AngleState, AngleState>{}},
    fcarouge::output_uncertainty{typed::Matrix<AngleOutput, AngleOutput>{}},
    fcarouge::output_model{observe_yaw_jacobian{}},
    fcarouge::transition{keep_angle_state{}},
    fcarouge::observation{observe_yaw{}},
    fcarouge::simple_form};
}

using AngleFilter = decltype(make_angle_filter());
}  // namespace detail

/**
 * @brief The gyro scale observed through the yaw rate of the pose
 *
 * A random walk of the scale, its variance raised by the process noise on
 * every gyro sample and kept within limits. The update observes the gyro yaw
 * rate, less its bias, as the scale times the pose yaw rate, in the simple
 * form (1 - K h) p.
 */
class ScaleRateFilter
{
public:
  void reset(const Scale scale, const Scale variance)
  {
    filter_.x(scale);
    filter_.p(variance);
  }

  void set_process_noise(const Scale variance) { filter_.q(variance); }
  void set_measurement_noise(const Rate deviation) { filter_.r(deviation * deviation); }

  // Raise the variance by the process noise
  void predict() { filter_.predict(); }
  void set_variance(const Scale variance) { filter_.p(variance); }

  void update(const Rate pose_rate, const Rate gyro_rate) { filter_.update(pose_rate, gyro_rate); }

  [[nodiscard]] Scale scale() const { return filter_.x(); }
  [[nodiscard]] Scale variance() const { return filter_.p(); }

private:
  decltype(detail::make_rate_filter()) filter_{detail::make_rate_filter()};
};

/**
 * @brief The gyro yaw angle and scale, observed through the yaw of the pose
 *
 * The caller integrates the yaw and decays the scale: the prediction takes the
 * new state as given and propagates the covariance through the Jacobian
 * F = [1, dt (w - b); 0, decay], adding the process noise only while both
 * variances are below a limit. The update observes the yaw, in the simple form.
 */
class ScaleAngleFilter
{
public:
  // The filter's own types of its state, covariance, and state transition
  using State = detail::AngleState;
  using Covariance = std::remove_cvref_t<decltype(std::declval<detail::AngleFilter>().p())>;
  using Transition = std::remove_cvref_t<decltype(std::declval<detail::AngleFilter>().f())>;

  // The state, its variances (both the same number, in their own units), the
  // process noises, and the yaw measurement deviation
  void reset(
    const Angle yaw, const Scale scale, const double variance,
    const AngleVariance yaw_process_noise, const Scale scale_process_noise,
    const Angle yaw_deviation)
  {
    filter_.x(State{yaw, scale});
    Covariance p{};
    p.at<0, 0>(variance * typed::Element<Covariance, 0, 0>::reference);
    p.at<1, 1>(variance * typed::Element<Covariance, 1, 1>::reference);
    filter_.p(p);
    process_noise_ = Covariance{};
    process_noise_.at<0, 0>(yaw_process_noise);
    process_noise_.at<1, 1>(scale_process_noise);
    filter_.r(yaw_deviation * yaw_deviation);
  }

  void set_yaw(const Angle yaw) { filter_.x(State{yaw, scale()}); }

  // The new state, the yaw change per unit of scale dt (w - b), the decay, and
  // the variance limit of the process noise, in the units of each variance
  void predict(
    const Angle yaw, const Scale scale, const Angle yaw_per_scale, const Scale decay,
    const double max_variance)
  {
    filter_.x(State{yaw, scale});
    Transition f{};
    f.at<0, 0>(1.0 * typed::Element<Transition, 0, 0>::reference);
    f.at<0, 1>(yaw_per_scale);
    f.at<1, 1>(decay);
    filter_.f(f);
    filter_.predict();
    if (
      yaw_variance().numerical_value_in(AngleVariance::unit) < max_variance &&
      scale_variance().numerical_value_in(mp_units::one) < max_variance) {
      filter_.p(filter_.p() + process_noise_);
    }
  }

  void update(const Angle yaw) { filter_.update(detail::AngleOutput{yaw}); }

  [[nodiscard]] Angle yaw() const { return filter_.x().at<0>(); }
  [[nodiscard]] Scale scale() const { return filter_.x().at<1>(); }
  [[nodiscard]] AngleVariance yaw_variance() const { return filter_.p().at<0, 0>(); }
  [[nodiscard]] Scale scale_variance() const { return filter_.p().at<1, 1>(); }

private:
  detail::AngleFilter filter_{detail::make_angle_filter()};
  Covariance process_noise_{};
};
}  // namespace autoware::imu_corrector

#endif  // AUTOWARE__IMU_CORRECTOR__SCALE_FILTERS_HPP_
