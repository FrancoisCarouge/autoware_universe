// Copyright 2024 TIER IV, Inc.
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

#define EIGEN_MPL2_ONLY

#include "autoware/multi_object_tracker/tracker/motion_model/bicycle_motion_model.hpp"

#include <autoware_utils_geometry/msg/covariance.hpp>
#include <autoware_utils_math/normalization.hpp>
#include <autoware_utils_math/unit_conversion.hpp>
#include <tf2/LinearMath/Quaternion.hpp>

#include <algorithm>

namespace autoware::multi_object_tracker
{

// cspell: ignore CTRV nonholonomic
// Bicycle CTRV motion model
// CTRV : Constant Turn Rate and constant Velocity
using autoware_utils_geometry::xyzrpy_covariance_index::XYZRPY_COV_IDX;

BicycleMotionModel::BicycleMotionModel() : logger_(rclcpp::get_logger("BicycleMotionModel"))
{
  // set prediction parameters
  constexpr double dt_max = 0.11;  // [s] maximum time interval for prediction
  setMaxDeltaTime(dt_max);
}

void BicycleMotionModel::setMotionParams(
  object_model::MotionProcessNoise process_noise, object_model::BicycleModelState bicycle_state,
  object_model::MotionProcessLimit process_limit)
{
  // set process noise covariance parameters
  motion_params_.q_stddev_acc_long = process_noise.acc_long;
  motion_params_.q_stddev_acc_lat = process_noise.acc_lat;
  motion_params_.q_cov_acc_long = process_noise.acc_long * process_noise.acc_long;
  motion_params_.q_cov_acc_lat = process_noise.acc_lat * process_noise.acc_lat;
  motion_params_.q_stddev_yaw_rate_min = process_noise.yaw_rate_min;
  motion_params_.q_stddev_yaw_rate_max = process_noise.yaw_rate_max;
  motion_params_.q_cov_slip_rate_min =
    bicycle_state.slip_rate_stddev_min * bicycle_state.slip_rate_stddev_min;
  motion_params_.q_cov_slip_rate_max =
    bicycle_state.slip_rate_stddev_max * bicycle_state.slip_rate_stddev_max;
  motion_params_.q_max_slip_angle = bicycle_state.slip_angle_max;

  // set wheel position parameters
  motion_params_.lf_min = bicycle_state.wheel_pos_front_min;
  motion_params_.lr_min = bicycle_state.wheel_pos_rear_min;
  motion_params_.lf_ratio = bicycle_state.wheel_pos_ratio_front;
  motion_params_.lr_ratio = bicycle_state.wheel_pos_ratio_rear;
  motion_params_.wheel_base_ratio_inv =
    1.0 / (bicycle_state.wheel_pos_ratio_front + bicycle_state.wheel_pos_ratio_rear);

  motion_params_.wheel_pos_ratio =
    (motion_params_.lf_ratio + motion_params_.lr_ratio) / motion_params_.lr_ratio;
  motion_params_.wheel_pos_ratio_sq =
    motion_params_.wheel_pos_ratio * motion_params_.wheel_pos_ratio;
  motion_params_.wheel_gamma_front =
    (0.5 - motion_params_.lf_ratio) / (motion_params_.lf_ratio + motion_params_.lr_ratio);
  motion_params_.wheel_gamma_rear =
    (0.5 - motion_params_.lr_ratio) / (motion_params_.lf_ratio + motion_params_.lr_ratio);

  // set bicycle model parameters
  motion_params_.q_cov_length = bicycle_state.length_uncertainty * bicycle_state.length_uncertainty;

  motion_params_.max_vel = process_limit.vel_long_max;
}

bool BicycleMotionModel::initialize(
  const rclcpp::Time & time, const double & x, const double & y, const double & yaw,
  const std::array<double, 36> & pose_cov, const double & vel_long, const double & vel_long_cov,
  const double & vel_lat, const double & vel_lat_cov, const double & length)
{
  const double lr = length * motion_params_.lr_ratio;
  const double lf = length * motion_params_.lf_ratio;
  const double x1 = x - lr * std::cos(yaw);
  const double y1 = y - lr * std::sin(yaw);
  const double x2 = x + lf * std::cos(yaw);
  const double y2 = y + lf * std::sin(yaw);

  // initialize state vector X
  const auto X = typed::from_values<StateVec>(
    x1, y1, x2, y2, vel_long, vel_lat * motion_params_.wheel_pos_ratio);

  // initialize covariance matrix P
  StateMat P{};
  typed::set<IDX::X1, IDX::X1>(P, pose_cov[XYZRPY_COV_IDX::X_X]);
  typed::set<IDX::X1, IDX::Y1>(P, pose_cov[XYZRPY_COV_IDX::X_Y]);
  typed::set<IDX::Y1, IDX::X1>(P, pose_cov[XYZRPY_COV_IDX::Y_X]);
  typed::set<IDX::Y1, IDX::Y1>(P, pose_cov[XYZRPY_COV_IDX::Y_Y]);
  typed::set<IDX::X2, IDX::X2>(P, pose_cov[XYZRPY_COV_IDX::X_X]);
  typed::set<IDX::X2, IDX::Y2>(P, pose_cov[XYZRPY_COV_IDX::X_Y]);
  typed::set<IDX::Y2, IDX::X2>(P, pose_cov[XYZRPY_COV_IDX::Y_X]);
  typed::set<IDX::Y2, IDX::Y2>(P, pose_cov[XYZRPY_COV_IDX::Y_Y]);
  typed::set<IDX::U, IDX::U>(P, vel_long_cov);
  typed::set<IDX::V, IDX::V>(P, vel_lat_cov * motion_params_.wheel_pos_ratio_sq);

  return MotionModel::initialize(time, X, P);
}

double BicycleMotionModel::getYawState() const
{
  // get yaw angle from the state
  return std::atan2(
    getStateElement(IDX::Y2) - getStateElement(IDX::Y1),
    getStateElement(IDX::X2) - getStateElement(IDX::X1));
}

double BicycleMotionModel::getLength() const
{
  // get length of the vehicle from the state
  const double wheel_base = std::hypot(
    getStateElement(IDX::X2) - getStateElement(IDX::X1),
    getStateElement(IDX::Y2) - getStateElement(IDX::Y1));
  return wheel_base / (motion_params_.lf_ratio + motion_params_.lr_ratio);
}

bool BicycleMotionModel::updateStatePose(
  const double & x, const double & y, const std::array<double, 36> & pose_cov,
  const double & length)
{
  // yaw angle is not provided, so we use the current yaw state
  const double yaw = getYawState();
  return updateStatePoseHead(x, y, yaw, pose_cov, length);
}

bool BicycleMotionModel::updateStatePoseHead(
  const double & x, const double & y, const double & yaw, const std::array<double, 36> & pose_cov,
  const double & length)
{
  // check if the state is initialized
  if (!checkInitialized()) return false;

  // convert the state to the bicycle model state
  const double lr = length * motion_params_.lr_ratio;
  const double lf = length * motion_params_.lf_ratio;
  const double cos_yaw = std::cos(yaw);
  const double sin_yaw = std::sin(yaw);
  const double x1 = x - lr * cos_yaw;
  const double y1 = y - lr * sin_yaw;
  const double x2 = x + lf * cos_yaw;
  const double y2 = y + lf * sin_yaw;

  // update state
  using Output = typed::Vector<typed::Length, typed::Length, typed::Length, typed::Length>;
  const auto Y = typed::from_values<Output>(x1, y1, x2, y2);

  MeasModelMat<Output> C{};
  typed::set<0, IDX::X1>(C, 1.0);
  typed::set<1, IDX::Y1>(C, 1.0);
  typed::set<2, IDX::X2>(C, 1.0);
  typed::set<3, IDX::Y2>(C, 1.0);

  MeasMat<Output> R{};
  typed::set<0, 0>(R, pose_cov[XYZRPY_COV_IDX::X_X]);
  typed::set<0, 1>(R, pose_cov[XYZRPY_COV_IDX::X_Y]);
  typed::set<1, 0>(R, pose_cov[XYZRPY_COV_IDX::Y_X]);
  typed::set<1, 1>(R, pose_cov[XYZRPY_COV_IDX::Y_Y]);
  typed::set<2, 2>(R, pose_cov[XYZRPY_COV_IDX::X_X]);
  typed::set<2, 3>(R, pose_cov[XYZRPY_COV_IDX::X_Y]);
  typed::set<3, 2>(R, pose_cov[XYZRPY_COV_IDX::Y_X]);
  typed::set<3, 3>(R, pose_cov[XYZRPY_COV_IDX::Y_Y]);

  return ekf_.update(Y, C, R);
}

bool BicycleMotionModel::updateStatePoseVel(
  const double & x, const double & y, const std::array<double, 36> & pose_cov, const double & yaw,
  const double & vel_long, const double & vel_lat, const std::array<double, 36> & twist_cov,
  const double & length)
{
  // check if the state is initialized
  if (!checkInitialized()) return false;

  // using given yaw to fix the velocity direction
  // input yaw is velocity direction
  const double ground_vel_x = vel_long * std::cos(yaw) - vel_lat * std::sin(yaw);
  const double ground_vel_y = vel_long * std::sin(yaw) + vel_lat * std::cos(yaw);
  const double vel_angle = std::atan2(ground_vel_y, ground_vel_x);
  const double vel_long_in = std::hypot(ground_vel_x, ground_vel_y);
  constexpr double vel_lat_in = 0.0;  // lateral velocity is not reliable in this case

  return updateStatePoseHeadVel(
    x, y, vel_angle, pose_cov, vel_long_in, vel_lat_in, twist_cov, length);
}

bool BicycleMotionModel::updateStatePoseHeadVel(
  const double & x, const double & y, const double & yaw, const std::array<double, 36> & pose_cov,
  const double & vel_long, const double & vel_lat, const std::array<double, 36> & twist_cov,
  const double & length)
{
  // check if the state is initialized
  if (!checkInitialized()) return false;

  // convert the state to the bicycle model state
  const double lr = length * motion_params_.lr_ratio;
  const double lf = length * motion_params_.lf_ratio;
  const double cos_yaw = std::cos(yaw);
  const double sin_yaw = std::sin(yaw);
  const double x1 = x - lr * cos_yaw;
  const double y1 = y - lr * sin_yaw;
  const double x2 = x + lf * cos_yaw;
  const double y2 = y + lf * sin_yaw;

  // update state
  using Output = typed::Vector<
    typed::Length, typed::Length, typed::Length, typed::Length, typed::Speed, typed::Speed>;
  const auto Y =
    typed::from_values<Output>(x1, y1, x2, y2, vel_long, vel_lat * motion_params_.wheel_pos_ratio);

  MeasModelMat<Output> C{};
  typed::set<0, IDX::X1>(C, 1.0);
  typed::set<1, IDX::Y1>(C, 1.0);
  typed::set<2, IDX::X2>(C, 1.0);
  typed::set<3, IDX::Y2>(C, 1.0);
  typed::set<4, IDX::U>(C, 1.0);
  typed::set<5, IDX::V>(C, 1.0);

  MeasMat<Output> R{};
  typed::set<0, 0>(R, pose_cov[XYZRPY_COV_IDX::X_X]);
  typed::set<0, 1>(R, pose_cov[XYZRPY_COV_IDX::X_Y]);
  typed::set<1, 0>(R, pose_cov[XYZRPY_COV_IDX::Y_X]);
  typed::set<1, 1>(R, pose_cov[XYZRPY_COV_IDX::Y_Y]);
  typed::set<2, 2>(R, pose_cov[XYZRPY_COV_IDX::X_X]);
  typed::set<2, 3>(R, pose_cov[XYZRPY_COV_IDX::X_Y]);
  typed::set<3, 2>(R, pose_cov[XYZRPY_COV_IDX::Y_X]);
  typed::set<3, 3>(R, pose_cov[XYZRPY_COV_IDX::Y_Y]);
  typed::set<4, 4>(R, twist_cov[XYZRPY_COV_IDX::X_X]);
  typed::set<5, 5>(R, twist_cov[XYZRPY_COV_IDX::Y_Y] * motion_params_.wheel_pos_ratio_sq);

  return ekf_.update(Y, C, R);
}

bool BicycleMotionModel::updateStatePoseWheel(
  const double & x, const double & y, const std::array<double, 36> & pose_cov,
  const bool measure_front)
{
  // check if the state is initialized
  if (!checkInitialized()) return false;

  // Derive the pre-update wheelbase and heading straight from the axle points (one hypot, no trig):
  // t_hat = (p2 - p1) / wheelbase.
  const double dx = getStateElement(IDX::X2) - getStateElement(IDX::X1);
  const double dy = getStateElement(IDX::Y2) - getStateElement(IDX::Y1);
  const double wheel_base = std::hypot(dx, dy);
  const double cos_yaw = dx / wheel_base;
  const double sin_yaw = dy / wheel_base;

  // Measure the edge face center as an exact linear blend of the two endpoints, plus a wheelbase-
  // lock row that pins the length to its current value:
  //   row 0,1: face = (1 + gamma) * p_near - gamma * p_far
  //   row 2:   wheelbase = (p2 - p1) . t_hat  ->  current value
  using Output = typed::Vector<typed::Length, typed::Length, typed::Length>;
  const auto Y = typed::from_values<Output>(x, y, wheel_base);

  MeasModelMat<Output> C{};
  if (measure_front) {
    // The front face anchors on p2 = (X2, Y2) with gamma_front
    const double gamma = motion_params_.wheel_gamma_front;
    typed::set<0, IDX::X1>(C, -gamma);
    typed::set<0, IDX::X2>(C, 1.0 + gamma);
    typed::set<1, IDX::Y1>(C, -gamma);
    typed::set<1, IDX::Y2>(C, 1.0 + gamma);
  } else {
    // The rear face anchors on p1 = (X1, Y1) with gamma_rear
    const double gamma = motion_params_.wheel_gamma_rear;
    typed::set<0, IDX::X1>(C, 1.0 + gamma);
    typed::set<0, IDX::X2>(C, -gamma);
    typed::set<1, IDX::Y1>(C, 1.0 + gamma);
    typed::set<1, IDX::Y2>(C, -gamma);
  }
  // wheelbase-lock row: holds the length so a partial cluster cannot stretch the body (which the
  // wheel-base lever would otherwise turn into yaw).
  typed::set<2, IDX::X1>(C, -cos_yaw);
  typed::set<2, IDX::Y1>(C, -sin_yaw);
  typed::set<2, IDX::X2>(C, cos_yaw);
  typed::set<2, IDX::Y2>(C, sin_yaw);

  MeasMat<Output> R{};
  typed::set<0, 0>(R, pose_cov[XYZRPY_COV_IDX::X_X]);
  typed::set<0, 1>(R, pose_cov[XYZRPY_COV_IDX::X_Y]);
  typed::set<1, 0>(R, pose_cov[XYZRPY_COV_IDX::Y_X]);
  typed::set<1, 1>(R, pose_cov[XYZRPY_COV_IDX::Y_Y]);
  constexpr double length_lock_var = 1.0e-4;  // [m^2] ~1 cm std: hold the wheelbase near-constant
  typed::set<2, 2>(R, length_lock_var);

  return ekf_.update(Y, C, R);
}

bool BicycleMotionModel::updateStateLength(
  const double & new_length, const LengthUpdateAnchor anchor)
{
  // check if the state is initialized
  if (!checkInitialized()) {
    RCLCPP_WARN(logger_, "BicycleMotionModel::updateStateLength Cannot update state");
    return false;
  }

  // Get current state
  StateVec X_t;
  StateMat P_t;
  ekf_.getX(X_t);
  ekf_.getP(P_t);

  // Get current yaw and calculate trigonometric values once
  const double current_yaw = getYawState();
  const double cos_yaw = std::cos(current_yaw);
  const double sin_yaw = std::sin(current_yaw);

  const double current_length = getLength();
  const double new_wheelbase = new_length * (motion_params_.lf_ratio + motion_params_.lr_ratio);

  double new_x1 = 0.0;
  double new_y1 = 0.0;
  double new_x2 = 0.0;
  double new_y2 = 0.0;

  if (anchor == LengthUpdateAnchor::FRONT) {
    // Keep front wheel fixed, extend/contract from the rear
    new_x2 = typed::get<IDX::X2>(X_t);
    new_y2 = typed::get<IDX::Y2>(X_t);
    new_x1 = new_x2 - new_wheelbase * cos_yaw;
    new_y1 = new_y2 - new_wheelbase * sin_yaw;

  } else if (anchor == LengthUpdateAnchor::REAR) {
    // Keep rear wheel fixed, extend/contract from the front
    new_x1 = typed::get<IDX::X1>(X_t);
    new_y1 = typed::get<IDX::Y1>(X_t);
    new_x2 = new_x1 + new_wheelbase * cos_yaw;
    new_y2 = new_y1 + new_wheelbase * sin_yaw;

  } else {
    // Default: Keep center fixed, extend/contract equally from both ends
    const double lr_delta = (new_length - current_length) * motion_params_.lr_ratio;
    new_x1 = typed::get<IDX::X1>(X_t) - lr_delta * cos_yaw;
    new_y1 = typed::get<IDX::Y1>(X_t) - lr_delta * sin_yaw;
    new_x2 = new_x1 + new_wheelbase * cos_yaw;
    new_y2 = new_y1 + new_wheelbase * sin_yaw;
  }

  // Update state with new wheel positions, keeping velocities unchanged
  typed::set<IDX::X1>(X_t, new_x1);
  typed::set<IDX::Y1>(X_t, new_y1);
  typed::set<IDX::X2>(X_t, new_x2);
  typed::set<IDX::Y2>(X_t, new_y2);
  // Keep velocities (U, V) unchanged

  // Reinitialize with updated state (no covariance change)
  ekf_.init(X_t, P_t);

  return true;
}

void BicycleMotionModel::flipStateOrientation(StateVec & X, StateMat & P) const
{
  // rotate the object orientation by 180 degrees
  // replace X1 and Y1 with X2 and Y2
  const double x_center = (typed::get<IDX::X1>(X) * motion_params_.lf_ratio +
                           typed::get<IDX::X2>(X) * motion_params_.lr_ratio) *
                          motion_params_.wheel_base_ratio_inv;
  const double y_center = (typed::get<IDX::Y1>(X) * motion_params_.lf_ratio +
                           typed::get<IDX::Y2>(X) * motion_params_.lr_ratio) *
                          motion_params_.wheel_base_ratio_inv;
  const double x1_rel = typed::get<IDX::X1>(X) - x_center;
  const double y1_rel = typed::get<IDX::Y1>(X) - y_center;
  const double x2_rel = typed::get<IDX::X2>(X) - x_center;
  const double y2_rel = typed::get<IDX::Y2>(X) - y_center;

  typed::set<IDX::X1>(X, x_center + x2_rel);
  typed::set<IDX::Y1>(X, y_center + y2_rel);
  typed::set<IDX::X2>(X, x_center + x1_rel);
  typed::set<IDX::Y2>(X, y_center + y1_rel);

  // reverse longitudinal velocity (U) direction
  typed::set<IDX::U>(X, -typed::get<IDX::U>(X));
  // horizontal velocity does not change

  // covariance transform T*P*T^T: swap the axle rows/columns and negate the U cross-covariances
  // U self-variance remains unchanged
  typed::swap_axes<IDX::X1, IDX::X2, StateVec>(P);
  typed::swap_axes<IDX::Y1, IDX::Y2, StateVec>(P);
  typed::negate_axis<IDX::U>(P);
}

bool BicycleMotionModel::flipOrientation()
{
  if (!checkInitialized()) return false;

  StateVec X_t;
  StateMat P_t;
  ekf_.getX(X_t);
  ekf_.getP(P_t);
  flipStateOrientation(X_t, P_t);
  ekf_.init(X_t, P_t);
  return true;
}

bool BicycleMotionModel::limitStates()
{
  StateVec X_t;
  StateMat P_t;
  ekf_.getX(X_t);
  ekf_.getP(P_t);

  // maximum velocity
  if (!(-motion_params_.max_vel <= typed::get<IDX::U>(X_t) &&
        typed::get<IDX::U>(X_t) <= motion_params_.max_vel)) {
    typed::set<IDX::U>(
      X_t, typed::get<IDX::U>(X_t) < 0 ? -motion_params_.max_vel : motion_params_.max_vel);
  }

  // maximum lateral velocity: limited by the tighter of two physical constraints
  // (1) lateral acceleration: a_lat = vel_long * vel_lat / wheel_base
  //     -> vel_lat_limit = a_lat_max * wheel_base / vel_long  (tighter at high speed)
  // (2) slip angle:          slip = atan(vel_lat / vel_long) <= max_slip
  //     -> vel_lat_limit = vel_long * tan(max_slip)           (tighter at low speed, -> 0 when
  //     stopped)
  {
    const double wheel_base = std::hypot(
      typed::get<IDX::X2>(X_t) - typed::get<IDX::X1>(X_t),
      typed::get<IDX::Y2>(X_t) - typed::get<IDX::Y1>(X_t));
    constexpr double acc_lat_max = 9.81 * 0.5;  // [m/s^2] maximum lateral acceleration (0.5g)
    constexpr double vel_long_eps = 1e-6;       // [m/s] epsilon to guard against division by zero
    const double vel_long_abs = std::abs(typed::get<IDX::U>(X_t));
    const double vel_lat_limit_accel =
      acc_lat_max * wheel_base / std::max(vel_long_abs, vel_long_eps);
    const double vel_lat_limit_slip = vel_long_abs * std::tan(motion_params_.q_max_slip_angle);
    const double vel_lat_limit_adjusted = std::min(vel_lat_limit_accel, vel_lat_limit_slip);
    if (std::abs(typed::get<IDX::V>(X_t)) > vel_lat_limit_adjusted) {
      // limit lateral velocity
      typed::set<IDX::V>(
        X_t, typed::get<IDX::V>(X_t) < 0 ? -vel_lat_limit_adjusted : vel_lat_limit_adjusted);
    }
  }

  // overwrite state
  ekf_.init(X_t, P_t);
  return true;
}

bool BicycleMotionModel::adjustPosition(const double & delta_x, const double & delta_y)
{
  // check if the state is initialized
  if (!checkInitialized()) return false;

  // adjust position
  StateVec X_t;
  StateMat P_t;
  ekf_.getX(X_t);
  ekf_.getP(P_t);
  typed::set<IDX::X1>(X_t, typed::get<IDX::X1>(X_t) + delta_x);
  typed::set<IDX::Y1>(X_t, typed::get<IDX::Y1>(X_t) + delta_y);
  typed::set<IDX::X2>(X_t, typed::get<IDX::X2>(X_t) + delta_x);
  typed::set<IDX::Y2>(X_t, typed::get<IDX::Y2>(X_t) + delta_y);
  ekf_.init(X_t, P_t);

  return true;
}

bool BicycleMotionModel::blendAxleCovariance(const double blend_ratio)
{
  if (!checkInitialized()) return false;
  if (blend_ratio <= 0.0) return true;
  const double alpha = std::min(blend_ratio, 1.0);

  StateVec X_t;
  StateMat P_t;
  ekf_.getX(X_t);
  ekf_.getP(P_t);

  // S P S^T, where S swaps the rear/front axle points (X1,Y1)<->(X2,Y2) and leaves velocities
  // alone.
  StateMat P_swapped = P_t;
  typed::swap_axes<IDX::X1, IDX::X2, StateVec>(P_swapped);
  typed::swap_axes<IDX::Y1, IDX::Y2, StateVec>(P_swapped);

  // Convex combination toward the persymmetric average scales the mean<->difference coupling by
  // (1 - alpha); the diagonal top-up keeps every variance at or above its original value, so the
  // smaller axle variance inflates toward the larger one and no axis tightens. PSD-preserving.
  StateMat P_new = (1.0 - 0.5 * alpha) * P_t + (0.5 * alpha) * P_swapped;
  [&]<std::size_t... I>(std::index_sequence<I...>) {
    (typed::set<I, I>(
       P_new, typed::get<I, I>(P_new) +
                (0.5 * alpha) * std::abs(typed::get<I, I>(P_swapped) - typed::get<I, I>(P_t))),
     ...);
  }(std::make_index_sequence<DIM>{});

  ekf_.init(X_t, P_new);  // covariance-only update

  return true;
}

bool BicycleMotionModel::predictStateStep(const double dt, KalmanFilter & ekf) const
{
  /*  Motion model: static bicycle model (constant turn rate, constant velocity)
   *
   * wheel_base = sqrt((x2 - x1)^2 + (y2 - y1)^2)
   * yaw = atan2(y2 - y1, x2 - x1)
   * sin_theta = (y2 - y1) / wheel_base
   * cos_theta = (x2 - x1) / wheel_base
   * x1_{k+1}   = x1_k + vel_long_k*(x2_k - x1_k)/wheel_base * dt
   * y1_{k+1}   = y1_k + vel_long_k*(y2_k - y1_k)/wheel_base * dt
   * x2_{k+1}   = x2_k + vel_long_k*(x2_k - x1_k)/wheel_base * dt - vel_lat_k*(y2_k -
   *              y1_k)/wheel_base * dt
   * y2_{k+1}   = y2_k + vel_long_k*(y2_k - y1_k)/wheel_base * dt +
   *              vel_lat_k*(x2_k - x1_k)/wheel_base * dt
   * vel_long_{k+1} = vel_long_k
   * vel_lat_{k+1} = vel_lat_k * exp(-dt / 2.0)  // lateral velocity decays exponentially
   *                                                with a half-life of 2 seconds
   */

  /*  Jacobian Matrix
   *
   * A_x1 = [1 - vel_long_k / wheel_base * dt, 0, vel_long_k / wheel_base * dt, 0,
             (x2_k - x1_k)/wheel_base * dt, 0]
   * A_y1 = [0, 1 - vel_long_k / wheel_base * dt, 0, vel_long_k / wheel_base * dt,
             (y2_k - y1_k)/wheel_base * dt, 0]
   * A_x2 = [-vel_long_k / wheel_base * dt, vel_lat_k / wheel_base * dt,
             1 + vel_long_k / wheel_base * dt, - vel_lat_k / wheel_base * dt,
             (x2_k - x1_k)/wheel_base * dt, - (y2_k - y1_k)/wheel_base * dt]
   * A_y2 = [-vel_lat_k / wheel_base * dt, -vel_long_k / wheel_base * dt,
             vel_lat_k / wheel_base * dt, 1 + vel_long_k / wheel_base * dt,
             (y2_k - y1_k)/wheel_base * dt, (x2_k - x1_k)/wheel_base * dt]
   * A_vx = [0, 0, 0, 0, 1, 0]
   * A_vy = [0, 0, 0, 0, 0, exp(-dt / 2.0)]
   */

  // Current state vector X_t
  StateVec X_t;
  ekf.getX(X_t);

  const double & x1 = typed::get<IDX::X1>(X_t);
  const double & y1 = typed::get<IDX::Y1>(X_t);
  const double & x2 = typed::get<IDX::X2>(X_t);
  const double & y2 = typed::get<IDX::Y2>(X_t);
  const double & vel_long = typed::get<IDX::U>(X_t);
  const double & vel_lat = typed::get<IDX::V>(X_t);

  const double wheel_base = std::hypot(x2 - x1, y2 - y1);
  const double sin_yaw = (y2 - y1) / wheel_base;
  const double cos_yaw = (x2 - x1) / wheel_base;
  const double wheel_base_inv_dt = dt / wheel_base;
  const double sin_yaw_dt = sin_yaw * dt;
  const double cos_yaw_dt = cos_yaw * dt;

  // Predict state vector X t+1
  StateVec X_next_t;
  typed::set<IDX::X1>(X_next_t, x1 + vel_long * cos_yaw_dt);
  typed::set<IDX::Y1>(X_next_t, y1 + vel_long * sin_yaw_dt);
  typed::set<IDX::X2>(X_next_t, x2 + vel_long * cos_yaw_dt - vel_lat * sin_yaw_dt);
  typed::set<IDX::Y2>(X_next_t, y2 + vel_long * sin_yaw_dt + vel_lat * cos_yaw_dt);
  typed::set<IDX::U>(X_next_t, vel_long);  // velocity does not change
  // Apply exponential decay to slip angle over time, with a half-life
  constexpr double half_life = 1.5;                    // [s] half-life of the exponential decay
  constexpr double gamma = 0.69314718056 / half_life;  // natural logarithm of 2 / half-life
  const double decay_rate = std::exp(-gamma * dt);     // decay rate for half-life
  typed::set<IDX::V>(X_next_t, vel_lat * decay_rate);  // lateral velocity decays exponentially

  // State transition matrix A
  ProcessMat A{};

  typed::set<IDX::X1, IDX::X1>(A, 1.0 - vel_long * wheel_base_inv_dt);
  typed::set<IDX::X1, IDX::X2>(A, vel_long * wheel_base_inv_dt);
  typed::set<IDX::X1, IDX::U>(A, cos_yaw_dt);

  typed::set<IDX::Y1, IDX::Y1>(A, 1.0 - vel_long * wheel_base_inv_dt);
  typed::set<IDX::Y1, IDX::Y2>(A, vel_long * wheel_base_inv_dt);
  typed::set<IDX::Y1, IDX::U>(A, sin_yaw_dt);

  typed::set<IDX::X2, IDX::X1>(A, -vel_long * wheel_base_inv_dt);
  typed::set<IDX::X2, IDX::Y1>(A, vel_lat * wheel_base_inv_dt);
  typed::set<IDX::X2, IDX::X2>(A, 1.0 + vel_long * wheel_base_inv_dt);
  typed::set<IDX::X2, IDX::Y2>(A, -vel_lat * wheel_base_inv_dt);
  typed::set<IDX::X2, IDX::U>(A, cos_yaw_dt);
  typed::set<IDX::X2, IDX::V>(A, -sin_yaw_dt);

  typed::set<IDX::Y2, IDX::X1>(A, -vel_lat * wheel_base_inv_dt);
  typed::set<IDX::Y2, IDX::Y1>(A, -vel_long * wheel_base_inv_dt);
  typed::set<IDX::Y2, IDX::X2>(A, vel_lat * wheel_base_inv_dt);
  typed::set<IDX::Y2, IDX::Y2>(A, 1.0 + vel_long * wheel_base_inv_dt);
  typed::set<IDX::Y2, IDX::U>(A, sin_yaw_dt);
  typed::set<IDX::Y2, IDX::V>(A, cos_yaw_dt);

  // velocity does not change
  typed::set<IDX::U, IDX::U>(A, 1.0);
  typed::set<IDX::V, IDX::V>(A, decay_rate);

  // Process noise covariance Q
  const double vel_long_abs = std::abs(vel_long);
  constexpr double vel_long_eps = 1e-3;  // [m/s] guard against division by zero
  // physical yaw-rate bound, limited by the tighter of the two:
  //  - Centripetal acceleration a_lat : w = a_lat / vel_long
  //  - Nonholonomic constraint : w = vel_long * sin(slip_max) / wheel_base  (-> 0 at v -> 0)
  const double q_stddev_centripetal =
    motion_params_.q_stddev_acc_lat / std::max(vel_long_abs, vel_long_eps);
  const double q_stddev_slip =
    vel_long_abs * std::sin(motion_params_.q_max_slip_angle) / wheel_base;
  const double q_stddev_yaw_rate_phys = std::min(q_stddev_centripetal, q_stddev_slip);  // [rad/s]
  const double q_stddev_yaw_rate = std::clamp(
    q_stddev_yaw_rate_phys, motion_params_.q_stddev_yaw_rate_min,
    motion_params_.q_stddev_yaw_rate_max);
  const double q_stddev_head = q_stddev_yaw_rate * wheel_base * dt;  // yaw uncertainty

  const double dt2 = dt * dt;
  const double dt4 = dt2 * dt2;

  const double q_cov_long = 0.25 * motion_params_.q_cov_acc_long * dt4;
  const double q_cov_lat = 0.25 * motion_params_.q_cov_acc_lat * dt4;
  const double q_cov_long2 = q_cov_long + motion_params_.q_cov_length * dt2;
  const double q_cov_lat2 = q_cov_lat + q_stddev_head * q_stddev_head;

  const double sin_yaw_sq = sin_yaw * sin_yaw;
  const double cos_yaw_sq = cos_yaw * cos_yaw;
  const double sin_cos_yaw = sin_yaw * cos_yaw;

  StateMat Q{};
  typed::set<IDX::X1, IDX::X1>(Q, (q_cov_long * cos_yaw_sq + q_cov_lat * sin_yaw_sq));
  typed::set<IDX::X1, IDX::Y1>(Q, ((q_cov_long - q_cov_lat) * sin_cos_yaw));
  typed::set<IDX::Y1, IDX::X1>(Q, typed::get<IDX::X1, IDX::Y1>(Q));
  typed::set<IDX::Y1, IDX::Y1>(Q, (q_cov_long * sin_yaw_sq + q_cov_lat * cos_yaw_sq));

  typed::set<IDX::X2, IDX::X2>(Q, (q_cov_long2 * cos_yaw_sq + q_cov_lat2 * sin_yaw_sq));
  typed::set<IDX::X2, IDX::Y2>(Q, ((q_cov_long2 - q_cov_lat2) * sin_cos_yaw));
  typed::set<IDX::Y2, IDX::X2>(Q, typed::get<IDX::X2, IDX::Y2>(Q));
  typed::set<IDX::Y2, IDX::Y2>(Q, (q_cov_long2 * sin_yaw_sq + q_cov_lat2 * cos_yaw_sq));

  // Front/rear position process noise splits into a common-mode part C (whole-body translation from
  // longitudinal/lateral acceleration, shared identically by both axle points) and a differential
  // part D (wheel-base growth + heading swing) that acts on the front point only:
  //   Q_pos = [[ C , C   ],
  //            [ C , C+D ]]
  typed::set<IDX::X1, IDX::X2>(Q, typed::get<IDX::X1, IDX::X1>(Q));
  typed::set<IDX::X2, IDX::X1>(Q, typed::get<IDX::X1, IDX::X1>(Q));
  typed::set<IDX::Y1, IDX::Y2>(Q, typed::get<IDX::Y1, IDX::Y1>(Q));
  typed::set<IDX::Y2, IDX::Y1>(Q, typed::get<IDX::Y1, IDX::Y1>(Q));
  typed::set<IDX::X1, IDX::Y2>(Q, typed::get<IDX::X1, IDX::Y1>(Q));
  typed::set<IDX::Y2, IDX::X1>(Q, typed::get<IDX::X1, IDX::Y1>(Q));
  typed::set<IDX::Y1, IDX::X2>(Q, typed::get<IDX::X1, IDX::Y1>(Q));
  typed::set<IDX::X2, IDX::Y1>(Q, typed::get<IDX::X1, IDX::Y1>(Q));

  // covariance of velocity
  const double q_cov_vel_long = motion_params_.q_cov_acc_long * dt2;
  const double q_cov_vel_lat = motion_params_.q_cov_acc_lat * dt2;
  typed::set<IDX::U, IDX::U>(Q, q_cov_vel_long);
  typed::set<IDX::V, IDX::V>(Q, q_cov_vel_lat);

  // control-input model B and control-input u are not used
  // Eigen::MatrixXd B = Eigen::MatrixXd::Zero(DIM, DIM);
  // Eigen::MatrixXd u = Eigen::MatrixXd::Zero(DIM, 1);

  // predict state
  return ekf.predict(X_next_t, A, Q);
}

bool BicycleMotionModel::getPredictedState(
  const rclcpp::Time & time, geometry_msgs::msg::Pose & pose, std::array<double, 36> & pose_cov,
  geometry_msgs::msg::Twist & twist, std::array<double, 36> & twist_cov) const
{
  // get predicted state
  StateVec X;
  StateMat P;
  if (!MotionModel::getPredictedState(time, X, P)) {
    return false;
  }
  const double yaw = std::atan2(
    typed::get<IDX::Y2>(X) - typed::get<IDX::Y1>(X),
    typed::get<IDX::X2>(X) - typed::get<IDX::X1>(X));
  const double wheel_base = std::hypot(
    typed::get<IDX::X2>(X) - typed::get<IDX::X1>(X),
    typed::get<IDX::Y2>(X) - typed::get<IDX::Y1>(X));
  const double wheel_base_inv = 1.0 / wheel_base;
  const double wheel_base_inv_sq = wheel_base_inv * wheel_base_inv;
  const double sin_yaw = (typed::get<IDX::Y2>(X) - typed::get<IDX::Y1>(X)) * wheel_base_inv;
  const double cos_yaw = (typed::get<IDX::X2>(X) - typed::get<IDX::X1>(X)) * wheel_base_inv;

  // set position
  pose.position.x = (typed::get<IDX::X1>(X) * motion_params_.lf_ratio +
                     typed::get<IDX::X2>(X) * motion_params_.lr_ratio) *
                    motion_params_.wheel_base_ratio_inv;
  pose.position.y = (typed::get<IDX::Y1>(X) * motion_params_.lf_ratio +
                     typed::get<IDX::Y2>(X) * motion_params_.lr_ratio) *
                    motion_params_.wheel_base_ratio_inv;
  pose.position.z = z_;

  // set orientation
  tf2::Quaternion quaternion;
  quaternion.setRPY(0.0, 0.0, yaw);
  pose.orientation.x = quaternion.x();
  pose.orientation.y = quaternion.y();
  pose.orientation.z = quaternion.z();
  pose.orientation.w = quaternion.w();

  // set twist
  twist.linear.x = typed::get<IDX::U>(X);
  twist.linear.y =
    typed::get<IDX::V>(X) / motion_params_.wheel_pos_ratio;  // scaled by wheel position ratio
  twist.linear.z = 0.0;
  twist.angular.x = 0.0;
  twist.angular.y = 0.0;
  twist.angular.z = typed::get<IDX::V>(X) * wheel_base_inv;

  constexpr double default_cov = 0.1 * 0.1;
  // Set pose covariance
  // Propagate the axle-coordinate covariance [X1, Y1, X2, Y2] through a single Jacobian G so the
  // exported (x, y, yaw) block stays consistent, correctly correlated, and PSD by construction:
  //   center = w_rear * p1 + w_front * p2   (w_rear + w_front = 1)
  //   yaw    = atan2(Y2 - Y1, X2 - X1),  d(yaw)/d[X1,Y1,X2,Y2] = (1/L)*[sin, -cos, -sin, cos]
  // M = G * P_sub * G^T reproduces the exact linearized YAW_YAW and adds the position<->yaw
  // cross-covariance that a single-axle-point copy dropped.
  const double w_rear = motion_params_.lf_ratio * motion_params_.wheel_base_ratio_inv;
  const double w_front = motion_params_.lr_ratio * motion_params_.wheel_base_ratio_inv;
  using Pose = typed::Vector<typed::Length, typed::Length, typed::Angle>;
  typed::Jacobian<Pose, StateVec> G{};  // the velocity columns are zero
  typed::set<0, IDX::X1>(G, w_rear);    // center_x
  typed::set<0, IDX::X2>(G, w_front);
  typed::set<1, IDX::Y1>(G, w_rear);  // center_y
  typed::set<1, IDX::Y2>(G, w_front);
  typed::set<2, IDX::X1>(G, sin_yaw * wheel_base_inv);  // yaw
  typed::set<2, IDX::Y1>(G, -cos_yaw * wheel_base_inv);
  typed::set<2, IDX::X2>(G, -sin_yaw * wheel_base_inv);
  typed::set<2, IDX::Y2>(G, cos_yaw * wheel_base_inv);
  const auto M = G * P * typed::transposed(G);

  pose_cov[XYZRPY_COV_IDX::X_X] = typed::get<0, 0>(M);
  pose_cov[XYZRPY_COV_IDX::X_Y] = typed::get<0, 1>(M);
  pose_cov[XYZRPY_COV_IDX::Y_X] = typed::get<1, 0>(M);
  pose_cov[XYZRPY_COV_IDX::Y_Y] = typed::get<1, 1>(M);
  pose_cov[XYZRPY_COV_IDX::X_YAW] = typed::get<0, 2>(M);
  pose_cov[XYZRPY_COV_IDX::YAW_X] = typed::get<2, 0>(M);
  pose_cov[XYZRPY_COV_IDX::Y_YAW] = typed::get<1, 2>(M);
  pose_cov[XYZRPY_COV_IDX::YAW_Y] = typed::get<2, 1>(M);
  pose_cov[XYZRPY_COV_IDX::YAW_YAW] = typed::get<2, 2>(M);
  pose_cov[XYZRPY_COV_IDX::Z_Z] = default_cov;
  pose_cov[XYZRPY_COV_IDX::ROLL_ROLL] = default_cov;
  pose_cov[XYZRPY_COV_IDX::PITCH_PITCH] = default_cov;

  // set twist covariance
  twist_cov[XYZRPY_COV_IDX::X_X] = typed::get<IDX::U, IDX::U>(P);
  twist_cov[XYZRPY_COV_IDX::Y_Y] =
    typed::get<IDX::V, IDX::V>(P) / motion_params_.wheel_pos_ratio_sq;
  twist_cov[XYZRPY_COV_IDX::YAW_YAW] = typed::get<IDX::V, IDX::V>(P) * wheel_base_inv_sq;
  twist_cov[XYZRPY_COV_IDX::Z_Z] = default_cov;
  twist_cov[XYZRPY_COV_IDX::ROLL_ROLL] = default_cov;
  twist_cov[XYZRPY_COV_IDX::PITCH_PITCH] = default_cov;

  return true;
}

}  // namespace autoware::multi_object_tracker
