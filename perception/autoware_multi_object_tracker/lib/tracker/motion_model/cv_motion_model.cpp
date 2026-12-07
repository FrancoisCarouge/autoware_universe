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

#include "autoware/multi_object_tracker/tracker/motion_model/cv_motion_model.hpp"

#include <autoware_utils_geometry/msg/covariance.hpp>
#include <tf2/utils.hpp>

#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>

namespace autoware::multi_object_tracker
{
// cspell: ignore CV
// Constant Velocity (CV) motion model
using autoware_utils_geometry::xyzrpy_covariance_index::XYZRPY_COV_IDX;

CVMotionModel::CVMotionModel() : logger_(rclcpp::get_logger("CVMotionModel"))
{
  // set prediction parameters
  constexpr double dt_max = 0.11;  // [s] maximum time interval for prediction
  setMaxDeltaTime(dt_max);
}

void CVMotionModel::setMotionParams(
  const double & q_stddev_x, const double & q_stddev_y, const double & q_stddev_vx,
  const double & q_stddev_vy)
{
  // set process noise covariance parameters
  motion_params_.q_cov_x = q_stddev_x * q_stddev_x;
  motion_params_.q_cov_y = q_stddev_y * q_stddev_y;
  motion_params_.q_cov_vx = q_stddev_vx * q_stddev_vx;
  motion_params_.q_cov_vy = q_stddev_vy * q_stddev_vy;
}

void CVMotionModel::setMotionLimits(const double & max_vx, const double & max_vy)
{
  // set motion limitations
  motion_params_.max_vx = max_vx;
  motion_params_.max_vy = max_vy;
}

bool CVMotionModel::initialize(
  const rclcpp::Time & time, const double & x, const double & y,
  const std::array<double, 36> & pose_cov, const double & vx, const double & vy,
  const std::array<double, 36> & twist_cov)
{
  // initialize state vector X
  const auto X = typed::from_values<StateVec>(x, y, vx, vy);

  // initialize covariance matrix P
  StateMat P{};
  typed::set<IDX::X, IDX::X>(P, pose_cov[XYZRPY_COV_IDX::X_X]);
  typed::set<IDX::Y, IDX::Y>(P, pose_cov[XYZRPY_COV_IDX::Y_Y]);
  typed::set<IDX::VX, IDX::VX>(P, twist_cov[XYZRPY_COV_IDX::X_X]);
  typed::set<IDX::VY, IDX::VY>(P, twist_cov[XYZRPY_COV_IDX::Y_Y]);

  return MotionModel::initialize(time, X, P);
}

bool CVMotionModel::updateStatePose(
  const double & x, const double & y, const std::array<double, 36> & pose_cov)
{
  // check if the state is initialized
  if (!checkInitialized()) return false;

  // update state, without velocity
  using Output = typed::Vector<typed::Length, typed::Length>;

  // update state
  const auto Y = typed::from_values<Output>(x, y);

  MeasModelMat<Output> C{};
  typed::set<0, IDX::X>(C, 1.0);
  typed::set<1, IDX::Y>(C, 1.0);

  MeasMat<Output> R{};
  typed::set<0, 0>(R, pose_cov[XYZRPY_COV_IDX::X_X]);
  typed::set<0, 1>(R, pose_cov[XYZRPY_COV_IDX::X_Y]);
  typed::set<1, 0>(R, pose_cov[XYZRPY_COV_IDX::Y_X]);
  typed::set<1, 1>(R, pose_cov[XYZRPY_COV_IDX::Y_Y]);

  return ekf_.update(Y, C, R);
}

bool CVMotionModel::updateStatePoseVel(
  const double & x, const double & y, const std::array<double, 36> & pose_cov, const double & vx,
  const double & vy, const std::array<double, 36> & twist_cov)
{
  // check if the state is initialized
  if (!checkInitialized()) return false;

  // update state with velocity
  using Output = typed::Vector<typed::Length, typed::Length, typed::Speed, typed::Speed>;

  // update state
  const auto Y = typed::from_values<Output>(x, y, vx, vy);

  MeasModelMat<Output> C{};
  typed::set<0, IDX::X>(C, 1.0);
  typed::set<1, IDX::Y>(C, 1.0);
  typed::set<2, IDX::VX>(C, 1.0);
  typed::set<3, IDX::VY>(C, 1.0);

  MeasMat<Output> R{};
  typed::set<0, 0>(R, pose_cov[XYZRPY_COV_IDX::X_X]);
  typed::set<0, 1>(R, pose_cov[XYZRPY_COV_IDX::X_Y]);
  typed::set<1, 0>(R, pose_cov[XYZRPY_COV_IDX::Y_X]);
  typed::set<1, 1>(R, pose_cov[XYZRPY_COV_IDX::Y_Y]);
  typed::set<2, 2>(R, twist_cov[XYZRPY_COV_IDX::X_X]);
  typed::set<2, 3>(R, twist_cov[XYZRPY_COV_IDX::X_Y]);
  typed::set<3, 2>(R, twist_cov[XYZRPY_COV_IDX::Y_X]);
  typed::set<3, 3>(R, twist_cov[XYZRPY_COV_IDX::Y_Y]);

  return ekf_.update(Y, C, R);
}

bool CVMotionModel::limitStates()
{
  StateVec X_t;
  StateMat P_t;
  ekf_.getX(X_t);
  ekf_.getP(P_t);
  if (!(-motion_params_.max_vx <= typed::get<IDX::VX>(X_t) &&
        typed::get<IDX::VX>(X_t) <= motion_params_.max_vx)) {
    typed::set<IDX::VX>(
      X_t, typed::get<IDX::VX>(X_t) < 0 ? -motion_params_.max_vx : motion_params_.max_vx);
  }
  if (!(-motion_params_.max_vy <= typed::get<IDX::VY>(X_t) &&
        typed::get<IDX::VY>(X_t) <= motion_params_.max_vy)) {
    typed::set<IDX::VY>(
      X_t, typed::get<IDX::VY>(X_t) < 0 ? -motion_params_.max_vy : motion_params_.max_vy);
  }
  ekf_.init(X_t, P_t);

  return true;
}

bool CVMotionModel::adjustPosition(const double & x, const double & y)
{
  // check if the state is initialized
  if (!checkInitialized()) return false;

  // adjust position
  StateVec X_t;
  StateMat P_t;
  ekf_.getX(X_t);
  ekf_.getP(P_t);
  typed::set<IDX::X>(X_t, typed::get<IDX::X>(X_t) + x);
  typed::set<IDX::Y>(X_t, typed::get<IDX::Y>(X_t) + y);
  ekf_.init(X_t, P_t);

  return true;
}

bool CVMotionModel::predictStateStep(const double dt, KalmanFilter & ekf) const
{
  /*  Motion model: Constant velocity model
   *
   * x_{k+1}   = x_k + vx_k * dt
   * y_{k+1}   = y_k + vx_k * dt
   * vx_{k+1}  = vx_k
   * vy_{k+1}  = vy_k
   *
   */

  /*  Jacobian Matrix
   *
   * A = [ 1, 0, dt,  0]
   *     [ 0, 1,  0, dt]
   *     [ 0, 0,  1,  0]
   *     [ 0, 0,  0,  1]
   */

  // Current state vector X t
  StateVec X_t;
  ekf.getX(X_t);

  // Predict state vector X t+1
  StateVec X_next_t;  // predicted state
  typed::set<IDX::X>(X_next_t, typed::get<IDX::X>(X_t) + typed::get<IDX::VX>(X_t) * dt);
  typed::set<IDX::Y>(X_next_t, typed::get<IDX::Y>(X_t) + typed::get<IDX::VY>(X_t) * dt);
  typed::set<IDX::VX>(X_next_t, typed::get<IDX::VX>(X_t));
  typed::set<IDX::VY>(X_next_t, typed::get<IDX::VY>(X_t));

  // State transition matrix A
  ProcessMat A = typed::identity<ProcessMat>;
  typed::set<IDX::X, IDX::VX>(A, dt);
  typed::set<IDX::Y, IDX::VY>(A, dt);

  // Process noise covariance Q
  StateMat Q{};
  typed::set<IDX::X, IDX::X>(Q, motion_params_.q_cov_x * dt * dt);
  typed::set<IDX::X, IDX::Y>(Q, 0.0);
  typed::set<IDX::Y, IDX::Y>(Q, motion_params_.q_cov_y * dt * dt);
  typed::set<IDX::Y, IDX::X>(Q, 0.0);
  typed::set<IDX::VX, IDX::VX>(Q, motion_params_.q_cov_vx * dt * dt);
  typed::set<IDX::VY, IDX::VY>(Q, motion_params_.q_cov_vy * dt * dt);

  // control-input model B and control-input u are not used
  // Eigen::MatrixXd B = Eigen::MatrixXd::Zero(DIM, DIM);
  // Eigen::MatrixXd u = Eigen::MatrixXd::Zero(DIM, 1);

  // predict state
  return ekf.predict(X_next_t, A, Q);
}

bool CVMotionModel::getPredictedState(
  const rclcpp::Time & time, geometry_msgs::msg::Pose & pose, std::array<double, 36> & pose_cov,
  geometry_msgs::msg::Twist & twist, std::array<double, 36> & twist_cov) const
{
  // get predicted state
  StateVec X;
  StateMat P;
  if (!MotionModel::getPredictedState(time, X, P)) {
    return false;
  }

  // set position
  pose.position.x = typed::get<IDX::X>(X);
  pose.position.y = typed::get<IDX::Y>(X);
  pose.position.z = z_;
  pose.orientation = orientation_;

  // get yaw for twist rotation from own orientation member
  const double yaw = tf2::getYaw(orientation_);

  // set twist
  twist.linear.x =
    typed::get<IDX::VX>(X) * std::cos(-yaw) - typed::get<IDX::VY>(X) * std::sin(-yaw);
  twist.linear.y =
    typed::get<IDX::VX>(X) * std::sin(-yaw) + typed::get<IDX::VY>(X) * std::cos(-yaw);
  twist.linear.z = 0.0;
  twist.angular.x = 0.0;
  twist.angular.y = 0.0;
  twist.angular.z = 0.0;

  // set pose covariance
  constexpr double zz_cov = 0.1 * 0.1;   // TODO(yukkysaito) Currently tentative
  constexpr double rr_cov = 0.1 * 0.1;   // TODO(yukkysaito) Currently tentative
  constexpr double pp_cov = 0.1 * 0.1;   // TODO(yukkysaito) Currently tentative
  constexpr double yaw_cov = 0.1 * 0.1;  // TODO(yukkysaito) Currently tentative
  pose_cov[XYZRPY_COV_IDX::X_X] = typed::get<IDX::X, IDX::X>(P);
  pose_cov[XYZRPY_COV_IDX::X_Y] = typed::get<IDX::X, IDX::Y>(P);
  pose_cov[XYZRPY_COV_IDX::Y_X] = typed::get<IDX::Y, IDX::X>(P);
  pose_cov[XYZRPY_COV_IDX::Y_Y] = typed::get<IDX::Y, IDX::Y>(P);
  pose_cov[XYZRPY_COV_IDX::Z_Z] = zz_cov;
  pose_cov[XYZRPY_COV_IDX::ROLL_ROLL] = rr_cov;
  pose_cov[XYZRPY_COV_IDX::PITCH_PITCH] = pp_cov;
  pose_cov[XYZRPY_COV_IDX::YAW_YAW] = yaw_cov;

  // set twist covariance
  constexpr double vz_cov = 0.1 * 0.1;  // TODO(yukkysaito) Currently tentative
  constexpr double wx_cov = 0.1 * 0.1;  // TODO(yukkysaito) Currently tentative
  constexpr double wy_cov = 0.1 * 0.1;  // TODO(yukkysaito) Currently tentative
  constexpr double wz_cov = 0.1 * 0.1;  // TODO(yukkysaito) Currently tentative
  // rotate covariance matrix: the velocity block of P through the rotation by -yaw
  using Twist = typed::Vector<typed::Speed, typed::Speed>;
  const double cos_yaw = std::cos(-yaw);
  const double sin_yaw = std::sin(-yaw);
  typed::Jacobian<Twist, StateVec> R_yaw{};
  typed::set<0, IDX::VX>(R_yaw, cos_yaw);
  typed::set<0, IDX::VY>(R_yaw, -sin_yaw);
  typed::set<1, IDX::VX>(R_yaw, sin_yaw);
  typed::set<1, IDX::VY>(R_yaw, cos_yaw);
  const auto twist_cov_rotated = R_yaw * P * typed::transposed(R_yaw);
  twist_cov[XYZRPY_COV_IDX::X_X] = typed::get<0, 0>(twist_cov_rotated);
  twist_cov[XYZRPY_COV_IDX::X_Y] = typed::get<0, 1>(twist_cov_rotated);
  twist_cov[XYZRPY_COV_IDX::Y_X] = typed::get<1, 0>(twist_cov_rotated);
  twist_cov[XYZRPY_COV_IDX::Y_Y] = typed::get<1, 1>(twist_cov_rotated);
  twist_cov[XYZRPY_COV_IDX::Z_Z] = vz_cov;
  twist_cov[XYZRPY_COV_IDX::ROLL_ROLL] = wx_cov;
  twist_cov[XYZRPY_COV_IDX::PITCH_PITCH] = wy_cov;
  twist_cov[XYZRPY_COV_IDX::YAW_YAW] = wz_cov;

  return true;
}

}  // namespace autoware::multi_object_tracker
