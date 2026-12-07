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

#include "autoware/multi_object_tracker/tracker/motion_model/ctrv_motion_model.hpp"

#include <autoware_utils_geometry/msg/covariance.hpp>
#include <autoware_utils_math/normalization.hpp>
#include <autoware_utils_math/unit_conversion.hpp>
#include <tf2/LinearMath/Quaternion.hpp>

namespace autoware::multi_object_tracker
{
// cspell: ignore CTRV
// Constant Turn Rate and constant Velocity (CTRV) motion model
using autoware_utils_geometry::xyzrpy_covariance_index::XYZRPY_COV_IDX;

CTRVMotionModel::CTRVMotionModel() : logger_(rclcpp::get_logger("CTRVMotionModel"))
{
  // set prediction parameters
  constexpr double dt_max = 0.11;  // [s] maximum time interval for prediction
  setMaxDeltaTime(dt_max);
}

void CTRVMotionModel::setMotionParams(
  const double & q_stddev_x, const double & q_stddev_y, const double & q_stddev_yaw,
  const double & q_stddev_vel, const double & q_stddev_wz)
{
  // set process noise covariance parameters
  motion_params_.q_cov_x = q_stddev_x * q_stddev_x;
  motion_params_.q_cov_y = q_stddev_y * q_stddev_y;
  motion_params_.q_cov_yaw = q_stddev_yaw * q_stddev_yaw;
  motion_params_.q_cov_vel = q_stddev_vel * q_stddev_vel;
  motion_params_.q_cov_wz = q_stddev_wz * q_stddev_wz;
}

void CTRVMotionModel::setMotionLimits(const double & max_vel, const double & max_wz)
{
  // set motion limitations
  motion_params_.max_vel = max_vel;
  motion_params_.max_wz = max_wz;
}

bool CTRVMotionModel::initialize(
  const rclcpp::Time & time, const double & x, const double & y, const double & yaw,
  const std::array<double, 36> & pose_cov, const double & vel, const double & vel_cov,
  const double & wz, const double & wz_cov)
{
  // initialize state vector X
  const auto X = typed::from_values<StateVec>(x, y, yaw, vel, wz);

  // initialize covariance matrix P
  StateMat P{};
  typed::set<IDX::X, IDX::X>(P, pose_cov[XYZRPY_COV_IDX::X_X]);
  typed::set<IDX::Y, IDX::Y>(P, pose_cov[XYZRPY_COV_IDX::Y_Y]);
  typed::set<IDX::YAW, IDX::YAW>(P, pose_cov[XYZRPY_COV_IDX::YAW_YAW]);
  typed::set<IDX::VEL, IDX::VEL>(P, vel_cov);
  typed::set<IDX::WZ, IDX::WZ>(P, wz_cov);

  return MotionModel::initialize(time, X, P);
}

bool CTRVMotionModel::updateStatePose(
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

bool CTRVMotionModel::updateStatePoseHead(
  const double & x, const double & y, const double & yaw, const std::array<double, 36> & pose_cov)
{
  // check if the state is initialized
  if (!checkInitialized()) return false;

  // update state, without velocity
  using Output = typed::Vector<typed::Length, typed::Length, typed::Angle>;

  // fix yaw
  double estimated_yaw = getStateElement(IDX::YAW);
  double fixed_yaw = yaw;
  double limiting_delta_yaw = M_PI_2;
  while (std::fabs(estimated_yaw - fixed_yaw) > limiting_delta_yaw) {
    if (fixed_yaw < estimated_yaw) {
      fixed_yaw += 2 * limiting_delta_yaw;
    } else {
      fixed_yaw -= 2 * limiting_delta_yaw;
    }
  }

  // update state
  const auto Y = typed::from_values<Output>(x, y, fixed_yaw);

  MeasModelMat<Output> C{};
  typed::set<0, IDX::X>(C, 1.0);
  typed::set<1, IDX::Y>(C, 1.0);
  typed::set<2, IDX::YAW>(C, 1.0);

  MeasMat<Output> R{};
  typed::set<0, 0>(R, pose_cov[XYZRPY_COV_IDX::X_X]);
  typed::set<0, 1>(R, pose_cov[XYZRPY_COV_IDX::X_Y]);
  typed::set<1, 0>(R, pose_cov[XYZRPY_COV_IDX::Y_X]);
  typed::set<1, 1>(R, pose_cov[XYZRPY_COV_IDX::Y_Y]);
  typed::set<0, 2>(R, pose_cov[XYZRPY_COV_IDX::X_YAW]);
  typed::set<1, 2>(R, pose_cov[XYZRPY_COV_IDX::Y_YAW]);
  typed::set<2, 0>(R, pose_cov[XYZRPY_COV_IDX::YAW_X]);
  typed::set<2, 1>(R, pose_cov[XYZRPY_COV_IDX::YAW_Y]);
  typed::set<2, 2>(R, pose_cov[XYZRPY_COV_IDX::YAW_YAW]);

  return ekf_.update(Y, C, R);
}

bool CTRVMotionModel::updateStatePoseHeadVel(
  const double & x, const double & y, const double & yaw, const std::array<double, 36> & pose_cov,
  const double & vel, const std::array<double, 36> & twist_cov)
{
  // check if the state is initialized
  if (!checkInitialized()) return false;

  // update state, with velocity
  using Output = typed::Vector<typed::Length, typed::Length, typed::Angle, typed::Speed>;

  // fix yaw
  double estimated_yaw = getStateElement(IDX::YAW);
  double fixed_yaw = yaw;
  double limiting_delta_yaw = M_PI_2;
  while (std::fabs(estimated_yaw - fixed_yaw) > limiting_delta_yaw) {
    if (fixed_yaw < estimated_yaw) {
      fixed_yaw += 2 * limiting_delta_yaw;
    } else {
      fixed_yaw -= 2 * limiting_delta_yaw;
    }
  }

  // update state
  const auto Y = typed::from_values<Output>(x, y, fixed_yaw, vel);

  MeasModelMat<Output> C{};
  typed::set<0, IDX::X>(C, 1.0);
  typed::set<1, IDX::Y>(C, 1.0);
  typed::set<2, IDX::YAW>(C, 1.0);
  typed::set<3, IDX::VEL>(C, 1.0);

  MeasMat<Output> R{};
  typed::set<0, 0>(R, pose_cov[XYZRPY_COV_IDX::X_X]);
  typed::set<0, 1>(R, pose_cov[XYZRPY_COV_IDX::X_Y]);
  typed::set<1, 0>(R, pose_cov[XYZRPY_COV_IDX::Y_X]);
  typed::set<1, 1>(R, pose_cov[XYZRPY_COV_IDX::Y_Y]);
  typed::set<0, 2>(R, pose_cov[XYZRPY_COV_IDX::X_YAW]);
  typed::set<1, 2>(R, pose_cov[XYZRPY_COV_IDX::Y_YAW]);
  typed::set<2, 0>(R, pose_cov[XYZRPY_COV_IDX::YAW_X]);
  typed::set<2, 1>(R, pose_cov[XYZRPY_COV_IDX::YAW_Y]);
  typed::set<2, 2>(R, pose_cov[XYZRPY_COV_IDX::YAW_YAW]);
  typed::set<3, 3>(R, twist_cov[XYZRPY_COV_IDX::X_X]);

  return ekf_.update(Y, C, R);
}

bool CTRVMotionModel::flipOrientation()
{
  if (!checkInitialized()) return false;

  StateVec X_t;
  StateMat P_t;
  ekf_.getX(X_t);
  ekf_.getP(P_t);
  typed::set<IDX::YAW>(
    X_t, autoware_utils_math::normalize_radian(typed::get<IDX::YAW>(X_t) + M_PI));
  typed::set<IDX::VEL>(X_t, -typed::get<IDX::VEL>(X_t));
  // covariance transform T*P*T^T: negate the VEL cross-covariances
  typed::negate_axis<IDX::VEL>(P_t);
  ekf_.init(X_t, P_t);
  return true;
}

bool CTRVMotionModel::limitStates()
{
  StateVec X_t;
  StateMat P_t;
  ekf_.getX(X_t);
  ekf_.getP(P_t);

  // maximum reverse velocity
  if (typed::get<IDX::VEL>(X_t) < 0 && typed::get<IDX::VEL>(X_t) < motion_params_.max_reverse_vel) {
    // rotate the object orientation by 180 degrees
    typed::set<IDX::VEL>(X_t, -typed::get<IDX::VEL>(X_t));
    typed::set<IDX::YAW>(X_t, typed::get<IDX::YAW>(X_t) + M_PI);
  }
  // maximum velocity
  if (!(-motion_params_.max_vel <= typed::get<IDX::VEL>(X_t) &&
        typed::get<IDX::VEL>(X_t) <= motion_params_.max_vel)) {
    typed::set<IDX::VEL>(
      X_t, typed::get<IDX::VEL>(X_t) < 0 ? -motion_params_.max_vel : motion_params_.max_vel);
  }
  // maximum yaw rate
  if (!(-motion_params_.max_wz <= typed::get<IDX::WZ>(X_t) &&
        typed::get<IDX::WZ>(X_t) <= motion_params_.max_wz)) {
    typed::set<IDX::WZ>(
      X_t, typed::get<IDX::WZ>(X_t) < 0 ? -motion_params_.max_wz : motion_params_.max_wz);
  }
  // normalize yaw
  typed::set<IDX::YAW>(X_t, autoware_utils_math::normalize_radian(typed::get<IDX::YAW>(X_t)));

  // overwrite state
  ekf_.init(X_t, P_t);
  return true;
}

bool CTRVMotionModel::adjustPosition(const double & x, const double & y)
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

bool CTRVMotionModel::predictStateStep(const double dt, KalmanFilter & ekf) const
{
  /*  Motion model: Constant Turn Rate and constant Velocity model (CTRV)
   *
   * x_{k+1}   = x_k + vx_k * cos(yaw_k) * dt
   * y_{k+1}   = y_k + vx_k * sin(yaw_k) * dt
   * yaw_{k+1} = yaw_k + (wz_k) * dt
   * vx_{k+1}  = vx_k
   * wz_{k+1}  = wz_k
   *
   */

  /*  Jacobian Matrix
   *
   * A = [ 1, 0, -vx*sin(yaw)*dt, cos(yaw)*dt,  0]
   *     [ 0, 1,  vx*cos(yaw)*dt, sin(yaw)*dt,  0]
   *     [ 0, 0,               1,           0, dt]
   *     [ 0, 0,               0,           1,  0]
   *     [ 0, 0,               0,           0,  1]
   */

  // Current state vector X t
  StateVec X_t;
  ekf.getX(X_t);

  const double cos_yaw = std::cos(typed::get<IDX::YAW>(X_t));
  const double sin_yaw = std::sin(typed::get<IDX::YAW>(X_t));
  const double sin_2yaw = std::sin(2.0f * typed::get<IDX::YAW>(X_t));

  // Predict state vector X t+1
  StateVec X_next_t;  // predicted state
  typed::set<IDX::X>(
    X_next_t,
    typed::get<IDX::X>(X_t) + typed::get<IDX::VEL>(X_t) * cos_yaw * dt);  // dx = v * cos(yaw)
  typed::set<IDX::Y>(
    X_next_t,
    typed::get<IDX::Y>(X_t) + typed::get<IDX::VEL>(X_t) * sin_yaw * dt);  // dy = v * sin(yaw)
  typed::set<IDX::YAW>(
    X_next_t, typed::get<IDX::YAW>(X_t) + (typed::get<IDX::WZ>(X_t)) * dt);  // dyaw = omega
  typed::set<IDX::VEL>(X_next_t, typed::get<IDX::VEL>(X_t));
  typed::set<IDX::WZ>(X_next_t, typed::get<IDX::WZ>(X_t));

  // State transition matrix A
  ProcessMat A = typed::identity<ProcessMat>;
  typed::set<IDX::X, IDX::YAW>(A, -typed::get<IDX::VEL>(X_t) * sin_yaw * dt);
  typed::set<IDX::X, IDX::VEL>(A, cos_yaw * dt);
  typed::set<IDX::Y, IDX::YAW>(A, typed::get<IDX::VEL>(X_t) * cos_yaw * dt);
  typed::set<IDX::Y, IDX::VEL>(A, sin_yaw * dt);
  typed::set<IDX::YAW, IDX::WZ>(A, dt);

  // Process noise covariance Q
  const double dt2 = dt * dt;
  const double q_cov_x = motion_params_.q_cov_x * dt2;
  const double q_cov_y = motion_params_.q_cov_y * dt2;
  const double q_cov_yaw = motion_params_.q_cov_yaw * dt2;
  const double q_cov_vel = motion_params_.q_cov_vel * dt2;
  const double q_cov_wz = motion_params_.q_cov_wz * dt2;
  StateMat Q{};
  // Rotate the covariance matrix according to the vehicle yaw
  // because q_cov_x and y are in the vehicle coordinate system.
  typed::set<IDX::X, IDX::X>(Q, (q_cov_x * cos_yaw * cos_yaw + q_cov_y * sin_yaw * sin_yaw));
  typed::set<IDX::X, IDX::Y>(Q, (0.5f * (q_cov_x - q_cov_y) * sin_2yaw));
  typed::set<IDX::Y, IDX::Y>(Q, (q_cov_x * sin_yaw * sin_yaw + q_cov_y * cos_yaw * cos_yaw));
  typed::set<IDX::Y, IDX::X>(Q, typed::get<IDX::X, IDX::Y>(Q));
  typed::set<IDX::YAW, IDX::YAW>(Q, q_cov_yaw);
  typed::set<IDX::VEL, IDX::VEL>(Q, q_cov_vel);
  typed::set<IDX::WZ, IDX::WZ>(Q, q_cov_wz);

  // control-input model B and control-input u are not used
  // Eigen::MatrixXd B = Eigen::MatrixXd::Zero(DIM, DIM);
  // Eigen::MatrixXd u = Eigen::MatrixXd::Zero(DIM, 1);

  // predict state
  return ekf.predict(X_next_t, A, Q);
}

bool CTRVMotionModel::getPredictedState(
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

  // set orientation
  tf2::Quaternion quaternion;
  quaternion.setRPY(0.0, 0.0, typed::get<IDX::YAW>(X));
  pose.orientation.x = quaternion.x();
  pose.orientation.y = quaternion.y();
  pose.orientation.z = quaternion.z();
  pose.orientation.w = quaternion.w();

  // set twist
  twist.linear.x = typed::get<IDX::VEL>(X);
  twist.linear.y = 0.0;
  twist.linear.z = 0.0;
  twist.angular.x = 0.0;
  twist.angular.y = 0.0;
  twist.angular.z = typed::get<IDX::WZ>(X);

  // set pose covariance
  constexpr double zz_cov = 0.1 * 0.1;  // TODO(yukkysaito) Currently tentative
  constexpr double rr_cov = 0.1 * 0.1;  // TODO(yukkysaito) Currently tentative
  constexpr double pp_cov = 0.1 * 0.1;  // TODO(yukkysaito) Currently tentative
  pose_cov[XYZRPY_COV_IDX::X_X] = typed::get<IDX::X, IDX::X>(P);
  pose_cov[XYZRPY_COV_IDX::X_Y] = typed::get<IDX::X, IDX::Y>(P);
  pose_cov[XYZRPY_COV_IDX::Y_X] = typed::get<IDX::Y, IDX::X>(P);
  pose_cov[XYZRPY_COV_IDX::Y_Y] = typed::get<IDX::Y, IDX::Y>(P);
  pose_cov[XYZRPY_COV_IDX::YAW_YAW] = typed::get<IDX::YAW, IDX::YAW>(P);
  pose_cov[XYZRPY_COV_IDX::Z_Z] = zz_cov;
  pose_cov[XYZRPY_COV_IDX::ROLL_ROLL] = rr_cov;
  pose_cov[XYZRPY_COV_IDX::PITCH_PITCH] = pp_cov;

  // set twist covariance
  constexpr double vy_cov = 0.1 * 0.1;  // TODO(yukkysaito) Currently tentative
  constexpr double vz_cov = 0.1 * 0.1;  // TODO(yukkysaito) Currently tentative
  constexpr double wx_cov = 0.1 * 0.1;  // TODO(yukkysaito) Currently tentative
  constexpr double wy_cov = 0.1 * 0.1;  // TODO(yukkysaito) Currently tentative
  twist_cov[XYZRPY_COV_IDX::X_X] = typed::get<IDX::VEL, IDX::VEL>(P);
  twist_cov[XYZRPY_COV_IDX::X_Y] = 0.0;
  twist_cov[XYZRPY_COV_IDX::X_YAW] = typed::get<IDX::VEL, IDX::WZ>(P);
  twist_cov[XYZRPY_COV_IDX::Y_X] = 0.0;
  twist_cov[XYZRPY_COV_IDX::Y_Y] = vy_cov;
  twist_cov[XYZRPY_COV_IDX::Y_YAW] = 0.0;
  twist_cov[XYZRPY_COV_IDX::YAW_X] = typed::get<IDX::WZ, IDX::VEL>(P);
  twist_cov[XYZRPY_COV_IDX::YAW_Y] = 0.0;
  twist_cov[XYZRPY_COV_IDX::YAW_YAW] = typed::get<IDX::WZ, IDX::WZ>(P);
  twist_cov[XYZRPY_COV_IDX::Z_Z] = vz_cov;
  twist_cov[XYZRPY_COV_IDX::ROLL_ROLL] = wx_cov;
  twist_cov[XYZRPY_COV_IDX::PITCH_PITCH] = wy_cov;

  return true;
}

}  // namespace autoware::multi_object_tracker
