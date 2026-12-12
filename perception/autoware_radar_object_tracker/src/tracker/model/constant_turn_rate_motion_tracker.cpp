// Copyright 2020 Tier IV, Inc.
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
//
//
// Author: v1.0 Yukihiro Saito
//

#define EIGEN_MPL2_ONLY

#include "autoware_radar_object_tracker/tracker/model/constant_turn_rate_motion_tracker.hpp"

#include "autoware_radar_object_tracker/utils/utils.hpp"
#include "autoware_utils_geometry/boost_polygon_utils.hpp"
#include "autoware_utils_geometry/msg/covariance.hpp"
#include "autoware_utils_math/unit_conversion.hpp"

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <tf2/LinearMath/Matrix3x3.hpp>
#include <tf2/LinearMath/Quaternion.hpp>
#include <tf2/utils.hpp>

#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>

#include <bits/stdc++.h>
#include <yaml-cpp/yaml.h>

#include <string>
#include <vector>

namespace autoware::radar_object_tracker
{
using Label = autoware_perception_msgs::msg::ObjectClassification;
using autoware_utils_geometry::xyzrpy_covariance_index::XYZRPY_COV_IDX;

// init static member variables
bool ConstantTurnRateMotionTracker::is_initialized_ = false;
ConstantTurnRateMotionTracker::EkfParams ConstantTurnRateMotionTracker::ekf_params_;
double ConstantTurnRateMotionTracker::max_vx_;
double ConstantTurnRateMotionTracker::filter_tau_;
double ConstantTurnRateMotionTracker::filter_dt_;
bool ConstantTurnRateMotionTracker::assume_zero_yaw_rate_;
bool ConstantTurnRateMotionTracker::trust_yaw_input_;
bool ConstantTurnRateMotionTracker::trust_twist_input_;
bool ConstantTurnRateMotionTracker::use_polar_coordinate_in_measurement_noise_;

ConstantTurnRateMotionTracker::ConstantTurnRateMotionTracker(
  const rclcpp::Time & time, const autoware_perception_msgs::msg::DetectedObject & object,
  const std::string & tracker_param_file, const std::uint8_t & /*label*/)
: Tracker(time, object.classification),
  logger_(rclcpp::get_logger("ConstantTurnRateMotionTracker")),
  last_update_time_(time),
  z_(object.kinematics.pose_with_covariance.pose.position.z)
{
  object_ = object;

  // load setting from yaml file
  if (!is_initialized_) {
    loadDefaultModelParameters(tracker_param_file);  // currently not using label
    is_initialized_ = true;
  }

  // shape initialization
  bounding_box_ = {0.5, 0.5, 1.7};
  cylinder_ = {0.3, 1.7};

  // initialize the state: the position, the heading, the speed along it
  State X{};
  typed::set<IDX::X>(X, object.kinematics.pose_with_covariance.pose.position.x);
  typed::set<IDX::Y>(X, object.kinematics.pose_with_covariance.pose.position.y);
  const auto yaw = tf2::getYaw(object.kinematics.pose_with_covariance.pose.orientation);
  z_ = object.kinematics.pose_with_covariance.pose.position.z;
  typed::set<IDX::YAW>(X, yaw);
  // radar object usually have twist; the turn rate starts at zero
  if (object.kinematics.has_twist) {
    typed::set<IDX::VX>(X, object.kinematics.twist_with_covariance.twist.linear.x);
  }

  // initialize the covariance: the position block given in the target vehicle
  // coordinate system and rotated by its yaw, P' = R P R^T
  KalmanFilter::StateMat P{};
  const typed::Block R = typed::rotation(yaw);
  typed::Block P_xy_local{ekf_params_.p0_cov_x, 0.0, 0.0, ekf_params_.p0_cov_y};
  if (object.kinematics.has_position_covariance) {
    const auto & covariance = object.kinematics.pose_with_covariance.covariance;
    P_xy_local = {
      covariance[XYZRPY_COV_IDX::X_X], covariance[XYZRPY_COV_IDX::X_Y],
      covariance[XYZRPY_COV_IDX::Y_X], covariance[XYZRPY_COV_IDX::Y_Y]};
  }
  typed::set_block<IDX::X, IDX::X>(P, typed::rotated(R, P_xy_local));

  // covariance often written in object frame
  typed::set<IDX::VX, IDX::VX>(
    P, object.kinematics.has_twist_covariance
         ? object.kinematics.twist_with_covariance.covariance[XYZRPY_COV_IDX::X_X]
         : ekf_params_.p0_cov_vx);
  typed::set<IDX::YAW, IDX::YAW>(P, ekf_params_.p0_cov_yaw);
  typed::set<IDX::WZ, IDX::WZ>(P, ekf_params_.p0_cov_wz);

  // init shape
  if (object.shape.type == autoware_perception_msgs::msg::Shape::BOUNDING_BOX) {
    bounding_box_ = {
      object.shape.dimensions.x, object.shape.dimensions.y, object.shape.dimensions.z};
  } else if (object.shape.type == autoware_perception_msgs::msg::Shape::CYLINDER) {
    cylinder_ = {object.shape.dimensions.x, object.shape.dimensions.z};
  }

  ekf_.init(X, P);
}

void ConstantTurnRateMotionTracker::loadDefaultModelParameters(const std::string & path)
{
  YAML::Node config = YAML::LoadFile(path);
  // initialize ekf params
  const float q_stddev_x =
    config["default"]["ekf_params"]["process_noise_std"]["x"].as<float>();  // [m]
  const float q_stddev_y =
    config["default"]["ekf_params"]["process_noise_std"]["y"].as<float>();  // [m]
  const float q_stddev_yaw =
    config["default"]["ekf_params"]["process_noise_std"]["yaw"].as<float>();  // [rad]
  const float q_stddev_vx =
    config["default"]["ekf_params"]["process_noise_std"]["vx"].as<float>();  // [m/s]
  const float q_stddev_wz =
    config["default"]["ekf_params"]["process_noise_std"]["wz"].as<float>();  // [m/s]
  const float r_stddev_x =
    config["default"]["ekf_params"]["measurement_noise_std"]["x"].as<float>();  // [m]
  const float r_stddev_y =
    config["default"]["ekf_params"]["measurement_noise_std"]["y"].as<float>();  // [m]
  const float r_stddev_yaw =
    config["default"]["ekf_params"]["measurement_noise_std"]["yaw"].as<float>();  // [rad]
  const float r_stddev_vx =
    config["default"]["ekf_params"]["measurement_noise_std"]["vx"].as<float>();  // [m/s]
  const float p0_stddev_x =
    config["default"]["ekf_params"]["initial_covariance_std"]["x"].as<float>();  // [m/s]
  const float p0_stddev_y =
    config["default"]["ekf_params"]["initial_covariance_std"]["y"].as<float>();  // [m/s]
  const float p0_stddev_yaw =
    config["default"]["ekf_params"]["initial_covariance_std"]["yaw"].as<float>();  // [rad]
  const float p0_stddev_vx =
    config["default"]["ekf_params"]["initial_covariance_std"]["vx"].as<float>();  // [m/(s)]
  const float p0_stddev_wz =
    config["default"]["ekf_params"]["initial_covariance_std"]["wz"].as<float>();  // [rad/s]
  assume_zero_yaw_rate_ = config["default"]["assume_zero_yaw_rate"].as<bool>();   // default false
  trust_yaw_input_ = config["default"]["trust_yaw_input"].as<bool>();             // default false
  trust_twist_input_ = config["default"]["trust_twist_input"].as<bool>();         // default false
  use_polar_coordinate_in_measurement_noise_ =
    config["default"]["use_polar_coordinate_in_measurement_noise"].as<bool>();  // default false
  ekf_params_.q_cov_x = std::pow(q_stddev_x, 2.0);
  ekf_params_.q_cov_y = std::pow(q_stddev_y, 2.0);
  ekf_params_.q_cov_yaw = std::pow(q_stddev_yaw, 2.0);
  ekf_params_.q_cov_vx = std::pow(q_stddev_vx, 2.0);
  ekf_params_.q_cov_wz = std::pow(q_stddev_wz, 2.0);
  ekf_params_.r_cov_x = std::pow(r_stddev_x, 2.0);
  ekf_params_.r_cov_y = std::pow(r_stddev_y, 2.0);
  ekf_params_.r_cov_yaw = std::pow(r_stddev_yaw, 2.0);
  ekf_params_.r_cov_vx = std::pow(r_stddev_vx, 2.0);
  ekf_params_.p0_cov_x = std::pow(p0_stddev_x, 2.0);
  ekf_params_.p0_cov_y = std::pow(p0_stddev_y, 2.0);
  ekf_params_.p0_cov_yaw = std::pow(p0_stddev_yaw, 2.0);
  ekf_params_.p0_cov_vx = std::pow(p0_stddev_vx, 2.0);
  ekf_params_.p0_cov_wz = std::pow(p0_stddev_wz, 2.0);

  // lpf filter parameters
  filter_tau_ = config["default"]["low_pass_filter"]["time_constant"].as<float>();  // [s]
  filter_dt_ = config["default"]["low_pass_filter"]["sampling_time"].as<float>();   // [s]

  // limitation
  // (TODO): this may be written in another yaml file based on classify result
  const float max_speed_kmph = config["default"]["limit"]["max_speed"].as<float>();  // [km/h]
  max_vx_ = autoware_utils_math::kmph2mps(max_speed_kmph);                           // [m/s]
}

bool ConstantTurnRateMotionTracker::predict(const rclcpp::Time & time)
{
  const double dt = (time - last_update_time_).seconds();
  bool ret = predict(dt, ekf_);
  if (ret) {
    last_update_time_ = time;
  }
  return ret;
}

bool ConstantTurnRateMotionTracker::predict(const double dt, KalmanFilter & ekf) const
{
  /*  == Nonlinear model ==
   *
   * x_{k+1}   = x_k + vx_k * cos(yaw_k) * dt
   * y_{k+1}   = y_k + vx_k * sin(yaw_k) * dt
   * yaw_{k+1} = yaw_k + (wz_k) * dt
   * vx_{k+1}  = vx_k
   * wz_{k+1}  = wz_k
   *
   */

  /*  == Linearized model ==
   *
   * A = [ 1, 0, -vx*sin(yaw)*dt, cos(yaw)*dt,  0]
   *     [ 0, 1,  vx*cos(yaw)*dt, sin(yaw)*dt,  0]
   *     [ 0, 0,               1,           0, dt]
   *     [ 0, 0,               0,           1,  0]
   *     [ 0, 0,               0,           0,  1]
   */

  const double yaw_rate_coeff = assume_zero_yaw_rate_ ? 0.0 : 1.0;

  // X t
  const State & X_t = ekf.x();
  const auto x = typed::get<IDX::X>(X_t);
  const auto y = typed::get<IDX::Y>(X_t);
  const auto yaw = typed::get<IDX::YAW>(X_t);
  const auto vx = typed::get<IDX::VX>(X_t);
  const auto wz = typed::get<IDX::WZ>(X_t);

  // X t+1
  State X_next_t{};
  typed::set<IDX::X>(X_next_t, x + vx * std::cos(yaw) * dt);
  typed::set<IDX::Y>(X_next_t, y + vx * std::sin(yaw) * dt);
  typed::set<IDX::YAW>(X_next_t, yaw + wz * dt * yaw_rate_coeff);
  typed::set<IDX::VX>(X_next_t, vx);
  typed::set<IDX::WZ>(X_next_t, wz * yaw_rate_coeff);

  // A: state transition matrix
  KalmanFilter::ProcessMat A{typed::identity<KalmanFilter::ProcessMat>};
  typed::set<IDX::X, IDX::YAW>(A, -vx * std::sin(yaw) * dt);
  typed::set<IDX::Y, IDX::YAW>(A, vx * std::cos(yaw) * dt);
  typed::set<IDX::X, IDX::VX>(A, std::cos(yaw) * dt);
  typed::set<IDX::Y, IDX::VX>(A, std::sin(yaw) * dt);
  typed::set<IDX::YAW, IDX::WZ>(A, dt * yaw_rate_coeff);

  // Q: system noise, the position block rotated according to the vehicle yaw
  // because q_cov_x and y are in the vehicle coordinate system
  KalmanFilter::StateMat Q{};
  typed::set_block<IDX::X, IDX::X>(
    Q, typed::rotated(typed::rotation(yaw), {ekf_params_.q_cov_x, 0.0, 0.0, ekf_params_.q_cov_y}));
  typed::set<IDX::YAW, IDX::YAW>(Q, ekf_params_.q_cov_yaw);
  typed::set<IDX::VX, IDX::VX>(Q, ekf_params_.q_cov_vx);
  typed::set<IDX::WZ, IDX::WZ>(Q, ekf_params_.q_cov_wz);

  // call kalman filter library
  if (!ekf.predict(X_next_t, A, Q)) {
    RCLCPP_WARN(logger_, "Cannot predict");
  }

  return true;
}

bool ConstantTurnRateMotionTracker::measureWithPose(
  const autoware_perception_msgs::msg::DetectedObject & object,
  const geometry_msgs::msg::Transform & self_transform)
{
  // Observation pattern will be:
  // 1. x, y, vx, vy
  // 2. x, y
  // 3. vx, vy (Do not consider this right now)
  //
  // We handle this measurements by stacking observation matrix, measurement vector and measurement
  // covariance
  // - observation matrix: C
  // - measurement vector : Y
  // - measurement covariance: R

  // get current state
  const auto yaw_state = typed::get<IDX::YAW>(ekf_.x());

  // rotation matrix
  const typed::Block RotationYaw = typed::rotation(
    trust_yaw_input_ ? tf2::getYaw(object.kinematics.pose_with_covariance.pose.orientation)
                     : yaw_state);
  const auto base_link_yaw = tf2::getYaw(self_transform.rotation);
  const typed::Block RotationBaseLink = typed::rotation(base_link_yaw);

  // depth from base_link to object
  const auto dx =
    object.kinematics.pose_with_covariance.pose.position.x - self_transform.translation.x;
  const auto dy =
    object.kinematics.pose_with_covariance.pose.position.y - self_transform.translation.y;
  const auto pose_diff_in_base_link = typed::rotated_vector(RotationBaseLink, {dx, dy});
  const auto depth = std::abs(pose_diff_in_base_link[0]);

  // 1. the position measurement, always available: its covariance need to be
  // rotated since it is in the vehicle coordinate system
  typed::Block R_xy;
  if (!object.kinematics.has_position_covariance) {
    // switch noise covariance in polar coordinate or cartesian coordinate
    const auto r_cov_y = use_polar_coordinate_in_measurement_noise_
                           ? depth * depth * ekf_params_.r_cov_x
                           : ekf_params_.r_cov_y;
    // xy in base_link coordinate
    R_xy = typed::rotated(RotationBaseLink, {ekf_params_.r_cov_x, 0, 0, r_cov_y});
  } else {
    // xy in vehicle coordinate
    const auto & covariance = object.kinematics.pose_with_covariance.covariance;
    R_xy = typed::rotated(
      RotationYaw, {covariance[XYZRPY_COV_IDX::X_X], covariance[XYZRPY_COV_IDX::X_Y],
                    covariance[XYZRPY_COV_IDX::Y_X], covariance[XYZRPY_COV_IDX::Y_Y]});
  }

  // 2. the yaw measurement, when the yaw is trusted and given, brought within a
  // quarter turn of the state's
  const bool object_has_orientation = object.kinematics.orientation_availability >
                                      0;  // 0: not available, 1: sign unknown, 2: available
  const bool enable_yaw_measurement = trust_yaw_input_ && object_has_orientation;
  const auto measured_yaw = [&] {
    auto obj_yaw = autoware_utils_math::normalize_radian(
      tf2::getYaw(object.kinematics.pose_with_covariance.pose.orientation));
    while (M_PI_2 <= yaw_state - obj_yaw) {
      obj_yaw = obj_yaw + M_PI;
    }
    while (M_PI_2 <= obj_yaw - yaw_state) {
      obj_yaw = obj_yaw - M_PI;
    }
    return obj_yaw;
  };

  // 3. the absolute velocity measurement, when the twist is trusted
  const bool enable_velocity_measurement = object.kinematics.has_twist && trust_twist_input_;
  const auto r_cov_vx = object.kinematics.has_twist_covariance
                          ? object.kinematics.twist_with_covariance.covariance[XYZRPY_COV_IDX::X_X]
                          : ekf_params_.r_cov_vx;

  // 4. EKF update by the measurements available: the position, then the yaw
  // and the velocity if any
  const auto update = [&]<typename Output, bool Yaw, bool Velocity>() {
    Output Y{};
    KalmanFilter::MeasModelMat<Output> C{};
    KalmanFilter::MeasMat<Output> R{};
    typed::set<0>(Y, object.kinematics.pose_with_covariance.pose.position.x);
    typed::set<1>(Y, object.kinematics.pose_with_covariance.pose.position.y);
    typed::set<0, IDX::X>(C, 1.0);
    typed::set<1, IDX::Y>(C, 1.0);
    typed::set_block<0, 0>(R, R_xy);
    if constexpr (Yaw) {
      typed::set<2>(Y, measured_yaw());
      typed::set<2, IDX::YAW>(C, 1.0);
      typed::set<2, 2>(R, ekf_params_.r_cov_yaw);
    }
    if constexpr (Velocity) {
      constexpr std::size_t row = Yaw ? 3 : 2;
      typed::set<row>(Y, object.kinematics.twist_with_covariance.twist.linear.x);
      typed::set<row, IDX::VX>(C, 1.0);
      typed::set<row, row>(R, r_cov_vx);
    }
    return ekf_.update(Y, C, R);
  };
  bool updated = false;
  if (enable_yaw_measurement && enable_velocity_measurement) {
    updated = update.template operator()<PositionYawSpeed, true, true>();
  } else if (enable_yaw_measurement) {
    updated = update.template operator()<PositionYaw, true, false>();
  } else if (enable_velocity_measurement) {
    updated = update.template operator()<PositionSpeed, false, true>();
  } else {
    updated = update.template operator()<Position, false, false>();
  }
  if (!updated) {
    RCLCPP_WARN(logger_, "Cannot update");
  }

  // 5. normalize: limit vx
  {
    State X_t = ekf_.x();
    const KalmanFilter::StateMat P_t = ekf_.p();
    const auto vx = typed::get<IDX::VX>(X_t);
    if (!(-max_vx_ <= vx && vx <= max_vx_)) {
      typed::set<IDX::VX>(X_t, vx < 0 ? -max_vx_ : max_vx_);
    }
    ekf_.init(X_t, P_t);
  }

  // 6. Filter z
  // first order low pass filter
  const float gain = filter_tau_ / (filter_tau_ + filter_dt_);
  z_ = gain * z_ + (1.0 - gain) * object.kinematics.pose_with_covariance.pose.position.z;
  return true;
}

bool ConstantTurnRateMotionTracker::measureWithShape(
  const autoware_perception_msgs::msg::DetectedObject & object)
{
  // just use first order low pass filter
  const float gain = filter_tau_ / (filter_tau_ + filter_dt_);

  if (object.shape.type == autoware_perception_msgs::msg::Shape::BOUNDING_BOX) {
    bounding_box_.length = gain * bounding_box_.length + (1.0 - gain) * object.shape.dimensions.x;
    bounding_box_.width = gain * bounding_box_.width + (1.0 - gain) * object.shape.dimensions.y;
    bounding_box_.height = gain * bounding_box_.height + (1.0 - gain) * object.shape.dimensions.z;
  } else if (object.shape.type == autoware_perception_msgs::msg::Shape::CYLINDER) {
    cylinder_.width = gain * cylinder_.width + (1.0 - gain) * object.shape.dimensions.x;
    cylinder_.height = gain * cylinder_.height + (1.0 - gain) * object.shape.dimensions.z;
  } else {
    return false;
  }

  return true;
}

bool ConstantTurnRateMotionTracker::measure(
  const autoware_perception_msgs::msg::DetectedObject & object, const rclcpp::Time & time,
  const geometry_msgs::msg::Transform & self_transform)
{
  const auto & current_classification = getClassification();
  object_ = object;
  if (
    autoware::object_recognition_utils::getHighestProbLabel(object.classification) ==
    Label::UNKNOWN) {
    setClassification(current_classification);
  }

  if (0.01 /*10msec*/ < std::fabs((time - last_update_time_).seconds())) {
    RCLCPP_WARN(
      logger_, "There is a large gap between predicted time and measurement time. (%f)",
      (time - last_update_time_).seconds());
  }

  measureWithPose(object, self_transform);
  measureWithShape(object);

  // (void)self_transform;  // currently do not use self vehicle position
  return true;
}

bool ConstantTurnRateMotionTracker::getTrackedObject(
  const rclcpp::Time & time, autoware_perception_msgs::msg::TrackedObject & object) const
{
  object = autoware::object_recognition_utils::toTrackedObject(object_);
  object.object_id = getUUID();
  object.classification = getClassification();

  // predict kinematics
  KalmanFilter tmp_ekf_for_no_update = ekf_;
  const double dt = (time - last_update_time_).seconds();
  if (0.001 /*1msec*/ < dt) {
    predict(dt, tmp_ekf_for_no_update);
  }
  const State & X_t = tmp_ekf_for_no_update.x();                 // predicted state
  const KalmanFilter::StateMat & P = tmp_ekf_for_no_update.p();  // predicted state

  auto & pose_with_cov = object.kinematics.pose_with_covariance;
  auto & twist_with_cov = object.kinematics.twist_with_covariance;
  // rotation matrix with yaw_
  const typed::Block R_yaw = typed::rotation(typed::get<IDX::YAW>(X_t));
  const typed::Block R_yaw_inv = typed::transposed(R_yaw);

  // position
  pose_with_cov.pose.position.x = typed::get<IDX::X>(X_t);
  pose_with_cov.pose.position.y = typed::get<IDX::Y>(X_t);
  pose_with_cov.pose.position.z = z_;
  // quaternion
  {
    double roll, pitch, yaw;
    tf2::Quaternion original_quaternion;
    tf2::fromMsg(object_.kinematics.pose_with_covariance.pose.orientation, original_quaternion);
    tf2::Matrix3x3(original_quaternion).getRPY(roll, pitch, yaw);
    tf2::Quaternion filtered_quaternion;
    filtered_quaternion.setRPY(roll, pitch, typed::get<IDX::YAW>(X_t));
    pose_with_cov.pose.orientation.x = filtered_quaternion.x();
    pose_with_cov.pose.orientation.y = filtered_quaternion.y();
    pose_with_cov.pose.orientation.z = filtered_quaternion.z();
    pose_with_cov.pose.orientation.w = filtered_quaternion.w();
    if (trust_yaw_input_) {
      object.kinematics.orientation_availability =
        autoware_perception_msgs::msg::TrackedObjectKinematics::SIGN_UNKNOWN;
    } else {
      object.kinematics.orientation_availability =
        autoware_perception_msgs::msg::TrackedObjectKinematics::UNAVAILABLE;
    }
  }
  // twist
  // twist need to converted to local coordinate
  const auto vx = typed::get<IDX::VX>(X_t);
  twist_with_cov.twist.linear.x = vx;

  // ===== covariance transformation =====
  // since covariance in EKF is in map coordinate and output should be in object coordinate,
  // we need to transform covariance
  // rotate covariance with -yaw
  const typed::Block P_xy = typed::rotated(R_yaw_inv, typed::get_block<IDX::X, IDX::X>(P));

  // position covariance
  constexpr double no_info_cov = 1e9;    // no information
  constexpr double z_cov = 1. * 1.;      // TODO(yukkysaito) Currently tentative
  constexpr double yaw_cov = 0.1 * 0.1;  // TODO(yukkysaito) Currently tentative

  pose_with_cov.covariance[XYZRPY_COV_IDX::X_X] = P_xy[0];
  pose_with_cov.covariance[XYZRPY_COV_IDX::X_Y] = P_xy[1];
  pose_with_cov.covariance[XYZRPY_COV_IDX::Y_X] = P_xy[2];
  pose_with_cov.covariance[XYZRPY_COV_IDX::Y_Y] = P_xy[3];
  pose_with_cov.covariance[XYZRPY_COV_IDX::Z_Z] = z_cov;
  pose_with_cov.covariance[XYZRPY_COV_IDX::ROLL_ROLL] = no_info_cov;
  pose_with_cov.covariance[XYZRPY_COV_IDX::PITCH_PITCH] = no_info_cov;
  pose_with_cov.covariance[XYZRPY_COV_IDX::YAW_YAW] = yaw_cov;

  // twist covariance
  constexpr double vz_cov = 0.2 * 0.2;  // TODO(Yoshi Ri) Currently tentative
  constexpr double wz_cov = 0.2 * 0.2;  // TODO(yukkysaito) Currently tentative

  twist_with_cov.covariance[XYZRPY_COV_IDX::X_X] = typed::get<IDX::VX, IDX::VX>(P);
  twist_with_cov.covariance[XYZRPY_COV_IDX::X_Y] = 0.0;
  twist_with_cov.covariance[XYZRPY_COV_IDX::Y_X] = 0.0;
  twist_with_cov.covariance[XYZRPY_COV_IDX::Y_Y] = no_info_cov;
  twist_with_cov.covariance[XYZRPY_COV_IDX::Z_Z] = vz_cov;
  twist_with_cov.covariance[XYZRPY_COV_IDX::ROLL_ROLL] = no_info_cov;
  twist_with_cov.covariance[XYZRPY_COV_IDX::PITCH_PITCH] = no_info_cov;
  twist_with_cov.covariance[XYZRPY_COV_IDX::YAW_YAW] = wz_cov;

  // set shape
  if (object.shape.type == autoware_perception_msgs::msg::Shape::BOUNDING_BOX) {
    object.shape.dimensions.x = bounding_box_.length;
    object.shape.dimensions.y = bounding_box_.width;
    object.shape.dimensions.z = bounding_box_.height;
  } else if (object.shape.type == autoware_perception_msgs::msg::Shape::CYLINDER) {
    object.shape.dimensions.x = cylinder_.width;
    object.shape.dimensions.y = cylinder_.width;
    object.shape.dimensions.z = cylinder_.height;
  } else if (object.shape.type == autoware_perception_msgs::msg::Shape::POLYGON) {
    const auto origin_yaw = tf2::getYaw(object_.kinematics.pose_with_covariance.pose.orientation);
    const auto ekf_pose_yaw = tf2::getYaw(pose_with_cov.pose.orientation);
    object.shape.footprint =
      autoware_utils_geometry::rotate_polygon(object.shape.footprint, origin_yaw - ekf_pose_yaw);
  }

  return true;
}

}  // namespace autoware::radar_object_tracker
