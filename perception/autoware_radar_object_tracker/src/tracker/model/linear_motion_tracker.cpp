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

#include "autoware_radar_object_tracker/tracker/model/linear_motion_tracker.hpp"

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

// initialize static parameter
bool LinearMotionTracker::is_initialized_ = false;
LinearMotionTracker::EkfParams LinearMotionTracker::ekf_params_;
double LinearMotionTracker::max_vx_;
double LinearMotionTracker::max_vy_;
double LinearMotionTracker::filter_tau_;
double LinearMotionTracker::filter_dt_;
bool LinearMotionTracker::estimate_acc_;
bool LinearMotionTracker::trust_yaw_input_;
bool LinearMotionTracker::trust_twist_input_;
bool LinearMotionTracker::use_polar_coordinate_in_measurement_noise_;

LinearMotionTracker::LinearMotionTracker(
  const rclcpp::Time & time, const autoware_perception_msgs::msg::DetectedObject & object,
  const std::string & tracker_param_file, const std::uint8_t & /*label*/)
: Tracker(time, object.classification),
  logger_(rclcpp::get_logger("LinearMotionTracker")),
  last_update_time_(time),
  z_(object.kinematics.pose_with_covariance.pose.position.z)
{
  object_ = object;

  // load setting from yaml file
  if (!is_initialized_) {
    loadDefaultModelParameters(tracker_param_file);
    is_initialized_ = true;
  }
  // shape initialization
  bounding_box_ = {0.5, 0.5, 1.7};
  cylinder_ = {0.3, 1.7};

  // initialize the state: the position, the velocity along the heading
  State X{};
  typed::set<IDX::X>(X, object.kinematics.pose_with_covariance.pose.position.x);
  typed::set<IDX::Y>(X, object.kinematics.pose_with_covariance.pose.position.y);
  const auto yaw = tf2::getYaw(object.kinematics.pose_with_covariance.pose.orientation);
  z_ = object.kinematics.pose_with_covariance.pose.position.z;
  yaw_ = yaw;
  // radar object usually have twist; the acceleration starts at zero
  if (object.kinematics.has_twist) {
    const auto v = object.kinematics.twist_with_covariance.twist.linear.x;
    typed::set<IDX::VX>(X, v * std::cos(yaw));
    typed::set<IDX::VY>(X, v * std::sin(yaw));
  }

  // initialize the covariance, its 2 x 2 blocks of the position, the velocity,
  // and the acceleration given in the target vehicle coordinate system and
  // rotated by its yaw: P' = R P R^T
  KalmanFilter::StateMat P{};
  const typed::Block R = typed::rotation(yaw);
  typed::Block P_xy_local{ekf_params_.p0_cov_x, 0.0, 0.0, ekf_params_.p0_cov_y};
  typed::Block P_v_xy_local{ekf_params_.p0_cov_vx, 0.0, 0.0, ekf_params_.p0_cov_vy};
  const typed::Block P_a_xy_local{ekf_params_.p0_cov_ax, 0.0, 0.0, ekf_params_.p0_cov_ay};
  if (object.kinematics.has_position_covariance) {
    const auto & covariance = object.kinematics.pose_with_covariance.covariance;
    P_xy_local = {
      covariance[XYZRPY_COV_IDX::X_X], covariance[XYZRPY_COV_IDX::X_Y],
      covariance[XYZRPY_COV_IDX::Y_X], covariance[XYZRPY_COV_IDX::Y_Y]};
  }
  // covariance often written in object frame
  if (object.kinematics.has_twist_covariance) {
    const auto vx_cov = object.kinematics.twist_with_covariance.covariance[XYZRPY_COV_IDX::X_X];
    const auto vy_cov = object.kinematics.twist_with_covariance.covariance[XYZRPY_COV_IDX::Y_Y];
    P_v_xy_local = {vx_cov, 0.0, 0.0, vy_cov};
  }
  typed::set_block<IDX::X, IDX::X>(P, typed::rotated(R, P_xy_local));
  typed::set_block<IDX::VX, IDX::VX>(P, typed::rotated(R, P_v_xy_local));
  typed::set_block<IDX::AX, IDX::AX>(P, typed::rotated(R, P_a_xy_local));

  // init shape
  if (object.shape.type == autoware_perception_msgs::msg::Shape::BOUNDING_BOX) {
    bounding_box_ = {
      object.shape.dimensions.x, object.shape.dimensions.y, object.shape.dimensions.z};
  } else if (object.shape.type == autoware_perception_msgs::msg::Shape::CYLINDER) {
    cylinder_ = {object.shape.dimensions.x, object.shape.dimensions.z};
  }

  ekf_.init(X, P);
}

void LinearMotionTracker::loadDefaultModelParameters(const std::string & path)
{
  YAML::Node config = YAML::LoadFile(path);
  // initialize ekf params
  const float q_stddev_ax =
    config["default"]["ekf_params"]["process_noise_std"]["ax"].as<float>();  // [m/(s*s)]
  const float q_stddev_ay =
    config["default"]["ekf_params"]["process_noise_std"]["ay"].as<float>();  // [m/(s*s)]
  const float q_stddev_vx =
    config["default"]["ekf_params"]["process_noise_std"]["vx"].as<float>();  // [m/s]
  const float q_stddev_vy =
    config["default"]["ekf_params"]["process_noise_std"]["vy"].as<float>();  // [m/s]
  const float q_stddev_x =
    config["default"]["ekf_params"]["process_noise_std"]["x"].as<float>();  // [m]
  const float q_stddev_y =
    config["default"]["ekf_params"]["process_noise_std"]["y"].as<float>();  // [m]
  const float r_stddev_x =
    config["default"]["ekf_params"]["measurement_noise_std"]["x"].as<float>();  // [m]
  const float r_stddev_y =
    config["default"]["ekf_params"]["measurement_noise_std"]["y"].as<float>();  // [m]
  const float r_stddev_vx =
    config["default"]["ekf_params"]["measurement_noise_std"]["vx"].as<float>();  // [m]
  const float r_stddev_vy =
    config["default"]["ekf_params"]["measurement_noise_std"]["vy"].as<float>();  // [m]
  const float p0_stddev_x =
    config["default"]["ekf_params"]["initial_covariance_std"]["x"].as<float>();  // [m/s]
  const float p0_stddev_y =
    config["default"]["ekf_params"]["initial_covariance_std"]["y"].as<float>();  // [m/s]
  const float p0_stddev_vx =
    config["default"]["ekf_params"]["initial_covariance_std"]["vx"].as<float>();  // [m/(s)]
  const float p0_stddev_vy =
    config["default"]["ekf_params"]["initial_covariance_std"]["vy"].as<float>();  // [m/(s)]
  const float p0_stddev_ax =
    config["default"]["ekf_params"]["initial_covariance_std"]["ax"].as<float>();  // [m/(s*s)]
  const float p0_stddev_ay =
    config["default"]["ekf_params"]["initial_covariance_std"]["ay"].as<float>();  // [m/(s*s)]
  estimate_acc_ = config["default"]["ekf_params"]["estimate_acc"].as<bool>();
  trust_yaw_input_ = config["default"]["trust_yaw_input"].as<bool>(false);      // default false
  trust_twist_input_ = config["default"]["trust_twist_input"].as<bool>(false);  // default false
  use_polar_coordinate_in_measurement_noise_ =
    config["default"]["use_polar_coordinate_in_measurement_noise"].as<bool>(
      false);  // default false
  ekf_params_.q_cov_ax = std::pow(q_stddev_ax, 2.0);
  ekf_params_.q_cov_ay = std::pow(q_stddev_ay, 2.0);
  ekf_params_.q_cov_vx = std::pow(q_stddev_vx, 2.0);
  ekf_params_.q_cov_vy = std::pow(q_stddev_vy, 2.0);
  ekf_params_.q_cov_x = std::pow(q_stddev_x, 2.0);
  ekf_params_.q_cov_y = std::pow(q_stddev_y, 2.0);
  ekf_params_.r_cov_x = std::pow(r_stddev_x, 2.0);
  ekf_params_.r_cov_y = std::pow(r_stddev_y, 2.0);
  ekf_params_.r_cov_vx = std::pow(r_stddev_vx, 2.0);
  ekf_params_.r_cov_vy = std::pow(r_stddev_vy, 2.0);
  ekf_params_.p0_cov_x = std::pow(p0_stddev_x, 2.0);
  ekf_params_.p0_cov_y = std::pow(p0_stddev_y, 2.0);
  ekf_params_.p0_cov_vx = std::pow(p0_stddev_vx, 2.0);
  ekf_params_.p0_cov_vy = std::pow(p0_stddev_vy, 2.0);
  ekf_params_.p0_cov_ax = std::pow(p0_stddev_ax, 2.0);
  ekf_params_.p0_cov_ay = std::pow(p0_stddev_ay, 2.0);

  // lpf filter parameters
  filter_tau_ = config["default"]["low_pass_filter"]["time_constant"].as<float>(1.0);  // [s]
  filter_dt_ = config["default"]["low_pass_filter"]["sampling_time"].as<float>(0.1);   // [s]

  // limitation
  // (TODO): this may be written in another yaml file based on classify result
  const float max_speed_kmph = config["default"]["limit"]["max_speed"].as<float>();  // [km/h]
  max_vx_ = autoware_utils_math::kmph2mps(max_speed_kmph);                           // [m/s]
  max_vy_ = autoware_utils_math::kmph2mps(max_speed_kmph);                           // [rad/s]
}

bool LinearMotionTracker::predict(const rclcpp::Time & time)
{
  const double dt = (time - last_update_time_).seconds();
  bool ret = predict(dt, ekf_);
  if (ret) {
    last_update_time_ = time;
  }
  return ret;
}

bool LinearMotionTracker::predict(const double dt, KalmanFilter & ekf) const
{
  /*  == Linear model ==
   *
   *  x_{k+1} = x_k + dt * vx_k + 0.5 * dt^2 * ax_k
   *  y_{k+1} = y_k + dt * vy_k + 0.5 * dt^2 * ay_k
   *  vx_{k+1} = vx_k + dt * ax_k
   *  vy_{k+1} = vy_k + dt * ay_k
   *  ax_{k+1} = ax_k
   *  ay_{k+1} = ay_k
   */

  /*  == state transition matrix ==
   *
   * A = [1, 0, dt, 0,  0.5 * dt^2, 0,
   *      0, 1, 0,  dt, 0, 0.5 * dt^2,
   *      0, 0, 1,  0,  dt,         0,
   *      0, 0, 0,  1,  0,          dt,
   *      0, 0, 0,  0,  1,          0,
   *      0, 0, 0,  0,  0,          1]
   */
  // estimate acc
  const double acc_coeff = estimate_acc_ ? 1.0 : 0.0;

  // X t
  const State & X_t = ekf.x();
  const auto x = typed::get<IDX::X>(X_t);
  const auto y = typed::get<IDX::Y>(X_t);
  const auto vx = typed::get<IDX::VX>(X_t);
  const auto vy = typed::get<IDX::VY>(X_t);
  const auto ax = typed::get<IDX::AX>(X_t);
  const auto ay = typed::get<IDX::AY>(X_t);

  // X t+1
  State X_next_t{};
  typed::set<IDX::X>(X_next_t, x + vx * dt + 0.5 * ax * dt * dt * acc_coeff);
  typed::set<IDX::Y>(X_next_t, y + vy * dt + 0.5 * ay * dt * dt * acc_coeff);
  typed::set<IDX::VX>(X_next_t, vx + ax * dt * acc_coeff);
  typed::set<IDX::VY>(X_next_t, vy + ay * dt * acc_coeff);
  typed::set<IDX::AX>(X_next_t, ax);
  typed::set<IDX::AY>(X_next_t, ay);

  // A: state transition matrix
  KalmanFilter::ProcessMat A{typed::identity<KalmanFilter::ProcessMat>};
  typed::set<IDX::X, IDX::VX>(A, dt);
  typed::set<IDX::Y, IDX::VY>(A, dt);
  typed::set<IDX::X, IDX::AX>(A, 0.5 * dt * dt * acc_coeff);
  typed::set<IDX::Y, IDX::AY>(A, 0.5 * dt * dt * acc_coeff);
  typed::set<IDX::VX, IDX::AX>(A, dt * acc_coeff);
  typed::set<IDX::VY, IDX::AY>(A, dt * acc_coeff);

  // system noise in local coordinate: a diagonal matrix of the position, the
  // velocity, and the acceleration noises, each pair rotated according to the
  // vehicle yaw because q_cov_x and y are in the vehicle coordinate system:
  // [R 0 0]             [R^T 0 0]
  // [0 R 0] * Q_local * [0 R^T 0]
  // [0 0 R]             [0 0 R^T]
  const typed::Block R = typed::rotation(yaw_);
  KalmanFilter::StateMat Q{};
  typed::set_block<IDX::X, IDX::X>(
    Q, typed::rotated(R, {ekf_params_.q_cov_x, 0.0, 0.0, ekf_params_.q_cov_y}));
  typed::set_block<IDX::VX, IDX::VX>(
    Q, typed::rotated(R, {ekf_params_.q_cov_vx, 0.0, 0.0, ekf_params_.q_cov_vy}));
  typed::set_block<IDX::AX, IDX::AX>(
    Q, typed::rotated(R, {ekf_params_.q_cov_ax, 0.0, 0.0, ekf_params_.q_cov_ay}));

  // call kalman filter library
  if (!ekf.predict(X_next_t, A, Q)) {
    RCLCPP_WARN(logger_, "Cannot predict");
  }

  return true;
}

bool LinearMotionTracker::measureWithPose(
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

  // rotation matrix
  const typed::Block RotationYaw =
    trust_yaw_input_
      ? typed::rotation(tf2::getYaw(object.kinematics.pose_with_covariance.pose.orientation))
      : typed::rotation(yaw_);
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

  // 2. the linear velocity measurement, in the target vehicle coordinate
  // system, when the twist is trusted: the update is of the position, or of
  // the position and the velocity
  const bool enable_velocity_measurement = object.kinematics.has_twist && trust_twist_input_;
  bool updated = false;
  if (enable_velocity_measurement) {
    const auto & twist = object.kinematics.twist_with_covariance;
    const auto v_xy =
      typed::rotated_vector(RotationYaw, {twist.twist.linear.x, twist.twist.linear.y});
    const typed::Block R_v_xy =
      !object.kinematics.has_twist_covariance
        ? typed::rotated(RotationBaseLink, {ekf_params_.r_cov_vx, 0, 0, ekf_params_.r_cov_vy})
        : typed::rotated(
            RotationYaw,
            {twist.covariance[XYZRPY_COV_IDX::X_X], 0, 0, twist.covariance[XYZRPY_COV_IDX::Y_Y]});

    PositionVelocity Y{};
    typed::set<0>(Y, object.kinematics.pose_with_covariance.pose.position.x);
    typed::set<1>(Y, object.kinematics.pose_with_covariance.pose.position.y);
    typed::set<2>(Y, v_xy[0]);
    typed::set<3>(Y, v_xy[1]);
    KalmanFilter::MeasModelMat<PositionVelocity> C{};
    typed::set<0, IDX::X>(C, 1.0);
    typed::set<1, IDX::Y>(C, 1.0);
    typed::set<2, IDX::VX>(C, 1.0);
    typed::set<3, IDX::VY>(C, 1.0);
    KalmanFilter::MeasMat<PositionVelocity> R{};
    typed::set_block<0, 0>(R, R_xy);
    typed::set_block<2, 2>(R, R_v_xy);
    updated = ekf_.update(Y, C, R);
  } else {
    Position Y{};
    typed::set<0>(Y, object.kinematics.pose_with_covariance.pose.position.x);
    typed::set<1>(Y, object.kinematics.pose_with_covariance.pose.position.y);
    KalmanFilter::MeasModelMat<Position> C{};
    typed::set<0, IDX::X>(C, 1.0);
    typed::set<1, IDX::Y>(C, 1.0);
    KalmanFilter::MeasMat<Position> R{};
    typed::set_block<0, 0>(R, R_xy);
    updated = ekf_.update(Y, C, R);
  }
  // 3. EKF update
  if (!updated) {
    RCLCPP_WARN(logger_, "Cannot update");
  }

  // 4. normalize: limit vx, vy
  {
    State X_t = ekf_.x();
    const KalmanFilter::StateMat P_t = ekf_.p();
    const auto vx = typed::get<IDX::VX>(X_t);
    if (!(-max_vx_ <= vx && vx <= max_vx_)) {
      typed::set<IDX::VX>(X_t, vx < 0 ? -max_vx_ : max_vx_);
    }
    const auto vy = typed::get<IDX::VY>(X_t);
    if (!(-max_vy_ <= vy && vy <= max_vy_)) {
      typed::set<IDX::VY>(X_t, vy < 0 ? -max_vy_ : max_vy_);
    }
    ekf_.init(X_t, P_t);
  }

  // 5. Filter z and yaw
  // first order low pass filter
  const float gain = filter_tau_ / (filter_tau_ + filter_dt_);
  z_ = gain * z_ + (1.0 - gain) * object.kinematics.pose_with_covariance.pose.position.z;
  // get yaw from twist atan
  const State & X_t = ekf_.x();
  const auto twist_yaw = std::atan2(
    typed::get<IDX::VY>(X_t),
    typed::get<IDX::VX>(X_t));  // calc from lateral and longitudinal velocity
  if (trust_yaw_input_) {
    yaw_ = gain * yaw_ + (1.0 - gain) * twist_yaw;
  } else {
    yaw_ = twist_yaw;
  }
  return true;
}

bool LinearMotionTracker::measureWithShape(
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

bool LinearMotionTracker::measure(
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

bool LinearMotionTracker::getTrackedObject(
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
  auto & acceleration_with_cov = object.kinematics.acceleration_with_covariance;
  // rotation matrix with yaw_
  const typed::Block R_yaw = typed::rotation(yaw_);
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
    filtered_quaternion.setRPY(roll, pitch, yaw_);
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
  const auto vy = typed::get<IDX::VY>(X_t);
  // rotate this vector with -yaw
  const auto v_local = typed::rotated_vector(R_yaw_inv, {vx, vy});
  twist_with_cov.twist.linear.x = v_local[0];
  twist_with_cov.twist.linear.y = v_local[1];

  // acceleration
  // acceleration need to converted to local coordinate
  const auto ax = typed::get<IDX::AX>(X_t);
  const auto ay = typed::get<IDX::AY>(X_t);
  // rotate this vector with -yaw
  const auto a_local = typed::rotated_vector(R_yaw_inv, {ax, ay});
  acceleration_with_cov.accel.linear.x = a_local[0];
  acceleration_with_cov.accel.linear.y = a_local[1];

  // ===== covariance transformation =====
  // since covariance in EKF is in map coordinate and output should be in object coordinate,
  // we need to transform covariance
  // the 2 x 2 blocks of the position, the velocity, and the acceleration,
  // rotated with -yaw
  const typed::Block P_xy = typed::rotated(R_yaw_inv, typed::get_block<IDX::X, IDX::X>(P));
  const typed::Block P_v_xy = typed::rotated(R_yaw_inv, typed::get_block<IDX::VX, IDX::VX>(P));
  const typed::Block P_a_xy = typed::rotated(R_yaw_inv, typed::get_block<IDX::AX, IDX::AX>(P));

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

  twist_with_cov.covariance[XYZRPY_COV_IDX::X_X] = P_v_xy[0];
  twist_with_cov.covariance[XYZRPY_COV_IDX::X_Y] = P_v_xy[1];
  twist_with_cov.covariance[XYZRPY_COV_IDX::Y_X] = P_v_xy[2];
  twist_with_cov.covariance[XYZRPY_COV_IDX::Y_Y] = P_v_xy[3];
  twist_with_cov.covariance[XYZRPY_COV_IDX::Z_Z] = vz_cov;
  twist_with_cov.covariance[XYZRPY_COV_IDX::ROLL_ROLL] = no_info_cov;
  twist_with_cov.covariance[XYZRPY_COV_IDX::PITCH_PITCH] = no_info_cov;
  twist_with_cov.covariance[XYZRPY_COV_IDX::YAW_YAW] = wz_cov;

  // acceleration covariance
  acceleration_with_cov.covariance[XYZRPY_COV_IDX::X_X] = P_a_xy[0];
  acceleration_with_cov.covariance[XYZRPY_COV_IDX::X_Y] = P_a_xy[1];
  acceleration_with_cov.covariance[XYZRPY_COV_IDX::Y_X] = P_a_xy[2];
  acceleration_with_cov.covariance[XYZRPY_COV_IDX::Y_Y] = P_a_xy[3];
  acceleration_with_cov.covariance[XYZRPY_COV_IDX::Z_Z] = no_info_cov;
  acceleration_with_cov.covariance[XYZRPY_COV_IDX::ROLL_ROLL] = no_info_cov;
  acceleration_with_cov.covariance[XYZRPY_COV_IDX::PITCH_PITCH] = no_info_cov;
  acceleration_with_cov.covariance[XYZRPY_COV_IDX::YAW_YAW] = no_info_cov;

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
