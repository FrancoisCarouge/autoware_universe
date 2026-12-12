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

#include "autoware_radar_object_tracker/tracker/model/constant_turn_rate_motion_tracker.hpp"
#include "autoware_radar_object_tracker/tracker/model/linear_motion_tracker.hpp"

#include <rclcpp/time.hpp>

#include <autoware_perception_msgs/msg/detected_object.hpp>
#include <autoware_perception_msgs/msg/tracked_object.hpp>
#include <geometry_msgs/msg/transform.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

namespace
{
using autoware::radar_object_tracker::ConstantTurnRateMotionTracker;
using autoware::radar_object_tracker::LinearMotionTracker;
using autoware_perception_msgs::msg::DetectedObject;
using autoware_perception_msgs::msg::TrackedObject;

// A car detected at (x, 0), heading along x, with a twist of speed v
DetectedObject car_at(const double x, const double v)
{
  DetectedObject object;
  autoware_perception_msgs::msg::ObjectClassification classification;
  classification.label = autoware_perception_msgs::msg::ObjectClassification::CAR;
  classification.probability = 1.0;
  object.classification.push_back(classification);
  object.kinematics.pose_with_covariance.pose.position.x = x;
  object.kinematics.pose_with_covariance.pose.orientation.w = 1.0;
  object.kinematics.has_twist = true;
  object.kinematics.twist_with_covariance.twist.linear.x = v;
  object.shape.type = autoware_perception_msgs::msg::Shape::BOUNDING_BOX;
  object.shape.dimensions.x = 4.0;
  object.shape.dimensions.y = 2.0;
  object.shape.dimensions.z = 1.5;
  return object;
}

// The package's tracker parameters, with one line replaced
std::string parameters(const std::string & name, const std::string & from, const std::string & to)
{
  std::ifstream source(std::string{TRACKING_CONFIG_DIRECTORY} + name + ".yaml");
  std::stringstream text;
  text << source.rdbuf();
  std::string content = text.str();
  if (!from.empty()) {
    content.replace(content.find(from), from.size(), to);
  }
  const auto path = std::filesystem::temp_directory_path() / (name + "_test.yaml");
  std::ofstream(path) << content;
  return path.string();
}
}  // namespace

// With the twist trusted, a measurement holds the position and the speed: the
// update uses both, and the track follows a car that starts to move.
TEST(ConstantTurnRateMotionTrackerTest, UpdatesWithTrustedTwist)
{
  const auto path = parameters(
    "constant_turn_rate_motion_tracker", "trust_twist_input: false", "trust_twist_input: true");
  rclcpp::Time time(0, 0, RCL_ROS_TIME);
  ConstantTurnRateMotionTracker tracker(time, car_at(0.0, 0.0), path, 0);
  const geometry_msgs::msg::Transform self;
  for (int step = 1; step <= 50; ++step) {
    time = rclcpp::Time(std::int64_t{step} * 100'000'000, RCL_ROS_TIME);
    tracker.predict(time);
    tracker.measure(car_at(1.0 * step, 10.0), time, self);
  }
  TrackedObject tracked;
  tracker.getTrackedObject(time, tracked);
  EXPECT_NEAR(tracked.kinematics.pose_with_covariance.pose.position.x, 50.0, 2.0);
  EXPECT_NEAR(tracked.kinematics.twist_with_covariance.twist.linear.x, 10.0, 1.0);
}

// The initial acceleration covariance is the configured one, on both axes.
TEST(LinearMotionTrackerTest, InitialAccelerationCovariance)
{
  const auto path = parameters("linear_motion_tracker", "", "");
  const rclcpp::Time time(0, 0, RCL_ROS_TIME);
  const LinearMotionTracker tracker(time, car_at(0.0, 0.0), path, 0);
  TrackedObject tracked;
  tracker.getTrackedObject(time, tracked);
  const auto & covariance = tracked.kinematics.acceleration_with_covariance.covariance;
  EXPECT_DOUBLE_EQ(covariance[0], 1000.0 * 1000.0);  // ax, configured 1000 m/s^2
  EXPECT_DOUBLE_EQ(covariance[7], 1000.0 * 1000.0);  // ay
}
