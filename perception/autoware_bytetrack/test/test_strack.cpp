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

#include "strack.h"

#include <gtest/gtest.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
// A box moving at a constant velocity, in pixels per frame
std::vector<float> box_at(const int frame)
{
  return {100.f + 4.f * frame, 50.f - 2.f * frame, 40.f + 0.5f * frame, 80.f + 1.f * frame};
}
}  // namespace

// A track of a box moving at a constant velocity converges on the box, and
// predicts it across missed frames.
TEST(STrackTest, TracksABoxAtConstantVelocity)
{
  STrack track(box_at(1), 0.9f, 0);
  track.activate(1);
  for (int frame = 2; frame <= 60; ++frame) {
    track.predict(frame);
    STrack detection(box_at(frame), 0.9f, 0);
    track.update(detection, frame, 0.9);
  }
  const std::vector<float> expected = box_at(60);
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_NEAR(track.tlwh[i], expected[i], 0.5f) << "element " << i;
  }

  // three frames without a detection: the prediction follows the velocity
  track.predict(63);
  track.static_tlwh();
  const std::vector<float> predicted = box_at(63);
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_NEAR(track.tlwh[i], predicted[i], 0.5f) << "element " << i;
  }
}

// The filter has 8 states and 4 outputs: other sizes in the parameters are
// rejected rather than read out of range.
TEST(STrackTest, RejectsOtherFilterSizes)
{
  STrack track(box_at(0), 0.9f, 0);
  const auto path = std::filesystem::temp_directory_path() / "bytetrack_kalman_filter_6.yaml";
  {
    std::ofstream file(path);
    file << "dt: 0.1\ndim_x: 6\ndim_z: 4\nq_cov_x: 0.1\nq_cov_y: 0.1\nq_cov_vx: 0.1\n"
            "q_cov_vy: 0.1\nr_cov_x: 0.1\nr_cov_y: 0.1\np0_cov_x: 100.0\np0_cov_y: 100.0\n"
            "p0_cov_vx: 100.0\np0_cov_vy: 100.0\n";
  }
  EXPECT_THROW(track.load_parameters(path.string()), std::invalid_argument);
  std::filesystem::remove(path);
}
