/*
 * MIT License
 *
 * Copyright (c) 2021 Yifu Zhang
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

// Copyright 2023 TIER IV, Inc.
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

#include <ament_index_cpp/get_package_share_directory.hpp>

#include <boost/uuid/uuid_generators.hpp>

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace typed = autoware::bytetrack::typed;

// init static variable
bool STrack::_parameters_loaded = false;
STrack::KfParams STrack::_kf_parameters;

STrack::STrack(std::vector<float> input_tlwh, float score, int label)
{
  original_tlwh.resize(4);
  original_tlwh.assign(input_tlwh.begin(), input_tlwh.end());

  is_activated = false;
  track_id = 0;
  state = TrackState::New;

  tlwh.resize(4);
  tlbr.resize(4);

  static_tlwh();  // update object size
  static_tlbr();  // update object size
  frame_id = 0;
  tracklet_len = 0;
  this->score = score;
  start_frame = 0;
  this->label = label;

  // load static kf parameters: initialized once in program
  const std::string package_share_directory =
    ament_index_cpp::get_package_share_directory("autoware_bytetrack");
  const std::string default_config_path =
    package_share_directory + "/config/kalman_filter.param.yaml";
  if (!_parameters_loaded) {
    load_parameters(default_config_path);
    _parameters_loaded = true;
  }
}

STrack::~STrack()
{
}

void STrack::init_kalman_filter()
{
  // assert parameter is loaded
  assert(_parameters_loaded);

  // init kalman filter state: the box at rest, and the constant covariances
  typed::State X0{};
  typed::set<IDX::X1>(X0, this->original_tlwh[0]);
  typed::set<IDX::Y1>(X0, this->original_tlwh[1]);
  typed::set<IDX::X2>(X0, this->original_tlwh[2]);
  typed::set<IDX::Y2>(X0, this->original_tlwh[3]);
  const auto & k = _kf_parameters;
  const auto P0 = typed::diagonal<typed::StateCovariance>(
    k.p0_cov_x, k.p0_cov_y, k.p0_cov_x, k.p0_cov_y, k.p0_cov_vx, k.p0_cov_vy, k.p0_cov_vx,
    k.p0_cov_vy);
  const auto Q = typed::diagonal<typed::StateCovariance>(
    k.q_cov_x, k.q_cov_y, k.q_cov_x, k.q_cov_y, k.q_cov_vx, k.q_cov_vy, k.q_cov_vx, k.q_cov_vy);
  const auto R = typed::diagonal<typed::BoxCovariance>(k.r_cov_x, k.r_cov_y, k.r_cov_x, k.r_cov_y);
  this->kalman_filter_.init(X0, P0, Q, R);
}

/** init a tracklet */
void STrack::activate(int frame_id)
{
  this->track_id = this->next_id();
  this->unique_id = boost::uuids::random_generator()();

  // init kf
  init_kalman_filter();
  // reflect state
  reflect_state();

  this->tracklet_len = 0;
  this->state = TrackState::Tracked;
  this->is_activated = true;
  this->frame_id = frame_id;
  this->start_frame = frame_id;
}

void STrack::re_activate(STrack & new_track, int frame_id, bool new_id)
{
  // TODO(me): write kf update
  typed::Box measurement{};
  typed::set<IDX::X1>(measurement, new_track.tlwh[0]);
  typed::set<IDX::Y1>(measurement, new_track.tlwh[1]);
  typed::set<IDX::X2>(measurement, new_track.tlwh[2]);
  typed::set<IDX::Y2>(measurement, new_track.tlwh[3]);
  update_kalman_filter(measurement);

  reflect_state();

  this->tracklet_len = 0;
  this->state = TrackState::Tracked;
  this->is_activated = true;
  this->frame_id = frame_id;
  this->score = new_track.score;

  // In re-activation, we adopt new label as the current label
  this->label = new_track.label;
  if (new_id) {
    this->track_id = next_id();
    this->unique_id = boost::uuids::random_generator()();
  }
}

void STrack::update(STrack & new_track, int frame_id, double classification_decay_constant)
{
  this->frame_id = frame_id;
  this->tracklet_len++;

  // update
  // TODO(me): write update
  typed::Box measurement{};
  typed::set<IDX::X1>(measurement, new_track.tlwh[0]);
  typed::set<IDX::Y1>(measurement, new_track.tlwh[1]);
  typed::set<IDX::X2>(measurement, new_track.tlwh[2]);
  typed::set<IDX::Y2>(measurement, new_track.tlwh[3]);
  update_kalman_filter(measurement);

  reflect_state();

  this->state = TrackState::Tracked;
  this->is_activated = true;

  // Classification update algorithm
  // if new track label is the same, only update the score with decayed score or new score.
  // if new track label is different, we will:
  //       1. decay the existing score
  //       2. choose new/old label based on decayed score and new score

  if (this->label == new_track.label) {
    this->score =
      std::max(classification_decay_constant * this->score, static_cast<double>(new_track.score));
  } else {
    this->score = this->score * classification_decay_constant;
    if (this->score < new_track.score) {
      this->label = new_track.label;
      this->score = new_track.score;
    }
  }
}

/** reflect kalman filter state to current object variables*/
void STrack::reflect_state()
{
  // update tlwh
  static_tlwh();
  // update tlbr
  static_tlbr();
}

void STrack::static_tlwh()
{
  if (this->state == TrackState::New) {
    tlwh[0] = original_tlwh[0];
    tlwh[1] = original_tlwh[1];
    tlwh[2] = original_tlwh[2];
    tlwh[3] = original_tlwh[3];
    return;
  }
  // put kf state to tlwh
  const typed::State & X = this->kalman_filter_.x();
  tlwh[0] = typed::get<IDX::X1>(X);
  tlwh[1] = typed::get<IDX::Y1>(X);
  tlwh[2] = typed::get<IDX::X2>(X);
  tlwh[3] = typed::get<IDX::Y2>(X);
}

void STrack::static_tlbr()
{
  tlbr.clear();
  tlbr.assign(tlwh.begin(), tlwh.end());
  tlbr[2] += tlbr[0];
  tlbr[3] += tlbr[1];
}

std::vector<float> STrack::tlwh_to_xyah(std::vector<float> tlwh_tmp)
{
  std::vector<float> tlwh_output = tlwh_tmp;
  tlwh_output[0] += tlwh_output[2] / 2;
  tlwh_output[1] += tlwh_output[3] / 2;
  tlwh_output[2] /= tlwh_output[3];
  return tlwh_output;
}

std::vector<float> STrack::to_xyah()
{
  return tlwh_to_xyah(tlwh);
}

std::vector<float> STrack::tlbr_to_tlwh(std::vector<float> & tlbr)
{
  tlbr[2] -= tlbr[0];
  tlbr[3] -= tlbr[1];
  return tlbr;
}

void STrack::mark_lost()
{
  state = TrackState::Lost;
}

void STrack::mark_removed()
{
  state = TrackState::Removed;
}

int STrack::next_id()
{
  static int _count = 0;
  _count++;
  return _count;
}

int STrack::end_frame()
{
  return this->frame_id;
}

void STrack::multi_predict(std::vector<STrack *> & stracks)
{
  for (size_t i = 0; i < stracks.size(); i++) {
    if (stracks[i]->state != TrackState::Tracked) {
      // not tracked
    }
    // prediction
    stracks[i]->predict(stracks[i]->frame_id + 1);
    // TODO(me): write prediction
    stracks[i]->static_tlwh();
    stracks[i]->static_tlbr();
  }
}

void STrack::update_kalman_filter(const typed::Box & measurement)
{
  // assert parameter is loaded
  assert(_parameters_loaded);

  // update: the box observed, with the constant measurement noise
  if (!this->kalman_filter_.update(measurement)) {
    std::cerr << "Cannot update" << std::endl;
  }
}

void STrack::predict(const int frame_id)
{
  // check state is Tracked
  if (this->state != TrackState::Tracked) {
    // not tracked
    return;
  }

  // else do prediction, with the constant process noise
  const float time_elapsed = _kf_parameters.dt * (frame_id - this->frame_id);
  this->kalman_filter_.predict(typed::Duration{time_elapsed * mp_units::si::second});
}

void STrack::load_parameters(const std::string & path)
{
  YAML::Node config = YAML::LoadFile(path);
  // initialize ekf params
  // the filter's sizes are fixed: the box and its rates of change, observed
  // as the box
  if (config["dim_x"].as<int>() != 8 || config["dim_z"].as<int>() != 4) {
    throw std::invalid_argument(
      "autoware_bytetrack: the Kalman filter has 8 states and 4 outputs, dim_x: 8 and dim_z: 4");
  }
  _kf_parameters.q_cov_x = config["q_cov_x"].as<float>();
  _kf_parameters.q_cov_y = config["q_cov_y"].as<float>();
  _kf_parameters.q_cov_vx = config["q_cov_vx"].as<float>();
  _kf_parameters.q_cov_vy = config["q_cov_vy"].as<float>();
  _kf_parameters.r_cov_x = config["r_cov_x"].as<float>();
  _kf_parameters.r_cov_y = config["r_cov_y"].as<float>();
  _kf_parameters.p0_cov_x = config["p0_cov_x"].as<float>();
  _kf_parameters.p0_cov_y = config["p0_cov_y"].as<float>();
  _kf_parameters.p0_cov_vx = config["p0_cov_vx"].as<float>();
  _kf_parameters.p0_cov_vy = config["p0_cov_vy"].as<float>();
  _kf_parameters.dt = config["dt"].as<float>();
}
