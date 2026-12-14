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

#ifndef AUTOWARE__IMU_CORRECTOR__TYPED_LINEAR_ALGEBRA_HPP_
#define AUTOWARE__IMU_CORRECTOR__TYPED_LINEAR_ALGEBRA_HPP_

#include <autoware/typed_linear_algebra/kalman.hpp>
#include <autoware/typed_linear_algebra/typed_linear_algebra.hpp>

// The typed linear algebra of this package: Autoware's adapter of the libraries
namespace autoware::imu_corrector::typed
{
using namespace autoware::typed_linear_algebra;  // NOLINT(build/namespaces)
}  // namespace autoware::imu_corrector::typed

#endif  // AUTOWARE__IMU_CORRECTOR__TYPED_LINEAR_ALGEBRA_HPP_
