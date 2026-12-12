cmake_minimum_required(VERSION 3.14)
project(autoware_lidar_marker_localizer)

# find dependencies
set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(autoware_cmake REQUIRED)
autoware_package()

### The typed covariances: TypedLinearAlgebra, SparseLinearAlgebra, mp-units
find_package(fcarouge-typed-linear-algebra REQUIRED)
find_package(fcarouge-sparse-linear-algebra REQUIRED)
find_package(mp-units REQUIRED)

find_package(PCL REQUIRED COMPONENTS common io)
include_directories(${PCL_INCLUDE_DIRS})
link_directories(${PCL_LIBRARY_DIRS})

ament_auto_add_library(${PROJECT_NAME} SHARED
  src/lidar_marker_localizer.cpp
  src/marker_detector.cpp
)

target_link_libraries(${PROJECT_NAME}
  ${PCL_LIBRARIES}
  fcarouge-typed-linear-algebra::tlinalg
  fcarouge-sparse-linear-algebra::slinalg
  mp-units::mp-units
)

rclcpp_components_register_node(${PROJECT_NAME}
  PLUGIN "autoware::lidar_marker_localizer::LidarMarkerLocalizer"
  EXECUTABLE ${PROJECT_NAME}_node
  EXECUTOR SingleThreadedExecutor
)


if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
  ament_auto_add_gtest(test_lidar_marker_localizer test/test_lidar_marker_localizer.cpp)
  target_include_directories(test_lidar_marker_localizer PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  ament_auto_add_gtest(test_typed_covariance test/test_typed_covariance.cpp)
  target_include_directories(test_typed_covariance PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
endif()

ament_auto_package(INSTALL_TO_SHARE
  config
  launch
)
