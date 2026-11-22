cmake_minimum_required(VERSION 3.8)
project(pioneer_aria_slam)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(tf2_ros REQUIRED)

if(DEFINED ENV{ARIA_ROOT})
  set(_aria_root_default "$ENV{ARIA_ROOT}")
else()
  set(_aria_root_default "/usr/local/Aria")
endif()
set(ARIA_ROOT "${_aria_root_default}" CACHE PATH "Path to ARIA root directory")
set(ARIA_INCLUDE_DIR "${ARIA_ROOT}/include")
set(ARIA_LIBRARY "${ARIA_ROOT}/lib/libAria.so")

if(NOT EXISTS "${ARIA_INCLUDE_DIR}/Aria.h")
  message(FATAL_ERROR "Could not find ARIA headers at ${ARIA_INCLUDE_DIR}. Set -DARIA_ROOT=/path/to/ARIA.")
endif()

if(NOT EXISTS "${ARIA_LIBRARY}")
  message(FATAL_ERROR "Could not find ARIA library at ${ARIA_LIBRARY}. Set -DARIA_ROOT=/path/to/ARIA.")
endif()

add_executable(pioneer_aria_ros2_slam_bridge
  src/pioneer_aria_ros2_slam_bridge.cpp
)

target_include_directories(pioneer_aria_ros2_slam_bridge PRIVATE
  "${ARIA_INCLUDE_DIR}"
)

ament_target_dependencies(pioneer_aria_ros2_slam_bridge
  geometry_msgs
  nav_msgs
  rclcpp
  sensor_msgs
  tf2
  tf2_geometry_msgs
  tf2_ros
)

target_link_libraries(pioneer_aria_ros2_slam_bridge
  "${ARIA_LIBRARY}"
  pthread
  dl
  rt
)

set_target_properties(pioneer_aria_ros2_slam_bridge PROPERTIES
  BUILD_RPATH "${ARIA_ROOT}/lib"
  INSTALL_RPATH "${ARIA_ROOT}/lib"
)

install(TARGETS pioneer_aria_ros2_slam_bridge
  DESTINATION lib/${PROJECT_NAME}
)

install(PROGRAMS
  scripts/scan_viz_republisher.py
  scripts/odometry_characterization.py
  scripts/straight_line_test.py
  scripts/stationary_drift_check.py
  scripts/rotation_test.py
  scripts/formation_pilot.py
  scripts/formation_campaign_a.py
  scripts/stopping_distance_test.py
  scripts/campaign_report.py
  scripts/scan_map_match.py
  scripts/inspection_mission.py
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY launch config rviz maps urdf meshes scripts
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
