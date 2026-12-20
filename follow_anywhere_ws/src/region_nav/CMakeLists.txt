# region_nav: lidar_graph's lidar part + a free region (convex polygon of at most Z lines, rectangle + IRIS) instead
# of the obstacle list, and better_nav's MPC with that region as control-barrier rows.
cmake_minimum_required(VERSION 3.16)
project(region_nav)

# C++20 (<bit>: popcount, countr_zero), built optimised (Release) unless told otherwise, with extra compiler warnings.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra)
# The grid passes are plain loops written for the auto-vectoriser (see lidar_graph): -O3 and the build machine's SIMD
# unless REGION_NAV_NATIVE=OFF (for binaries copied to another machine).
option(REGION_NAV_NATIVE "build for this machine's CPU (-march=native)" ON)
if(CMAKE_BUILD_TYPE STREQUAL "Release")
  add_compile_options(-O3)
  if(REGION_NAV_NATIVE)
    add_compile_options(-march=native)
  endif()
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(follow_anywhere_interfaces REQUIRED)
find_package(unitree_api REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(Threads REQUIRED)

# OSQP: use an installed one if there is one, otherwise build v1.0.0 statically (as better_nav).
find_package(osqp 1.0 QUIET)
if(NOT osqp_FOUND)
  include(FetchContent)
  set(OSQP_BUILD_SHARED_LIB OFF CACHE BOOL "" FORCE)
  set(OSQP_BUILD_DEMO_EXE OFF CACHE BOOL "" FORCE)
  set(OSQP_BUILD_UNITTESTS OFF CACHE BOOL "" FORCE)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
  FetchContent_Declare(osqp
    GIT_REPOSITORY https://github.com/osqp/osqp.git
    GIT_TAG v1.0.0
    GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(osqp)
endif()
if(TARGET osqp::osqpstatic)
  set(OSQP_TARGET osqp::osqpstatic)
elseif(TARGET osqpstatic)
  set(OSQP_TARGET osqpstatic)
else()
  set(OSQP_TARGET osqp::osqp)
endif()

# Lidar core (copied from lidar_graph) + the free region. No ROS, so it can be unit tested on its own.
add_library(region_nav_core STATIC
  src/cloud_filter.cpp
  src/cluster_tracker.cpp
  src/fusion.cpp
  src/rolling_grid.cpp
  src/object_graph.cpp
  src/graph_clusters.cpp
  src/pipeline.cpp
  src/free_region.cpp)
target_include_directories(region_nav_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(region_nav_core PUBLIC Eigen3::Eigen)
set_target_properties(region_nav_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Lidar node: perception's lidar part, fused with the camera, publishing the free region.
add_executable(lidar_region_node src/lidar_region_node.cpp)
target_link_libraries(lidar_region_node region_nav_core rclcpp::rclcpp
  ${sensor_msgs_TARGETS} ${nav_msgs_TARGETS} ${geometry_msgs_TARGETS}
  ${std_msgs_TARGETS} ${visualization_msgs_TARGETS} ${follow_anywhere_interfaces_TARGETS})

# MPC: leader following inside the free region (OSQP on its own thread).
add_executable(follow_leader_region src/follow_leader.cpp)
target_link_libraries(follow_leader_region Eigen3::Eigen ${OSQP_TARGET} Threads::Threads rclcpp::rclcpp
  ${follow_anywhere_interfaces_TARGETS} ${unitree_api_TARGETS}
  ${geometry_msgs_TARGETS} ${nav_msgs_TARGETS} ${std_msgs_TARGETS})

install(TARGETS lidar_region_node follow_leader_region DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_free_region test/test_free_region.cpp)
  target_link_libraries(test_free_region region_nav_core)
endif()

ament_package()
