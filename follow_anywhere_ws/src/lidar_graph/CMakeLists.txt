# Build file of the lidar_graph package (lidar_obstacles with a rolling bit-history grid + object graph).
cmake_minimum_required(VERSION 3.16)
project(lidar_graph)

# C++20 (<bit>: popcount, countr_zero), built optimised (Release) unless told otherwise, with extra compiler warnings.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra)
# The grid passes are plain loops written for the auto-vectoriser: -O3, and the build machine's SIMD (AVX2 on the
# laptop, NEON on ARM) unless LIDAR_GRAPH_NATIVE=OFF (for binaries copied to another machine).
option(LIDAR_GRAPH_NATIVE "build for this machine's CPU (-march=native)" ON)
if(CMAKE_BUILD_TYPE STREQUAL "Release")
  add_compile_options(-O3)
  if(LIDAR_GRAPH_NATIVE)
    add_compile_options(-march=native)
  endif()
endif()

# Libraries the code uses (ROS messages and Eigen for the Kalman filter matrices).
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(follow_anywhere_interfaces REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(rosbag2_cpp REQUIRED)
find_package(ament_index_cpp REQUIRED)

# Core: no ROS, so it can be unit tested on its own.
add_library(lidar_graph_core STATIC
  src/cloud_filter.cpp
  src/cluster_tracker.cpp
  src/fusion.cpp
  src/rolling_grid.cpp
  src/object_graph.cpp
  src/graph_clusters.cpp
  src/pipeline.cpp)
target_include_directories(lidar_graph_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(lidar_graph_core PUBLIC Eigen3::Eigen)
set_target_properties(lidar_graph_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

# The ROS node: lidar_graph_node.cpp, linked with the core library and the ROS message libraries.
add_executable(lidar_graph_node src/lidar_graph_node.cpp)
target_link_libraries(lidar_graph_node lidar_graph_core rclcpp::rclcpp
  ${sensor_msgs_TARGETS} ${nav_msgs_TARGETS} ${geometry_msgs_TARGETS}
  ${std_msgs_TARGETS} ${visualization_msgs_TARGETS} ${follow_anywhere_interfaces_TARGETS})

# Offline evaluator: reads a bag (cloud + odometry + camera leader) and runs the pipeline over it (tools/bag_eval.cpp).
add_executable(lidar_graph_bag_eval tools/bag_eval.cpp)
target_include_directories(lidar_graph_bag_eval PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(lidar_graph_bag_eval lidar_graph_core rclcpp::rclcpp rosbag2_cpp::rosbag2_cpp ament_index_cpp::ament_index_cpp
  ${sensor_msgs_TARGETS} ${nav_msgs_TARGETS} ${follow_anywhere_interfaces_TARGETS})

# Install the node, and the config and launch folders so `ros2 launch lidar_graph ...` finds them.
install(TARGETS lidar_graph_node lidar_graph_bag_eval DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})

# Unit tests (test/test_core.cpp) against the core library; run with `colcon test`.
if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_core test/test_core.cpp)
  target_link_libraries(test_core lidar_graph_core)
  ament_add_gtest(test_graph test/test_graph.cpp)
  target_link_libraries(test_graph lidar_graph_core)
endif()

ament_package()
