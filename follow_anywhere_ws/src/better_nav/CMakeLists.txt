cmake_minimum_required(VERSION 3.16)
project(better_nav)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(follow_anywhere_interfaces REQUIRED)
find_package(unitree_api REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(Threads REQUIRED)

# OSQP: use an installed one if there is one, otherwise build v1.0.0 statically.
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

add_executable(follow_leader_cpp src/main.cpp)
target_link_libraries(follow_leader_cpp Eigen3::Eigen ${OSQP_TARGET} Threads::Threads rclcpp::rclcpp
  ${follow_anywhere_interfaces_TARGETS} ${unitree_api_TARGETS}
  ${geometry_msgs_TARGETS} ${nav_msgs_TARGETS} ${std_msgs_TARGETS})

# Optional parts of the QP; the defaults are at the top of main.cpp.
foreach(flag NAV_WALL_LINES NAV_LOS NAV_THREE_POINTS)
  if(DEFINED ${flag})
    target_compile_definitions(follow_leader_cpp PRIVATE ${flag}=$<BOOL:${${flag}}>)
  endif()
endforeach()

install(TARGETS follow_leader_cpp DESTINATION lib/${PROJECT_NAME})

ament_package()
