// ROS helpers shared by lidar_graph_node and the bag evaluator: message -> core types, robot pose history.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <optional>
#include <vector>

#include "builtin_interfaces/msg/time.hpp"
#include "geometry_msgs/msg/quaternion.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "sensor_msgs/msg/point_field.hpp"

#include "lidar_graph/types.hpp"

namespace lidar_graph
{

using sensor_msgs::msg::PointCloud2;
using sensor_msgs::msg::PointField;

// Pose history
// How many seconds of odometry poses are kept, and how far outside the stored poses a lookup may be.
constexpr double POSE_HISTORY_SECONDS = 3.0;
constexpr double POSE_MAX_GAP_SECONDS = 0.5;   // a lookup farther than this from any sample fails

// One odometry pose and the Go2-clock time it was measured at.
struct PoseSample
{
  double seconds = 0.0;
  Pose2 pose;
};

// ROS time stamp (seconds + nanoseconds) -> seconds as one double.
inline double ConvertStampToSeconds(const builtin_interfaces::msg::Time & stamp)
{
  return static_cast<double>(stamp.sec) + 1e-9 * static_cast<double>(stamp.nanosec);
}

// Heading (yaw, rotation around z) from a quaternion orientation, standard formula.
inline double CalculateHeading(const geometry_msgs::msg::Quaternion & orientation)
{
  return std::atan2(2.0 * (orientation.w * orientation.z + orientation.x * orientation.y),
    1.0 - 2.0 * (orientation.y * orientation.y + orientation.z * orientation.z));
}

// Brings an angle back into -pi..pi (e.g. 3.5 rad -> -2.78 rad), so the difference between two headings
// across +-pi is the short way round.
inline double WrapAngle(double angle)
{
  return std::atan2(std::sin(angle), std::cos(angle));
}

// x, y, z of a PointCloud2 (float32 or float64 fields), in the cloud's frame.
// A PointCloud2 is a block of raw bytes: every point is point_step bytes long, and the "fields" list says at
// which byte offset (and in which number type) x, y and z sit inside a point. Returns an empty list when the
// message has no usable x/y/z fields or is shorter than it claims.
inline std::vector<Point3> ReadCloudPoints(const PointCloud2 & cloudMessage)
{
  // Find the offset and type of the x, y and z fields.
  int fieldOffsets[3] = {-1, -1, -1};
  uint8_t fieldTypes[3] = {0, 0, 0};
  const char * fieldNames[3] = {"x", "y", "z"};
  for (const auto & field : cloudMessage.fields) {
    for (int axis = 0; axis < 3; ++axis) {
      if (field.name == fieldNames[axis]) {
        fieldOffsets[axis] = static_cast<int>(field.offset);
        fieldTypes[axis] = field.datatype;
      }
    }
  }
  // All three must exist and be 32- or 64-bit floats.
  std::vector<Point3> cloudPoints;
  for (int axis = 0; axis < 3; ++axis) {
    if (fieldOffsets[axis] < 0 || (fieldTypes[axis] != PointField::FLOAT32 && fieldTypes[axis] != PointField::FLOAT64)) {
      return cloudPoints;
    }
  }
  // The data must be at least as long as width * height points.
  const std::size_t pointCount = static_cast<std::size_t>(cloudMessage.width) * cloudMessage.height;
  if (cloudMessage.point_step == 0 || cloudMessage.data.size() < pointCount * cloudMessage.point_step) {
    return cloudPoints;
  }
  cloudPoints.reserve(pointCount);
  // Reads one field of one point. memcpy is used instead of casting the byte pointer, because the bytes may not
  // be aligned for a float/double.
  auto ReadField = [&](const uint8_t * pointStart, int axis) {
      if (fieldTypes[axis] == PointField::FLOAT32) {
        float floatValue;
        std::memcpy(&floatValue, pointStart + fieldOffsets[axis], sizeof floatValue);
        return static_cast<double>(floatValue);
      }
      double doubleValue;
      std::memcpy(&doubleValue, pointStart + fieldOffsets[axis], sizeof doubleValue);
      return doubleValue;
    };
  for (std::size_t pointIndex = 0; pointIndex < pointCount; ++pointIndex) {
    const uint8_t * pointStart = cloudMessage.data.data() + pointIndex * cloudMessage.point_step;
    cloudPoints.push_back({ReadField(pointStart, 0), ReadField(pointStart, 1), ReadField(pointStart, 2)});
  }
  return cloudPoints;
}

// Robot poses on the Go2 clock, interpolated.
// Odometry arrives at ~130 Hz, the lidar at ~15 Hz and the camera at its own times. This keeps the last
// POSE_HISTORY_SECONDS of poses so the node can ask "where was the robot at time t?" for any of them.
class PoseHistory
{
public:
  // Stores a pose. Time going backwards (a looped rosbag) clears the history; old poses are dropped.
  void Add(double seconds, const Pose2 & pose)
  {
    if (!samples.empty() && seconds < samples.back().seconds) {
      samples.clear();
    }
    samples.push_back({seconds, pose});
    while (!samples.empty() && samples.front().seconds < seconds - POSE_HISTORY_SECONDS) {
      samples.pop_front();
    }
  }

  // The robot pose at `seconds`. Between two stored poses it is interpolated in a straight line (the heading
  // the short way round). Before the first / after the last stored pose, that pose is used if it is at most
  // POSE_MAX_GAP_SECONDS away; otherwise there is no pose (std::nullopt).
  std::optional<Pose2> FindPose(double seconds) const
  {
    if (samples.empty()) {
      return std::nullopt;
    }
    if (seconds <= samples.front().seconds) {
      return samples.front().seconds - seconds <= POSE_MAX_GAP_SECONDS ?
             std::optional<Pose2>(samples.front().pose) : std::nullopt;
    }
    if (seconds >= samples.back().seconds) {
      return seconds - samples.back().seconds <= POSE_MAX_GAP_SECONDS ?
             std::optional<Pose2>(samples.back().pose) : std::nullopt;
    }
    // Find the first stored pose at or after `seconds`, and blend it with the one before.
    for (std::size_t sampleIndex = 1; sampleIndex < samples.size(); ++sampleIndex) {
      if (samples[sampleIndex].seconds < seconds) {
        continue;
      }
      const PoseSample & earlierSample = samples[sampleIndex - 1];
      const PoseSample & laterSample = samples[sampleIndex];
      const Pose2 & earlierPose = earlierSample.pose;
      const Pose2 & laterPose = laterSample.pose;
      const double fraction = laterSample.seconds > earlierSample.seconds ?
        (seconds - earlierSample.seconds) / (laterSample.seconds - earlierSample.seconds) : 0.0;
      return Pose2{earlierPose.x + fraction * (laterPose.x - earlierPose.x),
        earlierPose.y + fraction * (laterPose.y - earlierPose.y),
        earlierPose.yaw + fraction * WrapAngle(laterPose.yaw - earlierPose.yaw)};
    }
    return samples.back().pose;
  }

  void Clear() {samples.clear();}

private:
  std::deque<PoseSample> samples;   // oldest first
};

}  // namespace lidar_graph
