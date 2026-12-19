// lidar_graph_node: the lidar part of perception, fused with the camera part. The only file with ROS I/O.
//
// Subscribes:
//   /utlidar/cloud_base           sensor_msgs/PointCloud2  base_link, Go2 clock, ~15 Hz
//   /utlidar/robot_odom           nav_msgs/Odometry        odom -> base_link, Go2 clock
//   /perception/camera/leader     follow_anywhere_interfaces/PerceptionLeader         (perception_node, remapped)
//   /perception/camera/obstacles  follow_anywhere_interfaces/PerceptionObstacleArray  (perception_node, remapped)
// Publishes (what navigation reads; same topics and types as 2dSim's fake_perception):
//   /perception/leader              PerceptionLeader         enriched with the lidar
//   /perception/obstacles_static    PerceptionObstacleArray  lidar-only clusters (no camera person, not the leader)
//   /perception/obstacles_combined  PerceptionObstacleArray  camera people (enriched) + lidar-only clusters, no duplicates
//   /perception/scan                sensor_msgs/LaserScan    360 deg, obstacle points of the newest cloud
//   /perception/lidar_markers       visualization_msgs/MarkerArray  clusters (grey static, green person, blue leader)
//   /perception/debug               std_msgs/String          'LidarGraph: <what happened>'
// Topic names are written where the subscriptions and publishers are created: change them with a remapping.
//
// Time: the Go2 stamps the cloud and odometry with its own clock (~38 s off the PC). Cloud and odometry are
// matched on the Go2 clock directly. The offset Go2 -> this computer is the smallest (arrival - stamp) over
// clockOffsetWindow (as perception's ClockOffsetEstimator); with it the camera messages (stamped on this
// computer) are moved to the cloud's time, and the outputs are stamped on this computer's clock, because
// navigation measures message age against its own now().
// The fusion runs once per cloud. A nearly empty cloud is skipped and the last outputs are repeated (CloudGate).
// /perception/scan is made from the published obstacles. While no cloud arrived for lidarTimeout, camera messages
// are passed through unchanged, so the system still works without the lidar.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "follow_anywhere_interfaces/msg/perception_leader.hpp"
#include "follow_anywhere_interfaces/msg/perception_obstacle.hpp"
#include "follow_anywhere_interfaces/msg/perception_obstacle_array.hpp"
#include "geometry_msgs/msg/point.hpp"
#include "geometry_msgs/msg/vector3.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "sensor_msgs/msg/point_field.hpp"
#include "std_msgs/msg/string.hpp"
#include "visualization_msgs/msg/marker_array.hpp"

#include "lidar_graph/fusion.hpp"
#include "lidar_graph/node_params.hpp"
#include "lidar_graph/pipeline.hpp"
#include "lidar_graph/ros_io.hpp"

namespace lidar_graph
{

using follow_anywhere_interfaces::msg::PerceptionLeader;
using follow_anywhere_interfaces::msg::PerceptionObstacle;
using follow_anywhere_interfaces::msg::PerceptionObstacleArray;
using nav_msgs::msg::Odometry;
using sensor_msgs::msg::LaserScan;
using visualization_msgs::msg::Marker;
using visualization_msgs::msg::MarkerArray;

namespace
{

// Debug
// The same debug message is published at most once per this many seconds.
constexpr double DEBUG_REPEAT_SECONDS = 2.0;

// Markers
// Names of the motion models (ImmFilter::STATIC_MODEL, ...) shown in the RViz track labels.
const char * const MOTION_MODE_NAMES[] = {"static", "CV", "turn"};

// One clock offset measurement: when a message arrived (this computer's clock) and arrival - stamp.
struct ClockSample
{
  double arrivalSeconds = 0.0;
  double offsetSeconds = 0.0;
};

// Seconds as one double -> ROS time stamp.
builtin_interfaces::msg::Time ConvertSecondsToStamp(double seconds)
{
  return rclcpp::Time(static_cast<int64_t>(std::llround(seconds * 1e9)), RCL_ROS_TIME);
}

// A number as text with one decimal, for the debug messages.
std::string FormatOneDecimal(double value)
{
  char textBuffer[32];
  std::snprintf(textBuffer, sizeof textBuffer, "%.1f", value);
  return textBuffer;
}

// ROS point / vector message -> Point2 (z is dropped: everything is on the floor plane).
Point2 ConvertPointMessage(const geometry_msgs::msg::Point & pointMessage) {return {pointMessage.x, pointMessage.y};}
Point2 ConvertVectorMessage(const geometry_msgs::msg::Vector3 & vectorMessage)
{
  return {vectorMessage.x, vectorMessage.y};
}

// Point2 -> ROS point message. z = 0 for a real point; for an unknown point z is NaN too, so the whole
// message clearly says "no point".
geometry_msgs::msg::Point MakePointMessage(const Point2 & point)
{
  geometry_msgs::msg::Point pointMessage;
  pointMessage.x = point.x;
  pointMessage.y = point.y;
  pointMessage.z = IsFinite(point) ? 0.0 : NOT_A_NUMBER;
  return pointMessage;
}

// Point2 velocity -> ROS vector message (z = 0).
geometry_msgs::msg::Vector3 MakeVectorMessage(const Point2 & vector)
{
  geometry_msgs::msg::Vector3 vectorMessage;
  vectorMessage.x = vector.x;
  vectorMessage.y = vector.y;
  vectorMessage.z = 0.0;
  return vectorMessage;
}

// Go2 clock -> this computer's clock: smallest (arrival - stamp) over a window.
// arrival - stamp = clock difference + network delay. The delay is never negative, so the smallest value seen
// recently is the best estimate of the pure clock difference. The deque keeps only the values that can still
// become the smallest ("monotonic queue"), so the minimum is always at the front.
class ClockOffset
{
public:
  explicit ClockOffset(double offsetWindowSeconds)
  : windowSeconds(offsetWindowSeconds) {}

  // Adds one measurement: drop older samples that are larger (they can never be the minimum again), then drop
  // samples that fell out of the time window.
  void Add(double stampSeconds, double arrivalSeconds)
  {
    const double offsetSeconds = arrivalSeconds - stampSeconds;
    while (!samples.empty() && samples.back().offsetSeconds >= offsetSeconds) {
      samples.pop_back();
    }
    samples.push_back({arrivalSeconds, offsetSeconds});
    while (samples.front().arrivalSeconds < arrivalSeconds - windowSeconds) {
      samples.pop_front();
    }
  }

  // True once at least one odometry message gave an offset.
  bool IsKnown() const {return !samples.empty();}
  // The current offset: add it to a Go2 stamp to get this computer's time.
  double GetOffset() const {return samples.empty() ? 0.0 : samples.front().offsetSeconds;}
  void Reset() {samples.clear();}

private:
  double windowSeconds;
  std::deque<ClockSample> samples;   // offsets increasing
};

}  // namespace

// The ROS node. Order: constructor (parameters + topics), callbacks (one per input topic), logic functions.
class LidarGraphNode : public rclcpp::Node
{
public:
  // Reads every parameter (default value = the one in the settings structs, overwritten by the yaml), builds
  // the processing objects with them, and creates the subscriptions and publishers.
  LidarGraphNode()
  : Node("lidar_graph"), clockOffset(declare_parameter("clockOffsetWindow", 5.0))
  {
    DeclareParameter("baseFrame", baseFrame);
    // Everything of the lidar steps (filter, grid, graph, tracker, cloud gate): node_params.hpp.
    const PipelineParams pipelineParams = DeclarePipelineParameters(*this);
    const FilterParams & filterParams = pipelineParams.filter;

    // Fusion parameters
    FusionParams fusionParams;
    DeclareParameter("matchGate", fusionParams.matchGate);
    DeclareParameter("matchSigmas", fusionParams.matchSigmas);
    DeclareParameter("stickyBonus", fusionParams.stickyBonus);
    DeclareParameter("leaderHoldTime", fusionParams.leaderHoldTime);
    // The fusion uses the same lidar range noise as the tracker, so it is only declared once (lidarRangeStd).
    fusionParams.lidarRangeStd = pipelineParams.tracker.lidarRangeStd;
    DeclareParameter("minimumPositionUncertainty", fusionParams.minimumPositionUncertainty);
    DeclareParameter("cameraPosition", fusionParams.cameraPosition.x, fusionParams.cameraPosition.y);
    fusion = Fusion(fusionParams);
    // How old camera messages, lidar clouds and odometry may be before they count as missing.
    DeclareParameter("cameraTimeout", cameraTimeout);
    DeclareParameter("lidarTimeout", lidarTimeout);
    DeclareParameter("odometryTimeout", odometryTimeout);

    // Scan and marker parameters
    // scanRays: number of rays in /perception/scan (720 = 0.5 deg each).
    DeclareParameter("scanRays", scanRays);
    DeclareParameter("publishMarkers", publishMarkers);
    rangeMin = filterParams.rangeMin;
    rangeMax = filterParams.rangeMax;
    pipeline = std::make_unique<ObstaclePipeline>(pipelineParams);

    // Input topics (odometry first, so each executor cycle has the newest pose before the cloud that uses it)
    // SensorDataQoS = best effort, matching how the Go2 publishes. The cloud keeps only the newest message
    // (keep_last(1)): when processing is slow, old clouds are dropped instead of queued.
    odometrySubscription = create_subscription<Odometry>("/utlidar/robot_odom",
        rclcpp::SensorDataQoS().keep_last(5),
        [this](Odometry::ConstSharedPtr odometryMessage) {HandleOdometry(*odometryMessage);});
    cloudSubscription = create_subscription<PointCloud2>("/utlidar/cloud_base",
        rclcpp::SensorDataQoS().keep_last(1),
        [this](PointCloud2::ConstSharedPtr cloudMessage) {HandleCloud(*cloudMessage);});
    cameraLeaderSubscription = create_subscription<PerceptionLeader>("/perception/camera/leader", 10,
        [this](PerceptionLeader::ConstSharedPtr leaderMessage) {HandleCameraLeader(leaderMessage);});
    cameraObstaclesSubscription = create_subscription<PerceptionObstacleArray>("/perception/camera/obstacles", 10,
        [this](PerceptionObstacleArray::ConstSharedPtr obstaclesMessage) {HandleCameraObstacles(obstaclesMessage);});

    // Output topics
    // The markers publisher is only created when publishMarkers is true (saves the work when nobody uses RViz).
    leaderPublisher = create_publisher<PerceptionLeader>("/perception/leader", 10);
    staticObstaclesPublisher = create_publisher<PerceptionObstacleArray>("/perception/obstacles_static", 10);
    combinedObstaclesPublisher = create_publisher<PerceptionObstacleArray>("/perception/obstacles_combined", 10);
    scanPublisher = create_publisher<LaserScan>("/perception/scan", 10);
    debugPublisher = create_publisher<std_msgs::msg::String>("/perception/debug", 10);
    if (publishMarkers) {
      markersPublisher = create_publisher<MarkerArray>("/perception/lidar_markers", 10);
    }

    RCLCPP_INFO(get_logger(), "LidarGraph: started");
  }

private:
  // /utlidar/robot_odom: stores the robot pose (for moving things between odom and base_link) and updates the
  // Go2 clock offset. If odometry was missing for more than odometryTimeout, everything that depends on it
  // (poses, the hit grid in odom, the tracks) is restarted, because the robot may have moved in the gap.
  void HandleOdometry(const Odometry & odometryMessage)
  {
    const double arrivalSeconds = GetNowSeconds();
    if (lastOdometryArrival >= 0.0 && arrivalSeconds - lastOdometryArrival > odometryTimeout) {
      PublishDebugMessage("odometry back after " + FormatOneDecimal(arrivalSeconds - lastOdometryArrival) +
        " s, tracks restarted");
      clockOffset.Reset();
      poseHistory.Clear();
      pipeline->Reset();
    }
    lastOdometryArrival = arrivalSeconds;
    const double stampSeconds = ConvertStampToSeconds(odometryMessage.header.stamp);
    clockOffset.Add(stampSeconds, arrivalSeconds);
    const auto & position = odometryMessage.pose.pose.position;
    poseHistory.Add(stampSeconds, Pose2{position.x, position.y, CalculateHeading(odometryMessage.pose.pose.orientation)});
  }

  // /perception/camera/leader: keeps the newest camera leader for the next cloud. While the lidar is missing it
  // is passed straight through to /perception/leader, so following still works without the lidar.
  void HandleCameraLeader(PerceptionLeader::ConstSharedPtr leaderMessage)
  {
    cameraLeader = leaderMessage;
    cameraLeaderArrival = GetNowSeconds();
    if (IsLidarStale()) {
      leaderPublisher->publish(*leaderMessage);
    }
  }

  // /perception/camera/obstacles: keeps the newest camera people for the next cloud. While the lidar is
  // missing, they are passed through as the combined obstacles and an empty static list is published.
  void HandleCameraObstacles(PerceptionObstacleArray::ConstSharedPtr obstaclesMessage)
  {
    cameraObstacles = obstaclesMessage;
    cameraObstaclesArrival = GetNowSeconds();
    if (IsLidarStale()) {
      combinedObstaclesPublisher->publish(*obstaclesMessage);
      PerceptionObstacleArray emptyObstacles;
      emptyObstacles.header = obstaclesMessage->header;
      staticObstaclesPublisher->publish(emptyObstacles);
    }
  }

  // /utlidar/cloud_base: the main pipeline, run once per lidar cloud:
  // read points -> empty-cloud check -> floor fit + filter -> hit grid -> clusters -> tracker -> fusion with
  // the camera -> publish leader, obstacles, scan, markers.
  void HandleCloud(const PointCloud2 & cloudMessage)
  {
    // Log once when the lidar starts (or comes back after lidarTimeout).
    const double arrivalSeconds = GetNowSeconds();
    if (lastCloudArrival < 0.0 || arrivalSeconds - lastCloudArrival > lidarTimeout) {
      RCLCPP_INFO(get_logger(), "LidarGraph: lidar cloud received, fusing camera and lidar");
    }
    lastCloudArrival = arrivalSeconds;

    // The robot pose at the cloud's time. Without recent odometry there is none, and `robot` is the zero pose:
    // then odom and base_link are treated as the same frame for this cloud.
    const double cloudSeconds = ConvertStampToSeconds(cloudMessage.header.stamp);   // Go2 clock
    const bool hasOdometry = lastOdometryArrival >= 0.0 && arrivalSeconds - lastOdometryArrival <= odometryTimeout;
    std::optional<Pose2> robotPose = hasOdometry ? poseHistory.FindPose(cloudSeconds) : std::nullopt;
    const Pose2 robot = robotPose.value_or(Pose2{});
    // Output stamp on this computer's clock.
    const double outputSeconds = clockOffset.IsKnown() ? cloudSeconds + clockOffset.GetOffset() : arrivalSeconds;
    const auto outputStamp = ConvertSecondsToStamp(outputSeconds);

    // --- read the points, then the lidar steps (pipeline.hpp): gate, floor, memory + clusters, tracker
    const auto cloudPoints = ReadCloudPoints(cloudMessage);
    if (cloudPoints.empty() && cloudMessage.width * cloudMessage.height > 0) {
      PublishDebugMessage("cloud without float x/y/z fields, ignored");
      return;
    }
    if (!robotPose && !warnedNoOdometry) {
      PublishDebugMessage("no odometry for the cloud, no memory between clouds, velocities unknown");
      warnedNoOdometry = true;
    }
    const PipelineResult lidar = pipeline->Process(cloudPoints, robotPose, cloudSeconds);
    // Empty / nearly empty cloud (dropped data): skipped, the last output repeated so nothing blinks.
    if (lidar.skipped) {
      PublishDebugMessage("nearly empty cloud skipped, last output repeated", " (" +
        std::to_string(cloudPoints.size()) + " points, typical " +
        std::to_string(std::lround(pipeline->CalculateTypicalCount())) + ")");
      RepeatLastOutput(outputStamp);
      return;
    }
    const GroundPlane & floorPlane = lidar.floorPlane;
    const std::vector<Cluster> & steadyClusters = lidar.steadyClusters;

    // --- fuse with the camera
    FusionInput fusionInput = BuildCameraInput(arrivalSeconds, robot, robotPose.has_value());
    const FusionOutput fused = fusion.Fuse(fusionInput, steadyClusters, robot, cloudSeconds);

    // Publish everything, and keep a copy of each message so a skipped cloud can repeat it.
    // The leader is only published when there is camera data (the lidar alone does not know who the leader is).
    lastLeader.reset();
    if (fusionInput.hasCamera) {
      lastLeader = BuildLeaderMessage(fused.leader, outputStamp);
      leaderPublisher->publish(*lastLeader);
    }
    lastStaticObstacles = BuildObstaclesMessage(fused, outputStamp, true);
    staticObstaclesPublisher->publish(*lastStaticObstacles);
    lastCombinedObstacles = BuildObstaclesMessage(fused, outputStamp, false);
    combinedObstaclesPublisher->publish(*lastCombinedObstacles);
    lastScan = BuildScanMessage(BuildScan(steadyClusters, scanRays, rangeMin, rangeMax),
      outputStamp);
    scanPublisher->publish(*lastScan);
    if (markersPublisher) {
      markersPublisher->publish(BuildMarkers(steadyClusters, fused, floorPlane, lidar.walls, outputStamp));
    }

    // One summary line per cloud at DEBUG log level (shown with --ros-args --log-level debug).
    std::size_t coastingCount = 0;
    for (const auto & cluster : steadyClusters) {
      coastingCount += cluster.isCoasting ? 1 : 0;
    }
    RCLCPP_DEBUG(get_logger(),
      "cloud %zu pts -> %zu kept (plane z0 %.3f tilt %.1f deg, %d inliers%s) -> %zu occupied cells (%.2f ms) -> "
      "%zu clusters, %zu walls -> %zu steady (%zu coasting), %zu obstacles",
      lidar.cloudPoints, lidar.obstaclePoints, floorPlane.heightAtOrigin, floorPlane.CalculateTiltDegrees(),
      floorPlane.inliers, floorPlane.fitted ? "" : ", flat", lidar.occupied, 1e3 * lidar.mapSeconds, lidar.clusters.size(), lidar.walls.size(), steadyClusters.size(), coastingCount,
      fused.obstacles.size());
  }

  // This computer's current time (or the simulation time with use_sim_time), in seconds.
  double GetNowSeconds() {return now().seconds();}

  // True when no lidar cloud arrived yet, or the last one is older than lidarTimeout.
  bool IsLidarStale()
  {
    return lastCloudArrival < 0.0 || GetNowSeconds() - lastCloudArrival > lidarTimeout;
  }

  // The newest camera messages, moved from the camera's time to the cloud's (robot pose `robot`).
  // Only messages younger than cameraTimeout are used; with none, hasCamera is false and the fusion runs
  // lidar-only.
  FusionInput BuildCameraInput(double arrivalSeconds, const Pose2 & robot, bool hasRobotPose)
  {
    FusionInput fusionInput;
    const bool leaderFresh = cameraLeader && arrivalSeconds - cameraLeaderArrival <= cameraTimeout;
    const bool obstaclesFresh = cameraObstacles && arrivalSeconds - cameraObstaclesArrival <= cameraTimeout;
    fusionInput.hasCamera = leaderFresh || obstaclesFresh;
    if (!fusionInput.hasCamera) {
      return fusionInput;
    }

    // Pose at the camera's time (camera stamps are on this computer's clock).
    // The camera stamp is turned into Go2 time (minus the clock offset) to look it up in the pose history.
    // Without odometry or a known offset, the robot is assumed not to have moved (cameraPose = robot).
    auto FindCameraPose = [&](const builtin_interfaces::msg::Time & cameraStamp) {
        if (!hasRobotPose || !clockOffset.IsKnown()) {
          return robot;
        }
        return poseHistory.FindPose(ConvertStampToSeconds(cameraStamp) - clockOffset.GetOffset()).value_or(robot);
      };

    // Leader: copy the message into LeaderData, moving its points and velocity from the camera's moment to the
    // cloud's moment.
    if (leaderFresh) {
      const PerceptionLeader & leaderMessage = *cameraLeader;
      const Pose2 cameraPose = FindCameraPose(leaderMessage.header.stamp);
      LeaderData & leader = fusionInput.leader;
      leader.status = leaderMessage.status;
      leader.closest = ShiftPointBetweenPoses(ConvertPointMessage(leaderMessage.closest_point), cameraPose, robot);
      leader.velocity = RotateVectorBetweenPoses(ConvertVectorMessage(leaderMessage.velocity), cameraPose, robot);
      leader.positionSigma = leaderMessage.position_uncertainty;
      leader.velocitySigma = leaderMessage.velocity_uncertainty;
      leader.lostDuration = leaderMessage.lost_duration;
      leader.lastKnown =
        ShiftPointBetweenPoses(ConvertPointMessage(leaderMessage.last_known_point), cameraPose, robot);
    }
    // Camera people: the same, for each obstacle in the message.
    if (obstaclesFresh) {
      const PerceptionObstacleArray & obstaclesMessage = *cameraObstacles;
      const Pose2 cameraPose = FindCameraPose(obstaclesMessage.header.stamp);
      for (const auto & obstacleMessage : obstaclesMessage.obstacles) {
        ObstacleData obstacle;
        obstacle.closest = ShiftPointBetweenPoses(ConvertPointMessage(obstacleMessage.closest_point), cameraPose, robot);
        obstacle.lineOfSight =
          ShiftPointBetweenPoses(ConvertPointMessage(obstacleMessage.line_of_sight_point), cameraPose, robot);
        obstacle.velocity = RotateVectorBetweenPoses(ConvertVectorMessage(obstacleMessage.velocity), cameraPose, robot);
        obstacle.positionSigma = obstacleMessage.position_uncertainty;
        obstacle.velocitySigma = obstacleMessage.velocity_uncertainty;
        fusionInput.obstacles.push_back(obstacle);
      }
    }
    return fusionInput;
  }

  // LeaderData -> PerceptionLeader message (base_link, stamped on this computer's clock).
  PerceptionLeader BuildLeaderMessage(const LeaderData & leader, const builtin_interfaces::msg::Time & stamp)
  {
    PerceptionLeader leaderMessage;
    leaderMessage.header.stamp = stamp;
    leaderMessage.header.frame_id = baseFrame;
    leaderMessage.status = static_cast<uint8_t>(leader.status);
    leaderMessage.closest_point = MakePointMessage(leader.closest);
    leaderMessage.velocity = MakeVectorMessage(leader.velocity);
    leaderMessage.position_uncertainty = static_cast<float>(leader.positionSigma);
    leaderMessage.velocity_uncertainty = static_cast<float>(leader.velocitySigma);
    leaderMessage.lost_duration = static_cast<float>(leader.lostDuration);
    leaderMessage.last_known_point = MakePointMessage(leader.lastKnown);
    return leaderMessage;
  }

  // lidarOnly: only the lidar-only clusters (the static output); otherwise every fused obstacle.
  // Fused obstacles -> PerceptionObstacleArray message, one PerceptionObstacle per obstacle.
  PerceptionObstacleArray BuildObstaclesMessage(const FusionOutput & fused,
    const builtin_interfaces::msg::Time & stamp, bool lidarOnly)
  {
    PerceptionObstacleArray obstaclesMessage;
    obstaclesMessage.header.stamp = stamp;
    obstaclesMessage.header.frame_id = baseFrame;
    obstaclesMessage.obstacles.reserve(fused.obstacles.size());
    for (const auto & fusedObstacle : fused.obstacles) {
      if (lidarOnly && !fusedObstacle.isLidarOnly) {
        continue;
      }
      PerceptionObstacle obstacleMessage;
      obstacleMessage.closest_point = MakePointMessage(fusedObstacle.data.closest);
      obstacleMessage.line_of_sight_point = MakePointMessage(fusedObstacle.data.lineOfSight);
      obstacleMessage.velocity = MakeVectorMessage(fusedObstacle.data.velocity);
      obstacleMessage.position_uncertainty = static_cast<float>(fusedObstacle.data.positionSigma);
      obstacleMessage.velocity_uncertainty = static_cast<float>(fusedObstacle.data.velocitySigma);
      obstacleMessage.is_wall = IsFinite(fusedObstacle.data.wallStart) && IsFinite(fusedObstacle.data.wallEnd);
      if (obstacleMessage.is_wall) {
        obstacleMessage.wall_start = MakePointMessage(fusedObstacle.data.wallStart);
        obstacleMessage.wall_end = MakePointMessage(fusedObstacle.data.wallEnd);
      }
      obstaclesMessage.obstacles.push_back(obstacleMessage);
    }
    return obstaclesMessage;
  }

  // The last published messages again, with a new stamp (a skipped cloud).
  // Navigation checks how old messages are; repeating keeps the obstacles from disappearing for one cloud.
  void RepeatLastOutput(const builtin_interfaces::msg::Time & stamp)
  {
    if (lastLeader) {
      lastLeader->header.stamp = stamp;
      leaderPublisher->publish(*lastLeader);
    }
    if (lastStaticObstacles) {
      lastStaticObstacles->header.stamp = stamp;
      staticObstaclesPublisher->publish(*lastStaticObstacles);
    }
    if (lastCombinedObstacles) {
      lastCombinedObstacles->header.stamp = stamp;
      combinedObstaclesPublisher->publish(*lastCombinedObstacles);
    }
    if (lastScan) {
      lastScan->header.stamp = stamp;
      scanPublisher->publish(*lastScan);
    }
  }

  // Scan ranges -> LaserScan message: scanRays rays from -pi (behind) going counter-clockwise, 2 pi / scanRays apart.
  LaserScan BuildScanMessage(std::vector<float> scanRanges, const builtin_interfaces::msg::Time & stamp)
  {
    LaserScan scanMessage;
    scanMessage.header.stamp = stamp;
    scanMessage.header.frame_id = baseFrame;
    const double rayStep = 2.0 * M_PI / scanRays;
    scanMessage.angle_min = static_cast<float>(-M_PI);
    scanMessage.angle_increment = static_cast<float>(rayStep);
    scanMessage.angle_max = static_cast<float>(-M_PI + (scanRays - 1) * rayStep);
    scanMessage.range_min = static_cast<float>(rangeMin);
    scanMessage.range_max = static_cast<float>(rangeMax);
    scanMessage.ranges = std::move(scanRanges);
    return scanMessage;
  }

  // RViz markers for /perception/lidar_markers: a text with the floor plane, and per cluster a cylinder
  // (colour = who owns it, opacity = existence), a red sphere on its nearest point and a text label
  // "#id model p=existence speed". Graph mode: the wall segments as orange lines.
  MarkerArray BuildMarkers(const std::vector<Cluster> & clusters, const FusionOutput & fused,
    const GroundPlane & floorPlane, const std::vector<WallLine> & walls, const builtin_interfaces::msg::Time & stamp)
  {
    // First marker deletes everything from the previous cloud, so old clusters do not stay on screen.
    MarkerArray markerArray;
    Marker clearMarker;
    clearMarker.action = Marker::DELETEALL;
    markerArray.markers.push_back(clearMarker);
    // Floor text above the robot: the fitted floor height and tilt.
    Marker floorText;
    floorText.header.stamp = stamp;
    floorText.header.frame_id = baseFrame;
    floorText.ns = "floor";
    floorText.type = Marker::TEXT_VIEW_FACING;
    floorText.pose.position.z = 1.2;
    floorText.pose.orientation.w = 1.0;
    floorText.scale.z = 0.15;
    floorText.color.r = floorText.color.g = floorText.color.b = floorText.color.a = 1.0f;
    char textBuffer[96];
    std::snprintf(textBuffer, sizeof textBuffer, "floor z0 %.2f tilt %.1f deg%s", floorPlane.heightAtOrigin,
      floorPlane.CalculateTiltDegrees(), floorPlane.fitted ? "" : " (flat)");
    floorText.text = textBuffer;
    markerArray.markers.push_back(floorText);
    for (std::size_t clusterIndex = 0; clusterIndex < clusters.size(); ++clusterIndex) {
      const Cluster & cluster = clusters[clusterIndex];
      const int owner = fused.clusterOwner[clusterIndex];
      // Cylinder around the cluster, 1 m tall, as wide as the cluster.
      Marker clusterMarker;
      clusterMarker.header.stamp = stamp;
      clusterMarker.header.frame_id = baseFrame;
      clusterMarker.ns = "clusters";
      clusterMarker.id = cluster.trackId >= 0 ? cluster.trackId : static_cast<int>(clusterIndex);   // stable per track in RViz
      clusterMarker.type = Marker::CYLINDER;
      clusterMarker.pose.position.x = cluster.centroid.x;
      clusterMarker.pose.position.y = cluster.centroid.y;
      clusterMarker.pose.position.z = 0.5;
      clusterMarker.pose.orientation.w = 1.0;
      const double diameter = std::max(0.1, 2.0 * cluster.radius);
      clusterMarker.scale.x = diameter;
      clusterMarker.scale.y = diameter;
      clusterMarker.scale.z = 1.0;
      // Opacity: how sure the tracker is the object is real.
      clusterMarker.color.a =
        std::isfinite(cluster.existence) ? static_cast<float>(0.2 + 0.6 * cluster.existence) : 0.6f;
      if (owner == OWNER_LEADER) {
        clusterMarker.color.b = 1.0f;                       // leader
      } else if (owner >= 0) {
        clusterMarker.color.g = 1.0f;                       // camera person
      } else if (cluster.isCoasting) {
        clusterMarker.color.r = 1.0f;                       // lidar only, missed this cloud
        clusterMarker.color.g = 0.5f;
      } else {
        clusterMarker.color.r = clusterMarker.color.g = clusterMarker.color.b = 0.6f;   // lidar only
      }
      markerArray.markers.push_back(clusterMarker);

      // Small red sphere on the cluster's point nearest the robot (what navigation keeps distance from).
      Marker closestMarker = clusterMarker;
      closestMarker.ns = "closest";
      closestMarker.type = Marker::SPHERE;
      closestMarker.pose.position.x = cluster.closest.x;
      closestMarker.pose.position.y = cluster.closest.y;
      closestMarker.pose.position.z = 0.0;
      closestMarker.scale.x = closestMarker.scale.y = closestMarker.scale.z = 0.08;
      closestMarker.color.r = 1.0f;
      closestMarker.color.g = closestMarker.color.b = 0.0f;
      closestMarker.color.a = 1.0f;
      markerArray.markers.push_back(closestMarker);

      // Text label above the cluster: track id, motion model ("wall" for wall pieces), existence and speed.
      Marker trackLabel = floorText;
      trackLabel.ns = "tracks";
      trackLabel.id = clusterMarker.id;
      trackLabel.pose.position.x = cluster.centroid.x;
      trackLabel.pose.position.y = cluster.centroid.y;
      trackLabel.pose.position.z = 1.15;
      trackLabel.scale.z = 0.12;
      const char * motionModeName = cluster.isChunk ? "wall" :
        (cluster.motionMode >= 0 && cluster.motionMode < 3 ? MOTION_MODE_NAMES[cluster.motionMode] : "?");
      std::snprintf(textBuffer, sizeof textBuffer, "#%d %s p=%.2f %.1f m/s", cluster.trackId, motionModeName,
        std::isfinite(cluster.existence) ? cluster.existence : 0.0, CalculateLength(cluster.velocity));
      trackLabel.text = textBuffer;
      markerArray.markers.push_back(trackLabel);
    }
    if (!walls.empty()) {
      Marker wallMarker;
      wallMarker.header.stamp = stamp;
      wallMarker.header.frame_id = baseFrame;
      wallMarker.ns = "walls";
      wallMarker.type = Marker::LINE_LIST;
      wallMarker.pose.orientation.w = 1.0;
      wallMarker.scale.x = 0.05;
      wallMarker.color.r = 1.0f;
      wallMarker.color.g = 0.5f;
      wallMarker.color.a = 1.0f;
      for (const auto & wall : walls) {
        wallMarker.points.push_back(MakePointMessage(wall.start));
        wallMarker.points.push_back(MakePointMessage(wall.end));
      }
      markerArray.markers.push_back(wallMarker);
    }
    return markerArray;
  }

  // Reports a problem: "LidarGraph: <whatHappened><details>" as a warning in the log (/rosout) and on
  // /perception/debug. The same whatHappened is sent at most once per DEBUG_REPEAT_SECONDS (a steady clock is
  // used so this also works with simulation time); details (changing numbers) do not count for that.
  void PublishDebugMessage(const std::string & whatHappened, const std::string & details = "")
  {
    const double nowSeconds = steadyClock.now().seconds();
    auto lastPublished = lastDebugSeconds.find(whatHappened);
    if (lastPublished != lastDebugSeconds.end() && nowSeconds - lastPublished->second < DEBUG_REPEAT_SECONDS) {
      return;
    }
    lastDebugSeconds[whatHappened] = nowSeconds;
    std_msgs::msg::String debugMessage;
    debugMessage.data = "LidarGraph: " + whatHappened + details;
    RCLCPP_WARN(get_logger(), "%s", debugMessage.data.c_str());
    debugPublisher->publish(debugMessage);
  }

  // Declares one parameter with the current value as its default, then writes the value from the yaml back
  // into it. Used by the constructor for every setting. Works for text, true/false, decimals and whole numbers;
  // ROS stores whole numbers as int64, so int and size_t settings are converted to int64 and back.
  // Declares a parameter (node_params.hpp): the default is the current value, the yaml overwrites it.
  template<typename Value>
  void DeclareParameter(const std::string & name, Value & value) {DeclareNodeParameter(*this, name, value);}
  void DeclareParameter(const std::string & name, double & first, double & second)
  {
    DeclareNodeParameter(*this, name, first, second);
  }

  // Parameters
  std::string baseFrame = "base_link";
  double rangeMin = 0.35;   // the filter's view range, for the scan
  double rangeMax = 6.0;
  double cameraTimeout = 0.5;
  double lidarTimeout = 0.5;
  double odometryTimeout = 0.5;
  int scanRays = 720;
  bool publishMarkers = true;

  // Processing state
  // One object per pipeline step, each keeping its own memory between clouds.
  ClockOffset clockOffset;
  PoseHistory poseHistory;
  std::unique_ptr<ObstaclePipeline> pipeline;   // gate, floor, memory + clusters, tracker
  Fusion fusion;
  bool warnedNoOdometry = false;   // the "no odometry" message is sent only once

  // Last outputs
  // Kept so RepeatLastOutput can publish them again for a skipped cloud (empty until the first publish).
  std::optional<PerceptionLeader> lastLeader;
  std::optional<PerceptionObstacleArray> lastStaticObstacles;
  std::optional<PerceptionObstacleArray> lastCombinedObstacles;
  std::optional<LaserScan> lastScan;

  // Latest inputs
  // Arrival times are on this computer's clock; -1 = nothing received yet.
  double lastOdometryArrival = -1.0;
  double lastCloudArrival = -1.0;
  PerceptionLeader::ConstSharedPtr cameraLeader;
  PerceptionObstacleArray::ConstSharedPtr cameraObstacles;
  double cameraLeaderArrival = 0.0;
  double cameraObstaclesArrival = 0.0;

  // Debug
  // When each debug message was last sent, for the rate limit in PublishDebugMessage.
  rclcpp::Clock steadyClock{RCL_STEADY_TIME};
  std::unordered_map<std::string, double> lastDebugSeconds;

  // Topics
  rclcpp::Subscription<Odometry>::SharedPtr odometrySubscription;
  rclcpp::Subscription<PointCloud2>::SharedPtr cloudSubscription;
  rclcpp::Subscription<PerceptionLeader>::SharedPtr cameraLeaderSubscription;
  rclcpp::Subscription<PerceptionObstacleArray>::SharedPtr cameraObstaclesSubscription;
  rclcpp::Publisher<PerceptionLeader>::SharedPtr leaderPublisher;
  rclcpp::Publisher<PerceptionObstacleArray>::SharedPtr staticObstaclesPublisher;
  rclcpp::Publisher<PerceptionObstacleArray>::SharedPtr combinedObstaclesPublisher;
  rclcpp::Publisher<LaserScan>::SharedPtr scanPublisher;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr debugPublisher;
  rclcpp::Publisher<MarkerArray>::SharedPtr markersPublisher;
};

}  // namespace lidar_graph

// Starts ROS, runs the node until Ctrl+C (spin calls the callbacks whenever a message arrives), then shuts down.
int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<lidar_graph::LidarGraphNode>());
  rclcpp::shutdown();
  return 0;
}
