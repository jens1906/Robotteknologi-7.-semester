// lidar_region_node: lidar_graph_node (the lidar part of perception, fused with the camera part) plus the free
// region (free_region.hpp): the convex obstacle-free polygon navigation drives in, instead of the obstacle list.
// The only file with ROS I/O.
//
// Subscribes:
//   /utlidar/cloud_base           sensor_msgs/PointCloud2  base_link, Go2 clock, ~15 Hz
//   /utlidar/robot_odom           nav_msgs/Odometry        odom -> base_link, Go2 clock
//   /perception/camera/leader     follow_anywhere_interfaces/PerceptionLeader         (perception_node, remapped)
//   /perception/camera/obstacles  follow_anywhere_interfaces/PerceptionObstacleArray  (perception_node, remapped)
// Publishes (what navigation reads; same topics and types as 2dSim's fake_perception):
//   /perception/leader              PerceptionLeader         perception's leader (its cluster is not an obstacle)
//   /perception/obstacles_static    PerceptionObstacleArray  lidar-only clusters (no camera person, not the leader)
//   /perception/obstacles_combined  PerceptionObstacleArray  camera people (enriched) + lidar-only clusters, no duplicates
//   /perception/scan                sensor_msgs/LaserScan    360 deg, obstacle points of the newest cloud
//   /perception/lidar_markers       visualization_msgs/MarkerArray  clusters (grey static, green person, blue leader)
//   /perception/free_region         PerceptionFreeRegion     up to maxLines half-planes around the robot, and the
//                                                            nearest moving obstacles (what follow_leader_region reads)
//   /perception/region_markers      visualization_msgs/MarkerArray  region polygon, rectangle, ellipse
//   /perception/debug               std_msgs/String          'LidarRegion: <what happened>'
// Topic names are written where the subscriptions and publishers are created: change them with a remapping.
//
// Time: the Go2 stamps the cloud and odometry with its own clock (~38 s off the PC). Cloud and odometry are
// matched on the Go2 clock directly. The offset Go2 -> this computer is the smallest (arrival - stamp) over
// clockOffsetWindow (as perception's ClockOffsetEstimator); with it the camera image time is found on the Go2
// clock, and the held lidar clusters are moved to the image's moment (robot motion from odometry, each track
// along its own velocity). The outputs carry the image stamp (this computer's clock), because navigation
// measures message age against its own now() and treats the stamp as the image time.
// Each cloud runs the lidar pipeline (pipeline.hpp) and the result is held (zero-order hold); a nearly empty cloud
// is skipped and the held clusters stay (CloudGate). The fusion runs once per camera frame (people message, with
// the leader message of the same stamp) on the newest held clusters, and all outputs are published together.
// /perception/scan is made from the same clusters. Both sensors or nothing: without a cloud younger than
// lidarTimeout nothing is published, and without camera frames nothing is triggered, so navigation and search
// never get lidar-only or camera-only data.
// The free region is built in the same step, from the hit grid of the held cloud, for the robot pose at the image's
// time and the fused leader, and published with the image stamp in base_link of that time (with the odom pose, so
// navigation can move it to a later pose).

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

#include "follow_anywhere_interfaces/msg/perception_free_region.hpp"
#include "follow_anywhere_interfaces/msg/perception_half_plane.hpp"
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

#include "region_nav/free_region.hpp"
#include "region_nav/fusion.hpp"
#include "region_nav/node_params.hpp"
#include "region_nav/pipeline.hpp"
#include "region_nav/ros_io.hpp"

namespace region_nav
{

using follow_anywhere_interfaces::msg::PerceptionFreeRegion;
using follow_anywhere_interfaces::msg::PerceptionHalfPlane;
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

// The steady clusters and wall segments of one cloud, with the robot pose and Go2-clock time of that cloud.
struct LidarFrame
{
  std::vector<Cluster> clusters;
  std::vector<WallLine> walls;
  Pose2 robot;
  bool hasRobotPose = false;
  double cloudSeconds = 0.0;
  double arrivalSeconds = 0.0;
  GroundPlane floorPlane;
};

// One clock offset measurement: when a message arrived (this computer's clock) and arrival - stamp.
struct ClockSample
{
  double arrivalSeconds = 0.0;
  double offsetSeconds = 0.0;
};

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
class LidarRegionNode : public rclcpp::Node
{
public:
  // Reads every parameter (default value = the one in the settings structs, overwritten by the yaml), builds
  // the processing objects with them, and creates the subscriptions and publishers.
  LidarRegionNode()
  : Node("lidar_region"), clockOffset(declare_parameter("clockOffsetWindow", 5.0))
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
    DeclareParameter("personMemoryTime", fusionParams.personMemoryTime);
    DeclareParameter("leaderFootprint", fusionParams.leaderFootprint);
    // The fusion uses the same lidar range noise as the tracker, so it is only declared once (lidarRangeStd).
    fusionParams.lidarRangeStd = pipelineParams.tracker.lidarRangeStd;
    DeclareParameter("minimumPositionUncertainty", fusionParams.minimumPositionUncertainty);
    DeclareParameter("cameraPosition", fusionParams.cameraPosition.x, fusionParams.cameraPosition.y);
    fusion = Fusion(fusionParams);
    // How old the camera leader, the held lidar cloud and odometry may be before they count as missing.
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

    // Free region parameters (free_region.hpp); the local grid has the hit grid's cell size.
    FreeRegionParams regionParams;
    regionParams.cellSize = pipelineParams.grid.cellSize;
    DeclareParameter("regionWindowHalfSize", regionParams.windowHalfSize);
    DeclareParameter("regionReanchorDistance", regionParams.reanchorDistance);
    DeclareParameter("regionReanchorAngle", regionParams.reanchorAngle);
    DeclareParameter("regionMaxLines", regionParams.maxLines);
    DeclareParameter("regionLeaderSideSteps", regionParams.leaderSideSteps);
    DeclareParameter("regionMaxRectangleReach", regionParams.maxRectangleReach);
    DeclareParameter("regionMaxIterations", regionParams.maxIterations);
    DeclareParameter("regionMinAreaGain", regionParams.minAreaGain);
    DeclareParameter("regionLeaderClearRadius", regionParams.leaderClearRadius);
    DeclareParameter("regionRobotClearRadius", regionParams.robotClearRadius);
    DeclareParameter("regionKeepLeaderInside", regionParams.keepLeaderInside);
    DeclareParameter("regionLeaderMinRobotSlack", regionParams.leaderMinRobotSlack);
    DeclareParameter("regionMovingClearRadius", regionParams.movingClearRadius);
    DeclareParameter("regionMaxMovingObstacles", maxMovingObstacles);
    freeRegion = std::make_unique<FreeRegion>(regionParams);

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
    freeRegionPublisher = create_publisher<PerceptionFreeRegion>("/perception/free_region", 10);
    debugPublisher = create_publisher<std_msgs::msg::String>("/perception/debug", 10);
    if (publishMarkers) {
      markersPublisher = create_publisher<MarkerArray>("/perception/lidar_markers", 10);
      regionMarkersPublisher = create_publisher<MarkerArray>("/perception/region_markers", 10);
    }

    RCLCPP_INFO(get_logger(), "LidarRegion: started");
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
      freeRegion->Reset();
    }
    lastOdometryArrival = arrivalSeconds;
    const double stampSeconds = ConvertStampToSeconds(odometryMessage.header.stamp);
    clockOffset.Add(stampSeconds, arrivalSeconds);
    const auto & position = odometryMessage.pose.pose.position;
    poseHistory.Add(stampSeconds, Pose2{position.x, position.y, CalculateHeading(odometryMessage.pose.pose.orientation)});
  }

  // /perception/camera/leader: fuses the camera frame when its people message is already here.
  void HandleCameraLeader(PerceptionLeader::ConstSharedPtr leaderMessage)
  {
    cameraLeader = leaderMessage;
    cameraLeaderArrival = GetNowSeconds();
    if (cameraObstacles && !isCameraFrameFused && leaderMessage->header.stamp == cameraObstacles->header.stamp) {
      FuseAndPublish();
    }
  }

  // /perception/camera/obstacles: one per camera frame, fused with the held lidar clusters as soon as the leader
  // message of the same frame is here. A previous frame whose leader never came is fused without it first.
  void HandleCameraObstacles(PerceptionObstacleArray::ConstSharedPtr obstaclesMessage)
  {
    if (cameraObstacles && !isCameraFrameFused) {
      FuseAndPublish();
    }
    cameraObstacles = obstaclesMessage;
    isCameraFrameFused = false;
    if (cameraLeader && cameraLeader->header.stamp == obstaclesMessage->header.stamp) {
      FuseAndPublish();
    }
  }

  // /utlidar/cloud_base: the lidar pipeline, run once per lidar cloud:
  // read points -> lidar steps (pipeline.hpp) -> held for the fusion (FuseAndPublish).
  void HandleCloud(const PointCloud2 & cloudMessage)
  {
    // Log once when the lidar starts (or comes back after lidarTimeout).
    const double arrivalSeconds = GetNowSeconds();
    if (lastCloudArrival < 0.0 || arrivalSeconds - lastCloudArrival > lidarTimeout) {
      RCLCPP_INFO(get_logger(), "LidarRegion: lidar cloud received, fusing camera and lidar");
    }
    lastCloudArrival = arrivalSeconds;

    // The robot pose at the cloud's time. Without recent odometry there is none, and `robot` is the zero pose:
    // then odom and base_link are treated as the same frame for this cloud.
    const double cloudSeconds = ConvertStampToSeconds(cloudMessage.header.stamp);   // Go2 clock
    const bool hasOdometry = lastOdometryArrival >= 0.0 && arrivalSeconds - lastOdometryArrival <= odometryTimeout;
    std::optional<Pose2> robotPose = hasOdometry ? poseHistory.FindPose(cloudSeconds) : std::nullopt;
    const Pose2 robot = robotPose.value_or(Pose2{});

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
    // Empty / nearly empty cloud (dropped data): skipped, the held clusters stay so nothing blinks.
    if (lidar.skipped) {
      PublishDebugMessage("nearly empty cloud skipped, held clusters kept", " (" +
        std::to_string(cloudPoints.size()) + " points, typical " +
        std::to_string(std::lround(pipeline->CalculateTypicalCount())) + ")");
      return;
    }
    const GroundPlane & floorPlane = lidar.floorPlane;
    const std::vector<Cluster> & steadyClusters = lidar.steadyClusters;

    // --- held for the fusion, which runs on the next camera frames
    heldLidarFrame = LidarFrame{steadyClusters, lidar.walls, robot, robotPose.has_value(), cloudSeconds, arrivalSeconds,
      floorPlane};

    // One summary line per cloud at DEBUG log level (shown with --ros-args --log-level debug).
    std::size_t coastingCount = 0;
    for (const auto & cluster : steadyClusters) {
      coastingCount += cluster.isCoasting ? 1 : 0;
    }
    RCLCPP_DEBUG(get_logger(),
      "cloud %zu pts -> %zu kept (plane z0 %.3f tilt %.1f deg, %d inliers%s) -> %zu occupied cells (%.2f ms) -> "
      "%zu clusters, %zu walls -> %zu steady (%zu coasting)",
      lidar.cloudPoints, lidar.obstaclePoints, floorPlane.heightAtOrigin, floorPlane.CalculateTiltDegrees(),
      floorPlane.inliers, floorPlane.fitted ? "" : ", flat", lidar.occupied, 1e3 * lidar.mapSeconds, lidar.clusters.size(), lidar.walls.size(), steadyClusters.size(), coastingCount);
  }

  // One camera frame: the held lidar clusters moved to the image's moment, fused with the camera, and every
  // output published with the image stamp. Without a cloud younger than lidarTimeout nothing is published.
  void FuseAndPublish()
  {
    isCameraFrameFused = true;
    if (!heldLidarFrame || GetNowSeconds() - heldLidarFrame->arrivalSeconds > lidarTimeout) {
      PublishDebugMessage("no fresh lidar cloud, nothing published");
      return;
    }
    const auto imageStamp = cameraObstacles->header.stamp;
    Pose2 imageRobot = heldLidarFrame->robot;
    double lidarAgeSeconds = 0.0;
    if (heldLidarFrame->hasRobotPose && clockOffset.IsKnown()) {
      const double imageGo2Seconds = ConvertStampToSeconds(imageStamp) - clockOffset.GetOffset();
      imageRobot = poseHistory.FindPose(imageGo2Seconds).value_or(heldLidarFrame->robot);
      lidarAgeSeconds = imageGo2Seconds - heldLidarFrame->cloudSeconds;
    }
    std::vector<Cluster> clusters;
    clusters.reserve(heldLidarFrame->clusters.size());
    for (const auto & cluster : heldLidarFrame->clusters) {
      clusters.push_back(MoveClusterBetweenPoses(cluster, heldLidarFrame->robot, imageRobot, lidarAgeSeconds));
    }
    std::vector<WallLine> walls = heldLidarFrame->walls;
    for (auto & wall : walls) {
      wall.start = ShiftPointBetweenPoses(wall.start, heldLidarFrame->robot, imageRobot);
      wall.end = ShiftPointBetweenPoses(wall.end, heldLidarFrame->robot, imageRobot);
    }

    const bool hasFrameLeader = cameraLeader && cameraLeader->header.stamp == imageStamp;
    const FusionOutput fused = fusion.Fuse(BuildCameraInput(), clusters, ConvertStampToSeconds(imageStamp));

    if (hasFrameLeader) {
      leaderPublisher->publish(BuildLeaderMessage(fused.leader, imageStamp));
    }
    PublishFreeRegion(fused, imageRobot, imageStamp);
    staticObstaclesPublisher->publish(BuildObstaclesMessage(fused, imageStamp, true));
    combinedObstaclesPublisher->publish(BuildObstaclesMessage(fused, imageStamp, false));
    scanPublisher->publish(BuildScanMessage(BuildScan(clusters, scanRays, rangeMin, rangeMax), imageStamp));
    if (markersPublisher) {
      markersPublisher->publish(BuildMarkers(clusters, fused, heldLidarFrame->floorPlane, walls, imageStamp));
    }
  }

  // The free region from the held cloud's hit grid, for the robot at the image's time, towards the fused leader
  // (while VISIBLE; otherwise the window keeps its direction). Published in base_link of the image's time.
  void PublishFreeRegion(const FusionOutput & fused, const Pose2 & imageRobot,
    const builtin_interfaces::msg::Time & stamp)
  {
    const LeaderData & leader = fused.leader;
    std::optional<Point2> leaderOdom;
    if (leader.status == LEADER_VISIBLE && IsFinite(leader.closest)) {
      leaderOdom = imageRobot.ConvertToOdom(leader.closest);
    }
    // Moving obstacles: the nearest maxMovingObstacles people (they may start moving any time) or obstacles with a
    // velocity. The MPC keeps clear of them along their predicted motion; the region leaves them out.
    std::vector<const ObstacleData *> moving;
    for (const auto & fusedObstacle : fused.obstacles) {
      const ObstacleData & obstacle = fusedObstacle.data;
      if (IsFinite(obstacle.closest) && (obstacle.isPerson || CalculateLength(obstacle.velocity) > 0.0)) {
        moving.push_back(&obstacle);
      }
    }
    std::sort(moving.begin(), moving.end(), [](const ObstacleData * first, const ObstacleData * second) {
        return CalculateLength(first->closest) < CalculateLength(second->closest);
      });
    if (moving.size() > static_cast<std::size_t>(maxMovingObstacles)) {
      moving.resize(static_cast<std::size_t>(maxMovingObstacles));
    }
    std::vector<Point2> movingOdom;
    for (const auto * obstacle : moving) {
      movingOdom.push_back(imageRobot.ConvertToOdom(obstacle->closest));
    }
    const FreeRegionResult & region = freeRegion->Update(pipeline->GetGrid(), imageRobot, leaderOdom, movingOdom);
    RCLCPP_DEBUG(get_logger(), "region: %zu lines, %d iterations%s%s, %zu occupied cells, %zu points, %.2f ms",
      region.lines.size(), region.iterations, region.ranOutOfLines ? " (ran out of lines)" : "",
      leaderOdom ? (region.leaderInside ? ", leader inside" : ", leader blocked") : "",
      region.occupiedCells, region.obstaclePoints, 1e3 * region.seconds);

    PerceptionFreeRegion regionMessage;
    regionMessage.header.stamp = stamp;
    regionMessage.header.frame_id = baseFrame;
    regionMessage.valid = region.valid;
    regionMessage.odom_x = imageRobot.x;
    regionMessage.odom_y = imageRobot.y;
    regionMessage.odom_yaw = imageRobot.yaw;
    if (region.valid) {
      // n . p_odom >= offset with p_odom = R p + t:  (R^T n) . p >= offset - n . t
      for (const auto & line : region.lines) {
        const Point2 normal = imageRobot.RotateToBase(line.normal);
        PerceptionHalfPlane halfPlane;
        halfPlane.normal.x = normal.x;
        halfPlane.normal.y = normal.y;
        halfPlane.offset = line.offset - line.normal.x * imageRobot.x - line.normal.y * imageRobot.y;
        regionMessage.half_planes.push_back(halfPlane);
      }
      for (const auto & corner : region.polygon) {
        regionMessage.polygon.push_back(MakePointMessage(imageRobot.ConvertToBase(corner)));
      }
      for (std::size_t index = 0; index < 4; ++index) {
        regionMessage.rectangle[index] = MakePointMessage(imageRobot.ConvertToBase(region.rectangle[index]));
      }
      // C_base = R^T C R (R: base -> odom rotation)
      const double cosine = std::cos(imageRobot.yaw);
      const double sine = std::sin(imageRobot.yaw);
      const double a = region.ellipse.c11;
      const double b = region.ellipse.c12;
      const double d = region.ellipse.c22;
      regionMessage.ellipse_center = MakePointMessage(imageRobot.ConvertToBase(region.ellipse.centre));
      regionMessage.ellipse_shape[0] = cosine * cosine * a + 2.0 * cosine * sine * b + sine * sine * d;
      regionMessage.ellipse_shape[1] = -cosine * sine * a + (cosine * cosine - sine * sine) * b + cosine * sine * d;
      regionMessage.ellipse_shape[2] = sine * sine * a - 2.0 * cosine * sine * b + cosine * cosine * d;
      regionMessage.iterations = static_cast<uint8_t>(std::min(region.iterations, 255));
      regionMessage.leader_inside = region.leaderInside;
      for (const auto * obstacle : moving) {
        PerceptionObstacle obstacleMessage;
        obstacleMessage.closest_point = MakePointMessage(obstacle->closest);
        obstacleMessage.line_of_sight_point = MakePointMessage(obstacle->lineOfSight);
        obstacleMessage.velocity = MakeVectorMessage(obstacle->velocity);
        obstacleMessage.position_uncertainty = static_cast<float>(obstacle->positionSigma);
        obstacleMessage.velocity_uncertainty = static_cast<float>(obstacle->velocitySigma);
        obstacleMessage.is_person = obstacle->isPerson;
        regionMessage.moving_obstacles.push_back(obstacleMessage);
      }
    }
    freeRegionPublisher->publish(regionMessage);
    if (regionMarkersPublisher) {
      regionMarkersPublisher->publish(BuildRegionMarkers(regionMessage));
    }
  }

  // RViz: the region as a green outline, the rectangle yellow, the ellipse cyan.
  MarkerArray BuildRegionMarkers(const PerceptionFreeRegion & regionMessage)
  {
    MarkerArray markerArray;
    Marker clearMarker;
    clearMarker.action = Marker::DELETEALL;
    markerArray.markers.push_back(clearMarker);
    if (!regionMessage.valid) {
      return markerArray;
    }
    const auto MakeStrip = [&](const char * name, float red, float green, float blue) {
        Marker strip;
        strip.header = regionMessage.header;
        strip.ns = name;
        strip.type = Marker::LINE_STRIP;
        strip.pose.orientation.w = 1.0;
        strip.scale.x = 0.03;
        strip.color.r = red;
        strip.color.g = green;
        strip.color.b = blue;
        strip.color.a = 1.0f;
        return strip;
      };
    Marker polygon = MakeStrip("region", 0.1f, 0.9f, 0.1f);
    polygon.points = regionMessage.polygon;
    if (!polygon.points.empty()) {
      polygon.points.push_back(polygon.points.front());
      markerArray.markers.push_back(polygon);
    }
    Marker rectangle = MakeStrip("rectangle", 1.0f, 0.9f, 0.1f);
    rectangle.points.assign(regionMessage.rectangle.begin(), regionMessage.rectangle.end());
    rectangle.points.push_back(rectangle.points.front());
    markerArray.markers.push_back(rectangle);
    Marker ellipse = MakeStrip("ellipse", 0.1f, 0.8f, 1.0f);
    const auto & shape = regionMessage.ellipse_shape;
    for (int index = 0; index <= 48; ++index) {
      const double turn = 2.0 * M_PI * index / 48.0;
      geometry_msgs::msg::Point point;
      point.x = regionMessage.ellipse_center.x + shape[0] * std::cos(turn) + shape[1] * std::sin(turn);
      point.y = regionMessage.ellipse_center.y + shape[1] * std::cos(turn) + shape[2] * std::sin(turn);
      ellipse.points.push_back(point);
    }
    markerArray.markers.push_back(ellipse);
    return markerArray;
  }

  // This computer's current time (or the simulation time with use_sim_time), in seconds.
  double GetNowSeconds() {return now().seconds();}

  // True when a camera leader message arrived at most cameraTimeout ago.
  bool IsCameraLeaderFresh()
  {
    return cameraLeader && GetNowSeconds() - cameraLeaderArrival <= cameraTimeout;
  }

  // The newest camera frame, already in base_link of the image's time. The leader is the newest one younger than
  // cameraTimeout (normally the one of this frame; only published when it is).
  FusionInput BuildCameraInput()
  {
    FusionInput fusionInput;
    fusionInput.hasCamera = true;
    if (IsCameraLeaderFresh()) {
      const PerceptionLeader & leaderMessage = *cameraLeader;
      LeaderData & leader = fusionInput.leader;
      leader.status = leaderMessage.status;
      leader.closest = ConvertPointMessage(leaderMessage.closest_point);
      leader.velocity = ConvertVectorMessage(leaderMessage.velocity);
      leader.positionSigma = leaderMessage.position_uncertainty;
      leader.velocitySigma = leaderMessage.velocity_uncertainty;
      leader.lostDuration = leaderMessage.lost_duration;
      leader.lastKnown = ConvertPointMessage(leaderMessage.last_known_point);
    }
    for (const auto & obstacleMessage : cameraObstacles->obstacles) {
      ObstacleData obstacle;
      obstacle.closest = ConvertPointMessage(obstacleMessage.closest_point);
      obstacle.lineOfSight = ConvertPointMessage(obstacleMessage.line_of_sight_point);
      obstacle.velocity = ConvertVectorMessage(obstacleMessage.velocity);
      obstacle.positionSigma = obstacleMessage.position_uncertainty;
      obstacle.velocitySigma = obstacleMessage.velocity_uncertainty;
      obstacle.isPerson = obstacleMessage.is_person;
      fusionInput.obstacles.push_back(obstacle);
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
      obstacleMessage.is_person = fusedObstacle.data.isPerson;
      obstacleMessage.is_wall = IsFinite(fusedObstacle.data.wallStart) && IsFinite(fusedObstacle.data.wallEnd);
      if (obstacleMessage.is_wall) {
        obstacleMessage.wall_start = MakePointMessage(fusedObstacle.data.wallStart);
        obstacleMessage.wall_end = MakePointMessage(fusedObstacle.data.wallEnd);
      }
      obstaclesMessage.obstacles.push_back(obstacleMessage);
    }
    return obstaclesMessage;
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

  // Reports a problem: "LidarRegion: <whatHappened><details>" as a warning in the log (/rosout) and on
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
    debugMessage.data = "LidarRegion: " + whatHappened + details;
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
  int maxMovingObstacles = 5;   // people / moving obstacles sent with the region (follow_leader_region: MAX_MOVING)

  // Processing state
  // One object per pipeline step, each keeping its own memory between clouds.
  ClockOffset clockOffset;
  PoseHistory poseHistory;
  std::unique_ptr<ObstaclePipeline> pipeline;   // gate, floor, memory + clusters, tracker
  std::unique_ptr<FreeRegion> freeRegion;       // convex free polygon from the pipeline's hit grid
  Fusion fusion;
  bool warnedNoOdometry = false;   // the "no odometry" message is sent only once

  // Held lidar frame
  // The newest tracked clusters and walls, used by every camera frame until the next cloud (empty until the first).
  std::optional<LidarFrame> heldLidarFrame;

  // Latest inputs
  // Arrival times are on this computer's clock; -1 = nothing received yet.
  double lastOdometryArrival = -1.0;
  double lastCloudArrival = -1.0;
  PerceptionLeader::ConstSharedPtr cameraLeader;
  PerceptionObstacleArray::ConstSharedPtr cameraObstacles;
  double cameraLeaderArrival = 0.0;
  bool isCameraFrameFused = false;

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
  rclcpp::Publisher<PerceptionFreeRegion>::SharedPtr freeRegionPublisher;
  rclcpp::Publisher<MarkerArray>::SharedPtr regionMarkersPublisher;
};

}  // namespace region_nav

// Starts ROS, runs the node until Ctrl+C (spin calls the callbacks whenever a message arrives), then shuts down.
int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<region_nav::LidarRegionNode>());
  rclcpp::shutdown();
  return 0;
}
