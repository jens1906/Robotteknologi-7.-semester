// region_lidar: lidar_graph_node (the lidar part of perception, fused with the camera part) plus the free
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
//                                                            nearest moving obstacles (what region_follower reads)
//   /perception/region_markers      visualization_msgs/MarkerArray  region polygon, rectangle, ellipse
//   /perception/debug               std_msgs/String          'RegionLidar: <what happened>'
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


// ===== Configuration ==============================================================================================
// The tuned values, the defaults of every parameter (no params file needed; each can still be set with
// --ros-args -p name:=value). Frames: base_link (x forward, y left). Units: m, s, rad.
// Origin of values: MEASURED = from the Go2 / its bag, COPIED = same as perception_params.yaml or 2dSim's
// perception.yaml, GUESS = engineering judgement, never tuned.
// Node-level values (baseFrame base_link, publishMarkers true, cameraTimeout / lidarTimeout / odometryTimeout 0.5 s,
// clockOffsetWindow 5 s, scanRays 720, regionMaxMovingObstacles 5) are the members' initial values below.

// Lidar steps: filter, cloud gate, hit grid, object graph, tracker (parameter names in node_params.hpp).
PipelineParams MakePipelineConfig()
{
  PipelineParams config;

  // --- floor + cloud filter
  // The floor is a plane fitted to each cloud: the body pitches/rolls up to ~6 deg while walking, which is
  // +-0.25 m of floor height at 5 m. Bag go2_all_topics_6_10_11_28: floor z0 -0.37..-0.40 in base_link,
  // tilt 1-4 deg, residual std 2.3 cm, 99 % within 8.6 cm.
  FilterParams & filter = config.filter;
  filter.floorZ = -0.38;              // floorZ, MEASURED: floor height at base_link (start value and fallback)
  filter.floorSearch = 0.15;          // floorSearch, GUESS: plane height stays within floorZ +- this; also the band
  filter.floorFitRange = 4.0;         // floorFitRange, GUESS: m, points nearer than this are used for the fit
  filter.floorMaxTiltDeg = 10.0;      // floorMaxTilt, GUESS: deg, steeper planes are rejected (last good plane kept)
  filter.floorInlierBand = 0.04;      // floorInlierBand, MEASURED: ~2 sigma of the floor residual
  filter.floorMinimumPoints = 50;     // floorMinimumPoints, GUESS: inliers needed to accept a plane
  filter.groundHeight = 0.10;         // groundHeight, MEASURED: m above the plane that counts as floor (99 % within 8.6 cm)
  filter.maxHeight = 1.9;             // maxHeight, GUESS: m above the floor; higher (ceilings, overhangs) is ignored
  filter.bodyMin = {-0.45, -0.2};     // bodyBoxMin / bodyBoxMax, COPIED from the Gazebo lidar emulator: the robot itself
  filter.bodyMax = {0.30, 0.2};
  filter.footMin = {0.30, 0.06};      // footBoxMin / footBoxMax / footMaxHeight
  filter.footMax = {0.42, 0.2};
  filter.footMaxHeight = 0.30;
  filter.rangeMin = 0.30;             // rangeMin, COPIED: Unitree crops the body out to about this
  filter.rangeMax = 6.0;              // obstacleMaxRange, COPIED: m, farther points are ignored

  // --- cloud gate
  config.gate.minFraction = 0.3;      // emptyCloudFraction, GUESS: a cloud with fewer than this share of the typical
  config.gate.minPoints = 50;         // emptyCloudPoints, GUESS: ... or fewer points is skipped, last output repeated,
  config.gate.maxSkipped = 4;         // maxSkippedClouds, GUESS: ... at most this many in a row

  // --- memory: rolling bit-history grid in odom (rolling_grid.hpp)
  // Against flicker: the L1 gives only ~1400 points per cloud. One bit per cloud (32 clouds = ~2.1 s at 15 Hz).
  // A cell is alive while the clouds since its last hit stay below clamp(holdFactor * its own hit spacing,
  // minHold, maxHold): dense hits clear fast, sparse ones are held longer.
  RollingGridParams & grid = config.grid;
  grid.cellSize = 0.1;                // gridCellSize, m. 0.2 (gridCells 64) was tried: half the new ids and 2.6x faster,
                                      // but more drops (0.0234 vs 0.0168 per object per cloud), +5 % leader id switches
  grid.gridCells = 128;               // gridCells: per side (power of two, >= 64): 12.8 m, robot in the middle
  grid.historyWindow = 32;            // historyWindow: clouds of history used (<= 32)
  grid.minCellHits = 2;               // minCellHits, GUESS: hits needed before a cell is alive; 1 = no speckle filter
  grid.minHold = 5;                   // minHold, GUESS: misses in a row a densely hit cell survives
  grid.holdFactor = 3.0;              // holdFactor, GUESS: ... a sparse cell survives this times its hit spacing
  grid.maxHold = 16;                  // maxHold, GUESS: ... at most this many clouds (~1 s)
  grid.centroidRate = 0.3;            // centroidRate, GUESS: weight of a new cloud in a cell's sub-cell position
  grid.maxUnseenClouds = 75;          // maxUnseenClouds, GUESS: clouds out of view before a cell is forgotten

  // --- objects: object graph over the alive cells (object_graph.hpp, graph_clusters.hpp)
  GraphParams & graph = config.graph;
  graph.linkDistance = 0.15;          // linkDistance, GUESS: m, cells this close are one object ...
  graph.linkAngle = 0.04;             // linkAngle, GUESS: rad, ... or closer than range * this (L1 sparser far away)
  graph.maxReach = 3;                 // maxReach: cells, cap of the range-dependent link reach
  graph.minObjectCells = 2;           // minObjectCells, GUESS: smaller objects are noise near ...
  graph.minObjectCellsFar = 1;        // minObjectCellsFar, GUESS: ... falling linearly to this at obstacleMaxRange
  graph.steadyCellHits = 8;           // steadyCellHits: smaller objects are kept when one cell was hit by this many of
                                      // the last 32 clouds (thin poles / chair legs). MEASURED (13 bags) vs 0 = off: 8
                                      // and up change nothing (drops/s 8.26 vs 8.23, leader id switches 299 vs 299);
                                      // 4: 8.51, 314. minObjectCells 1 instead was worse: drops/s 9.47, 335 switches
  graph.wallEnterRadius = 0.25;       // wallEnterRadius, MEASURED (13 bags): m, a larger node becomes a wall ...
  graph.wallExitRadius = 0.25;        // wallExitRadius: ... and stays one down to this. Drops per object per cloud:
                                      // 0.6/0.6 0.0254, 0.9/0.6 0.0202, 1.2/0.6 0.0168, 1.5/0.6 0.0155 (lidar_obstacles 0.0234)
  graph.segmentTolerance = 0.12;      // segmentTolerance, GUESS: m, a cell this close to a wall line belongs to it
  graph.maxFillGap = 0.6;             // maxFillGap
  graph.minLineCells = 5;             // minLineCells
  graph.maxWallLines = 16;            // maxWallLines
  graph.chunkSize = 0.3;              // wallChunk, GUESS: m, walls are published in pieces this size

  // --- tracking: association and motion (IMM: static / constant velocity / turning, in odom)
  TrackerParams & tracker = config.tracker;
  tracker.gateChi2 = 9.21;            // gateChi2: 99 % of a 2D Gaussian, Mahalanobis gate of the predicted position
  tracker.minimumGate = 0.25;         // minimumGate, GUESS: m, always inside the gate ...
  tracker.maximumGate = 0.5;          // maximumGate, MEASURED (bag): m, ... never beyond (1.0 gave more ID jumps)
  tracker.mergeRadius = 0.45;         // mergeRadius, GUESS: m, clusters fitting one confirmed track are joined (legs)
  tracker.shapeSigmaScale = 0.25;     // shapeSigmaScale, GUESS: centroid sigma += this * cluster radius
  tracker.noiseAdaptRate = 0.2;       // noiseAdaptRate, GUESS: measurement noise follows the real centroid jumps ...
  tracker.maxNoiseScale = 25.0;       // maxNoiseScale, GUESS: ... up to this times the modelled variance
  tracker.imm.staticPositionNoise = 0.05;   // staticPositionNoise, GUESS: m/sqrt(s), drift of a standing object
  tracker.imm.cvAccelerationNoise = 1.5;    // cvAccelerationNoise, GUESS: m/s^2, walking person
  tracker.imm.ctAccelerationNoise = 0.8;    // ctAccelerationNoise, GUESS: m/s^2
  tracker.imm.ctTurnNoise = 0.3;            // ctTurnNoise, GUESS: rad/s^2 (1.0 lets the turn rate wander)
  tracker.imm.modeSwitchRate = 0.3;         // modeSwitchRate, GUESS: 1/s (1.0 lets static drag velocities to 0)
  tracker.minimumSpeed = 0.15;        // minimumSpeed, COPIED: m/s, slower (or slower than 2 sigma) is published as 0
  tracker.staticPublishProbability = 0.6;   // staticPublishProbability, GUESS: 0 when the static model is this likely
  tracker.unknownVelocitySigma = 1.5; // unknownVelocitySigma, COPIED: m/s, velocity sigma before the second sighting
  tracker.velocitySightings = 2;      // velocitySightings, GUESS: sightings before a velocity is published
  tracker.minimumVelocitySigma = 0.05;      // minimumVelocitySigma, GUESS: m/s
  tracker.staticVelocitySigma = 0.1;  // staticVelocitySigma, GUESS: m/s, velocity sigma of wall pieces (velocity 0)

  // --- tracking: persistence (Bayes existence probability per track, against flicker)
  tracker.missWindow = 2;             // missWindow, MEASURED (bag): a miss counts once per this many missed clouds in a
                                      // row. Blinks/s 3.9 -> 3.4 at the full rate (3: no further gain)
  tracker.birthExistence = 0.3;       // birthExistence, GUESS: a new cluster; one sighting is never published
  tracker.confirmExistence = 0.7;     // confirmExistence, GUESS: published from here (2 sightings) ...
  tracker.keepExistence = 0.35;       // keepExistence, GUESS: ... until it falls below this
  tracker.deleteExistence = 0.05;     // deleteExistence, GUESS: track dropped
  tracker.maxExistence = 0.9999;      // maxExistence, GUESS: cap; ~9 misses in a row near (0.6 s)
  tracker.detectionProbabilityNear = 0.7;   // detectionProbabilityNear, MEASURED (bag, least flicker)
  tracker.detectionProbabilityFar = 0.4;    // detectionProbabilityFar
  tracker.detectionNearRange = 1.0;   // detectionNearRange
  tracker.detectionFarRange = 5.0;    // detectionFarRange
  tracker.falseAlarmProbability = 0.1;      // falseAlarmProbability, GUESS: chance a cluster is noise ...
  tracker.falseAlarmPoints = 3;       // falseAlarmPoints, GUESS: ... raised for clusters of fewer points
  tracker.occludedDetectionFactor = 0.1;    // occludedDetectionFactor, GUESS: when a nearer cluster hides the track
  tracker.occlusionMargin = 0.3;      // occlusionMargin, GUESS: m
  tracker.trackTimeout = 1.0;         // trackTimeout, COPIED: s unseen before a track is dropped regardless ...
  tracker.occludedTimeout = 3.0;      // occludedTimeout, GUESS: ... or this while occluded
  tracker.maxPositionSigma = 1.5;     // maxPositionSigma, GUESS: m, track dropped when its position gets this uncertain
  tracker.lidarRangeStd = {0.02, 0.005};    // lidarRangeStd, COPIED (2dSim, Unitree L1 spec): std = a + b * range
  return config;
}

// Fusion with the camera.
FusionParams MakeFusionConfig()
{
  FusionParams config;
  config.matchGate = 0.5;             // matchGate, GUESS: m, camera point to nearest lidar point of a cluster ...
  config.matchSigmas = 3.0;           // matchSigmas, GUESS: ... or this many camera position sigmas, the larger
  config.stickyBonus = 0.2;           // stickyBonus, GUESS: m off the cost of the leader's cluster of the last cloud
  config.leaderFootprint = 0.6;       // leaderFootprint
  config.personMemoryTime = 3.0;      // personMemoryTime, GUESS: s a standing track stays a person after its last match
  config.minimumPositionUncertainty = 0.05;   // minimumPositionUncertainty, COPIED: m, published at least this
  config.cameraPosition = {0.355, -0.012};    // cameraPosition, MEASURED (2026-11-29): colour lens = perception
                                              // cameraX/cameraY + 59 mm right of camera_link; start of the line of sight
  return config;
}

// Free region (free_region.hpp): what navigation drives in, instead of the obstacle list.
FreeRegionParams MakeRegionConfig()
{
  FreeRegionParams config;
  config.maxLines = 8;                // regionMaxLines: Z (region_follower: MAX_LINES, 8; raise both together)
  config.movingClearRadius = 0.4;     // regionMovingClearRadius: m around each moving obstacle left out of the region
  config.windowHalfSize = 3.5;        // regionWindowHalfSize: m, > MPC reach (1.5 m/s * 1 s) + reanchor distance
  config.reanchorDistance = 0.5;      // regionReanchorDistance: m the robot moves before the window is moved
  config.reanchorAngle = 0.1;         // regionReanchorAngle: rad the leader direction turns before the window turns
                                      // (6 deg; 15 deg missed doors)
  config.leaderSideSteps = 0;         // regionLeaderSideSteps: cells the leader side grows per round; 0 = until blocked
                                      // first (2 made the rectangle room-wide before it reached a door: stuck)
  config.maxRectangleReach = 3.0;     // regionMaxRectangleReach: m from the robot's cell to a rectangle side
  config.maxIterations = 8;           // regionMaxIterations: IRIS iterations at most
  config.minAreaGain = 0.02;          // regionMinAreaGain, GUESS: stop when the ellipse grows less than this
  config.leaderClearRadius = 0.5;     // regionLeaderClearRadius, GUESS: m around the leader that is not an obstacle
  config.robotClearRadius = 0.25;     // regionRobotClearRadius: m around the robot (its own body)
  config.keepLeaderInside = true;     // regionKeepLeaderInside: line of sight, the region holds the visible leader
  config.leaderMinRobotSlack = 0.3;   // regionLeaderMinRobotSlack: m each line must leave the robot while the leader is
                                      // held (0.001 let a shelf corner 0.09 m off the line squeeze the robot: it spun)
  return config;
}

}  // namespace

// The ROS node. Order: constructor (parameters + topics), callbacks (one per input topic), logic functions.
class RegionLidarNode : public rclcpp::Node
{
public:
  // Reads every parameter (default value = the configuration above, overridden by --ros-args -p or a params file),
  // builds the processing objects with them, and creates the subscriptions and publishers.
  RegionLidarNode()
  : Node("region_lidar"), clockOffset(declare_parameter("clockOffsetWindow", 5.0))
  {
    DeclareParameter("baseFrame", baseFrame);
    // Everything of the lidar steps (filter, grid, graph, tracker, cloud gate): node_params.hpp.
    const PipelineParams pipelineParams = DeclarePipelineParameters(*this, MakePipelineConfig());
    const FilterParams & filterParams = pipelineParams.filter;

    // Fusion parameters
    FusionParams fusionParams = MakeFusionConfig();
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
    FreeRegionParams regionParams = MakeRegionConfig();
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

    RCLCPP_INFO(get_logger(), "RegionLidar: started");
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
      RCLCPP_INFO(get_logger(), "RegionLidar: lidar cloud received, fusing camera and lidar");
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

  // Reports a problem: "RegionLidar: <whatHappened><details>" as a warning in the log (/rosout) and on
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
    debugMessage.data = "RegionLidar: " + whatHappened + details;
    RCLCPP_WARN(get_logger(), "%s", debugMessage.data.c_str());
    debugPublisher->publish(debugMessage);
  }

  // Declares one parameter with the current value as its default, then writes the value it gets back
  // into it. Used by the constructor for every setting. Works for text, true/false, decimals and whole numbers;
  // ROS stores whole numbers as int64, so int and size_t settings are converted to int64 and back.
  // Declares a parameter (node_params.hpp): the default is the current value, -p / a params file overrides it.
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
  int maxMovingObstacles = 5;   // people / moving obstacles sent with the region (region_follower: MAX_MOVING)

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
  rclcpp::spin(std::make_shared<region_nav::RegionLidarNode>());
  rclcpp::shutdown();
  return 0;
}
