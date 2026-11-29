// lidar_graph_bag_eval: runs the lidar steps (pipeline.hpp) over a recorded bag, offline and deterministic, and
// prints how steady the published obstacles are and how long the grid + graph step takes.
//
//   ros2 run lidar_graph lidar_graph_bag_eval <bag folder> [--csv file] [--velocity-csv file] [--ros-args -p name:=value ...]
//
// Reads /utlidar/robot_odom and /utlidar/cloud_base in the order they were recorded, as the node gets them. The
// parameters are the node's (node_params.hpp); without --params-file the installed lidar_graph_params.yaml is
// used; -p overrides single values, so parameter variants can be compared on the same bag.
//
// Metrics (published = the tracker's steady clusters; "objects" = not wall pieces):
//   new ids/s     objects published for the first time (a new track for something already seen = an id switch)
//   drops/s       objects published in the previous cloud but not in this one (blinking out)
//   returns/s     objects published again after a drop (blinking back)
//   published     obstacles published per cloud (objects + wall pieces), walls = wall segments per cloud (graph)
//   drop rate     drops per published object per cloud (churn independent of how many objects there are)
//   coverage      share of this cloud's obstacle points within 0.15 m of a published obstacle's point (missed
//                 obstacles lower it; a memory that only publishes fewer objects cannot look better by that)
//   leader        clouds with the camera's leader VISIBLE (/perception/camera/leader, newest within 0.25 s): how
//                 often a published cluster is within 0.5 m of the leader's closest point, and how often the
//                 track id of that cluster changed (a new track for the same person)
//   map ms        grid + graph step per cloud (mean, p95, max); total ms = the whole pipeline
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <memory>
#include <optional>
#include <cmath>
#include <set>
#include <unordered_set>
#include <string>
#include <vector>

#include "ament_index_cpp/get_package_share_path.hpp"
#include "follow_anywhere_interfaces/msg/perception_leader.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp/serialization.hpp"
#include "rosbag2_cpp/reader.hpp"
#include "rosbag2_storage/storage_filter.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"

#include "lidar_graph/node_params.hpp"
#include "lidar_graph/pipeline.hpp"
#include "lidar_graph/ros_io.hpp"

namespace
{

using lidar_graph::Cluster;

constexpr const char * ODOMETRY_TOPIC = "/utlidar/robot_odom";
constexpr const char * CLOUD_TOPIC = "/utlidar/cloud_base";
constexpr const char * LEADER_TOPIC = "/perception/camera/leader";
constexpr double ODOMETRY_TIMEOUT = 0.5;   // s, as the node's odometryTimeout
constexpr double LEADER_MAX_AGE = 0.25;    // s between the camera leader's and the cloud's arrival
constexpr double LEADER_GATE = 0.5;        // m, leader point to the nearest point of a cluster
constexpr double COVERAGE_DISTANCE = 0.15; // m

// Share of `points` (base_link, within the view range) within COVERAGE_DISTANCE of a point of `clusters`.
// The cluster points go into a hash grid of COVERAGE_DISTANCE cells; each point checks its 3 x 3 neighbourhood.
std::pair<std::size_t, std::size_t> CountCovered(const std::vector<lidar_graph::Point2> & points,
  const std::vector<Cluster> & clusters, double rangeMin, double rangeMax)
{
  auto key = [](double x, double y) {
      return (static_cast<std::int64_t>(std::floor(x / COVERAGE_DISTANCE)) << 32) ^
             (static_cast<std::int64_t>(std::floor(y / COVERAGE_DISTANCE)) & 0xffffffffLL);
    };
  std::unordered_set<std::int64_t> occupied;
  std::vector<lidar_graph::Point2> clusterPoints;
  for (const auto & cluster : clusters) {
    for (const auto & point : cluster.points) {
      occupied.insert(key(point.x, point.y));
      clusterPoints.push_back(point);
    }
  }
  std::size_t inRange = 0;
  std::size_t covered = 0;
  for (const auto & point : points) {
    const double range = lidar_graph::CalculateLength(point);
    if (range < rangeMin || range > rangeMax) {
      continue;
    }
    ++inRange;
    bool near = false;
    for (int stepX = -1; stepX <= 1 && !near; ++stepX) {
      for (int stepY = -1; stepY <= 1 && !near; ++stepY) {
        near = occupied.count(key(point.x + stepX * COVERAGE_DISTANCE, point.y + stepY * COVERAGE_DISTANCE)) > 0;
      }
    }
    covered += near ? 1 : 0;
  }
  return {covered, inRange};
}

double CalculatePercentile(std::vector<double> values, double fraction)
{
  if (values.empty()) {
    return 0.0;
  }
  std::sort(values.begin(), values.end());
  const auto index = static_cast<std::size_t>(fraction * static_cast<double>(values.size() - 1) + 0.5);
  return values[std::min(index, values.size() - 1)];
}

double CalculateMean(const std::vector<double> & values)
{
  double sum = 0.0;
  for (double value : values) {
    sum += value;
  }
  return values.empty() ? 0.0 : sum / static_cast<double>(values.size());
}

// Steadiness of the published objects, from cloud to cloud.
struct Steadiness
{
  std::set<int> everPublished;
  std::set<int> previous;
  std::size_t newIds = 0;
  std::size_t drops = 0;
  std::size_t returns = 0;

  void Add(const std::vector<Cluster> & published)
  {
    std::set<int> current;
    for (const auto & cluster : published) {
      if (!cluster.isChunk && cluster.trackId >= 0) {
        current.insert(cluster.trackId);
      }
    }
    for (int id : current) {
      if (!everPublished.count(id)) {
        ++newIds;
        everPublished.insert(id);
      } else if (!previous.count(id)) {
        ++returns;
      }
    }
    for (int id : previous) {
      drops += current.count(id) ? 0 : 1;
    }
    previous = std::move(current);
  }
};

}  // namespace

int main(int argc, char ** argv)
{
  // Own arguments before --ros-args: the bag folder and --csv file.
  std::string bagFolder;
  std::string csvPath;
  std::string velocityCsvPath;
  std::vector<std::string> rosArguments;   // everything after --ros-args, given to the node after the default yaml
  bool hasParamsFile = false;
  bool inRosArgs = false;
  for (int argument = 1; argument < argc; ++argument) {
    const std::string text = argv[argument];
    if (text == "--ros-args") {
      inRosArgs = true;
    } else if (inRosArgs) {
      hasParamsFile = hasParamsFile || text == "--params-file";
      rosArguments.push_back(text);
    } else if (text == "--csv" && argument + 1 < argc) {
      csvPath = argv[++argument];
    } else if (text == "--velocity-csv" && argument + 1 < argc) {
      velocityCsvPath = argv[++argument];
    } else {
      bagFolder = text;
    }
  }
  if (bagFolder.empty()) {
    std::fprintf(stderr, "usage: lidar_graph_bag_eval <bag folder> [--csv file] [--velocity-csv file] [--ros-args -p name:=value]\n");
    return 2;
  }

  rclcpp::init(argc, argv);
  // Node arguments win over the global ones, so the default yaml goes first and the command line's after it.
  rclcpp::NodeOptions options;
  std::vector<std::string> nodeArguments{"--ros-args"};
  if (!hasParamsFile) {
    nodeArguments.push_back("--params-file");
    nodeArguments.push_back(
      (ament_index_cpp::get_package_share_path("lidar_graph") / "config" / "lidar_graph_params.yaml").string());
  }
  nodeArguments.insert(nodeArguments.end(), rosArguments.begin(), rosArguments.end());
  options.arguments(nodeArguments);
  // Named like the real node, so the yaml's `lidar_graph:` section applies.
  auto node = std::make_shared<rclcpp::Node>("lidar_graph", options);
  const lidar_graph::PipelineParams pipelineParams = lidar_graph::DeclarePipelineParameters(*node);
  lidar_graph::ObstaclePipeline pipeline(pipelineParams);

  rosbag2_cpp::Reader reader;
  reader.open(bagFolder);
  rosbag2_storage::StorageFilter filter;
  filter.topics = {ODOMETRY_TOPIC, CLOUD_TOPIC, LEADER_TOPIC};
  reader.set_filter(filter);

  rclcpp::Serialization<nav_msgs::msg::Odometry> odometrySerialization;
  rclcpp::Serialization<sensor_msgs::msg::PointCloud2> cloudSerialization;
  rclcpp::Serialization<follow_anywhere_interfaces::msg::PerceptionLeader> leaderSerialization;
  follow_anywhere_interfaces::msg::PerceptionLeader leader;
  double leaderArrival = -1.0;
  std::size_t leaderVisibleClouds = 0;
  std::size_t leaderMatchedClouds = 0;
  std::size_t leaderSwitches = 0;
  int leaderTrackId = -1;
  std::size_t coveredPoints = 0;
  std::size_t coveragePoints = 0;
  double objectClouds = 0.0;   // sum over clouds of published objects (for the drop rate)
  lidar_graph::PoseHistory poseHistory;
  double lastOdometrySeconds = -1.0;

  std::ofstream velocityCsv;
  if (!velocityCsvPath.empty()) {
    velocityCsv.open(velocityCsvPath);
    velocityCsv << "seconds,trackId,isChunk,isCoasting,mode,existence,x,y,range,vx,vy,speed,sigma,leader,"
      "cameraVx,cameraVy,cameraSigma\n";
  }
  std::ofstream csv;
  if (!csvPath.empty()) {
    csv.open(csvPath);
    csv << "seconds,cloudPoints,obstaclePoints,occupied,clusters,published,objects,walls,mapMs,totalMs\n";
  }

  Steadiness steadiness;
  std::vector<double> mapMilliseconds;
  std::vector<double> totalMilliseconds;
  std::size_t clouds = 0;
  std::size_t skipped = 0;
  std::size_t withoutOdometry = 0;
  double publishedSum = 0.0;
  double objectSum = 0.0;
  double wallSum = 0.0;
  double firstSeconds = -1.0;
  double lastSeconds = -1.0;

  while (reader.has_next()) {
    const auto bagMessage = reader.read_next();
    rclcpp::SerializedMessage serialized(*bagMessage->serialized_data);
    const double arrivalSeconds = 1e-9 * static_cast<double>(bagMessage->recv_timestamp);
    if (bagMessage->topic_name == LEADER_TOPIC) {
      leaderSerialization.deserialize_message(&serialized, &leader);
      leaderArrival = arrivalSeconds;
      continue;
    }
    if (bagMessage->topic_name == ODOMETRY_TOPIC) {
      nav_msgs::msg::Odometry odometry;
      odometrySerialization.deserialize_message(&serialized, &odometry);
      const double stampSeconds = lidar_graph::ConvertStampToSeconds(odometry.header.stamp);
      if (lastOdometrySeconds >= 0.0 && stampSeconds - lastOdometrySeconds > ODOMETRY_TIMEOUT) {
        poseHistory.Clear();
        pipeline.Reset();
      }
      lastOdometrySeconds = stampSeconds;
      const auto & position = odometry.pose.pose.position;
      poseHistory.Add(stampSeconds,
        lidar_graph::Pose2{position.x, position.y, lidar_graph::CalculateHeading(odometry.pose.pose.orientation)});
      continue;
    }
    sensor_msgs::msg::PointCloud2 cloud;
    cloudSerialization.deserialize_message(&serialized, &cloud);
    const double cloudSeconds = lidar_graph::ConvertStampToSeconds(cloud.header.stamp);
    const bool hasOdometry = lastOdometrySeconds >= 0.0 && cloudSeconds - lastOdometrySeconds <= ODOMETRY_TIMEOUT;
    const std::optional<lidar_graph::Pose2> robotPose =
      hasOdometry ? poseHistory.FindPose(cloudSeconds) : std::nullopt;
    const auto cloudPoints = lidar_graph::ReadCloudPoints(cloud);

    const auto start = std::chrono::steady_clock::now();
    const lidar_graph::PipelineResult result = pipeline.Process(cloudPoints, robotPose, cloudSeconds);
    const double totalMs = 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

    ++clouds;
    if (result.skipped) {
      ++skipped;
      continue;   // the node repeats its last output: no change for the steadiness either
    }
    withoutOdometry += robotPose ? 0 : 1;
    firstSeconds = firstSeconds < 0.0 ? cloudSeconds : firstSeconds;
    lastSeconds = cloudSeconds;
    steadiness.Add(result.steadyClusters);
    std::size_t objects = 0;
    for (const auto & cluster : result.steadyClusters) {
      objects += cluster.isChunk ? 0 : 1;
    }
    objectClouds += static_cast<double>(steadiness.previous.size());
    const auto [covered, inRange] = CountCovered(result.obstaclePointList, result.steadyClusters,
      pipelineParams.filter.rangeMin, pipelineParams.filter.rangeMax);
    coveredPoints += covered;
    coveragePoints += inRange;
    // The camera's leader: is a published cluster on it, and is it still the same track?
    int leaderTrackThisCloud = -1;
    const lidar_graph::Point2 leaderPoint{leader.closest_point.x, leader.closest_point.y};
    if (leaderArrival >= 0.0 && arrivalSeconds - leaderArrival <= LEADER_MAX_AGE &&
      leader.status == follow_anywhere_interfaces::msg::PerceptionLeader::VISIBLE &&
      lidar_graph::IsFinite(leaderPoint))
    {
      ++leaderVisibleClouds;
      double nearest = LEADER_GATE;
      int nearestTrack = -2;
      for (const auto & cluster : result.steadyClusters) {
        const double distance = lidar_graph::CalculateDistanceToCluster(cluster, leaderPoint);
        if (distance < nearest) {
          nearest = distance;
          nearestTrack = cluster.trackId;
        }
      }
      if (nearestTrack != -2) {
        ++leaderMatchedClouds;
        leaderSwitches += leaderTrackId >= 0 && nearestTrack != leaderTrackId ? 1 : 0;
        leaderTrackId = nearestTrack;
        leaderTrackThisCloud = nearestTrack;
      }
    }
    if (velocityCsv) {
      for (const auto & cluster : result.steadyClusters) {
        const bool isLeader = leaderTrackThisCloud >= 0 && cluster.trackId == leaderTrackThisCloud;
        velocityCsv << std::fixed << cloudSeconds << ',' << cluster.trackId << ',' << cluster.isChunk << ',' <<
          cluster.isCoasting << ',' << cluster.motionMode << ',' << cluster.existence << ',' <<
          cluster.centroid.x << ',' << cluster.centroid.y << ',' << lidar_graph::CalculateLength(cluster.centroid) <<
          ',' << cluster.velocity.x << ',' << cluster.velocity.y << ',' <<
          lidar_graph::CalculateLength(cluster.velocity) << ',' << cluster.velocitySigma << ',' << isLeader << ',';
        if (isLeader) {
          velocityCsv << leader.velocity.x << ',' << leader.velocity.y << ',' << leader.velocity_uncertainty;
        } else {
          velocityCsv << ",,";
        }
        velocityCsv << '\n';
      }
    }
    publishedSum += static_cast<double>(result.steadyClusters.size());
    objectSum += static_cast<double>(objects);
    wallSum += static_cast<double>(result.walls.size());
    mapMilliseconds.push_back(1e3 * result.mapSeconds);
    totalMilliseconds.push_back(totalMs);
    if (csv) {
      csv << std::fixed << cloudSeconds << ',' << result.cloudPoints << ',' << result.obstaclePoints << ',' <<
        result.occupied << ',' << result.clusters.size() << ',' << result.steadyClusters.size() << ',' << objects <<
        ',' << result.walls.size() << ',' << 1e3 * result.mapSeconds << ',' << totalMs << '\n';
    }
  }

  const double duration = std::max(1e-9, lastSeconds - firstSeconds);
  const auto processed = static_cast<double>(std::max<std::size_t>(1, mapMilliseconds.size()));
  std::printf("bag        %s\n", bagFolder.c_str());
  std::printf("clouds     %zu (%zu skipped, %zu without odometry) over %.1f s\n", clouds, skipped, withoutOdometry,
    duration);
  std::printf("new ids/s  %.2f\n", static_cast<double>(steadiness.newIds) / duration);
  std::printf("drops/s    %.2f\n", static_cast<double>(steadiness.drops) / duration);
  std::printf("returns/s  %.2f\n", static_cast<double>(steadiness.returns) / duration);
  std::printf("drop rate  %.4f per object per cloud\n", static_cast<double>(steadiness.drops) /
    std::max(1.0, objectClouds));
  std::printf("coverage   %.1f %%\n", 100.0 * static_cast<double>(coveredPoints) /
    static_cast<double>(std::max<std::size_t>(1, coveragePoints)));
  std::printf("leader     %.1f %% of %zu visible clouds on a cluster, %zu id switches\n",
    100.0 * static_cast<double>(leaderMatchedClouds) / static_cast<double>(std::max<std::size_t>(1, leaderVisibleClouds)),
    leaderVisibleClouds, leaderSwitches);
  std::printf("published  %.1f per cloud (%.1f objects, %.1f wall segments)\n", publishedSum / processed,
    objectSum / processed, wallSum / processed);
  std::printf("map ms     mean %.3f  p95 %.3f  max %.3f\n", CalculateMean(mapMilliseconds),
    CalculatePercentile(mapMilliseconds, 0.95), CalculatePercentile(mapMilliseconds, 1.0));
  std::printf("total ms   mean %.3f  p95 %.3f  max %.3f\n", CalculateMean(totalMilliseconds),
    CalculatePercentile(totalMilliseconds, 0.95), CalculatePercentile(totalMilliseconds, 1.0));
  std::printf("grid       %.1f KiB (constant)\n", static_cast<double>(pipeline.CalculateMapMemoryBytes()) / 1024.0);
  rclcpp::shutdown();
  return 0;
}
