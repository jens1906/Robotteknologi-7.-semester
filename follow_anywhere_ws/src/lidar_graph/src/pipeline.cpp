// One cloud through the lidar steps. No ROS. See pipeline.hpp.
#include "lidar_graph/pipeline.hpp"

#include <chrono>
#include <utility>

namespace lidar_graph
{

namespace
{

// The grid's view zone and the tracker's range are the filter's (no separate parameters).
PipelineParams CompleteParams(PipelineParams pipelineParams)
{
  pipelineParams.grid.rangeMin = pipelineParams.filter.rangeMin;
  pipelineParams.grid.rangeMax = pipelineParams.filter.rangeMax;
  pipelineParams.grid.bodyMin = pipelineParams.filter.bodyMin;
  pipelineParams.grid.bodyMax = pipelineParams.filter.bodyMax;
  pipelineParams.graph.farRange = pipelineParams.filter.rangeMax;
  pipelineParams.tracker.rangeMin = pipelineParams.filter.rangeMin;
  pipelineParams.tracker.rangeMax = pipelineParams.filter.rangeMax;
  return pipelineParams;
}

}  // namespace

ObstaclePipeline::ObstaclePipeline(PipelineParams pipelineParams)
: params(CompleteParams(pipelineParams)),
  cloudGate(params.gate),
  grid(params.grid),
  graph(params.graph),
  tracker(params.tracker)
{
}

void ObstaclePipeline::Reset()
{
  grid.Clear();
  tracker.Reset();
  cloudGate.Reset();
  lastSeconds = -1.0;
}

PipelineResult ObstaclePipeline::Process(const std::vector<Point3> & cloudPoints,
  const std::optional<Pose2> & robotPose, double cloudSeconds)
{
  PipelineResult result;
  result.cloudPoints = cloudPoints.size();
  const Pose2 robot = robotPose.value_or(Pose2{});

  // Nearly empty cloud (dropped data): skipped, the caller repeats its last output.
  if (robotPose && !cloudGate.Accept(cloudPoints.size())) {
    result.skipped = true;
    return result;
  }

  // Floor plane, obstacle points (base_link), moved to odom.
  result.floorPlane = groundEstimator.Update(cloudPoints, params.filter);
  std::vector<Point2> obstaclePoints = FilterCloud(cloudPoints, params.filter, result.floorPlane);
  result.obstaclePoints = obstaclePoints.size();
  std::vector<Point2> odomPoints;
  odomPoints.reserve(obstaclePoints.size());
  for (const auto & point : obstaclePoints) {
    odomPoints.push_back(robot.ConvertToOdom(point));
  }

  // Memory and objects. Time going backwards (a looped bag) means the memory belongs to another timeline; without
  // odometry the grid holds only this cloud.
  const auto mapStart = std::chrono::steady_clock::now();
  if (cloudSeconds < lastSeconds) {
    grid.Clear();
  }
  lastSeconds = cloudSeconds;
  grid.Update(odomPoints, robot, !robotPose);
  graph.Build(grid, robot);
  result.occupied = grid.CountAlive();
  std::vector<Cluster> clusters = ConvertGraphToClusters(graph, robot);
  result.walls = ConvertSegmentsToBase(graph, robot);
  result.mapSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - mapStart).count();

  // Tracks, and what is steady enough to publish.
  tracker.Update(clusters, robot, robotPose.has_value(), cloudSeconds);
  result.steadyClusters = tracker.FindPublishable(clusters, robot, cloudSeconds);
  result.clusters = std::move(clusters);
  result.obstaclePointList = std::move(obstaclePoints);
  return result;
}

}  // namespace lidar_graph
