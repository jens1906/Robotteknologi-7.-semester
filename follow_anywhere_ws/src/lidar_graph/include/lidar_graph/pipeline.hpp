// The lidar part of one cloud, from raw points to the published clusters. No ROS.
//
// Shared by lidar_graph_node and the offline bag evaluator (tools/bag_eval.cpp), so both run exactly the same
// steps:
//   cloud gate -> floor fit + filter -> RollingBitGrid (memory) -> ObjectGraph (objects, walls) -> clusters
// No tracking: every cluster is published as this cloud sees it, standing still (only perception gives velocities).
#pragma once

#include <cstddef>
#include <optional>
#include <vector>

#include "lidar_graph/cloud_filter.hpp"
#include "lidar_graph/cluster_tracker.hpp"
#include "lidar_graph/graph_clusters.hpp"
#include "lidar_graph/object_graph.hpp"
#include "lidar_graph/rolling_grid.hpp"
#include "lidar_graph/types.hpp"

namespace lidar_graph
{

struct PipelineParams
{
  FilterParams filter;
  CloudGateParams gate;
  RollingGridParams grid;
  GraphParams graph;
  TrackerParams tracker;
};

// Result of one cloud.
struct PipelineResult
{
  bool skipped = false;                 // the cloud gate rejected the cloud: repeat the last output
  GroundPlane floorPlane;
  std::size_t cloudPoints = 0;
  std::size_t obstaclePoints = 0;
  std::vector<Point2> obstaclePointList;   // this cloud's obstacle points, base_link (for evaluation)
  std::size_t occupied = 0;             // alive grid cells
  std::vector<Cluster> clusters;        // this cloud's clusters
  std::vector<Cluster> steadyClusters;  // what to publish (the same clusters), base_link
  std::vector<WallLine> walls;          // wall segments, base_link
  double mapSeconds = 0.0;              // wall-clock time of the grid + graph step
};

class ObstaclePipeline
{
public:
  explicit ObstaclePipeline(PipelineParams pipelineParams);

  // One cloud (base_link points, Go2 clock time cloudSeconds); robotPose = odom pose at the cloud's time, if any.
  PipelineResult Process(const std::vector<Point3> & cloudPoints, const std::optional<Pose2> & robotPose,
    double cloudSeconds);

  // Restart everything that depends on odometry (called when odometry comes back after a gap).
  void Reset();

  double CalculateTypicalCount() const {return cloudGate.CalculateTypicalCount();}
  std::size_t CalculateMapMemoryBytes() const {return grid.CalculateMemoryBytes();}

private:
  PipelineParams params;
  CloudGate cloudGate;
  GroundEstimator groundEstimator;
  RollingBitGrid grid;
  ObjectGraph graph;
  double lastSeconds = -1.0;
};

}  // namespace lidar_graph
