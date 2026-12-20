// The lidar part of one cloud, from raw points to the published clusters. No ROS.
//
// Copied from lidar_graph (lidar_graph_node and its bag evaluator run the same steps); lidar_region_node reads the
// hit grid back (GetGrid) to build the free region (free_region.hpp):
//   cloud gate -> floor fit + filter -> RollingBitGrid (memory) -> ObjectGraph (objects, walls) -> clusters
// No tracking: every cluster is published as this cloud sees it, standing still (only perception gives velocities).
#pragma once

#include <cstddef>
#include <optional>
#include <vector>

#include "region_nav/cloud_filter.hpp"
#include "region_nav/cluster_tracker.hpp"
#include "region_nav/graph_clusters.hpp"
#include "region_nav/object_graph.hpp"
#include "region_nav/rolling_grid.hpp"
#include "region_nav/types.hpp"

namespace region_nav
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
  // The hit grid after the last accepted cloud (odom, window around the robot of that cloud).
  const RollingBitGrid & GetGrid() const {return grid;}

private:
  PipelineParams params;
  CloudGate cloudGate;
  GroundEstimator groundEstimator;
  RollingBitGrid grid;
  ObjectGraph graph;
  double lastSeconds = -1.0;
};

}  // namespace region_nav
