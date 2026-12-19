// Object graph -> the Cluster list the tracker, the fusion and the scan already use. No ROS.
//
// - An object node (not a wall) becomes one Cluster: its points are the node's cell positions.
// - A wall node stays one object inside the graph (its lines), but navigation only gets a closest point and a
//   line-of-sight point per obstacle, so for the output each line is cut into chunkSize pieces along it, on a grid
//   anchored in odom (piece borders do not move while the wall grows). A piece is the line itself plus the wall
//   cells in front of it; the wall's leftover cells are cut on the chunkSize grid in odom. Every piece is a Cluster
//   with isChunk set. A line piece also gets its line (wallStart, wallEnd): the piece's two ends on the fitted line,
//   moved towards the robot until every cell of the piece is on or behind it. Leftover pieces get no line.
// Clusters come out in base_link of `robot`.
#pragma once

#include <vector>

#include "lidar_graph/object_graph.hpp"
#include "lidar_graph/types.hpp"

namespace lidar_graph
{

std::vector<Cluster> ConvertGraphToClusters(const ObjectGraph & graph, const Pose2 & robot);

// A wall segment in base_link (for the RViz markers).
struct WallLine
{
  Point2 start;
  Point2 end;
};
std::vector<WallLine> ConvertSegmentsToBase(const ObjectGraph & graph, const Pose2 & robot);

}  // namespace lidar_graph
