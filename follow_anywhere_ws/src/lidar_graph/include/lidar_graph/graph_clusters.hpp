// Object graph -> the Cluster list the tracker, the fusion and the scan already use. No ROS.
//
// - An object node (not a wall) becomes one Cluster: its points are the node's cell positions.
// - A wall node stays one object inside the graph (its segments), but navigation only gets a closest point and a
//   line-of-sight point per obstacle, so for the output it is cut into pieces on the graph's chunkSize grid in odom:
//   each piece is a Cluster with isChunk set and chunkKey its odom chunk cell, so the tracker follows it by that
//   key while the robot moves. A straight piece also gets its line (wallStart, wallEnd): the direction comes from
//   the whole fitted segment, the ends from the piece's own cells, so a door between two pieces stays open.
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
