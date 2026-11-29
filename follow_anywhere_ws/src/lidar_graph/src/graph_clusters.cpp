// Object graph -> clusters. No ROS. See graph_clusters.hpp.
#include "lidar_graph/graph_clusters.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>

namespace lidar_graph
{

namespace
{

// Chunk key: odom chunk cell x index in the upper 32 bits, y in the lower 32.
std::int64_t MakeChunkKey(const Point2 & odomPoint, double chunkSize)
{
  const auto chunkX = static_cast<std::int64_t>(std::floor(odomPoint.x / chunkSize));
  const auto chunkY = static_cast<std::int64_t>(std::floor(odomPoint.y / chunkSize));
  return (chunkX << 32) ^ (chunkY & 0xffffffffLL);
}

}  // namespace

std::vector<Cluster> ConvertGraphToClusters(const ObjectGraph & graph, const Pose2 & robot)
{
  const double chunkSize = graph.GetChunkSize();
  std::vector<Cluster> clusters;
  const auto & cells = graph.GetCells();
  std::vector<std::pair<std::int64_t, Point2>> wallCells;   // (chunk key, odom point) of one wall
  for (std::size_t nodeIndex = 0; nodeIndex < graph.GetNodeCount(); ++nodeIndex) {
    const GraphNode & node = graph.GetNode(nodeIndex);
    if (!node.isWall) {
      Cluster cluster;
      cluster.points.reserve(node.cellCount);
      for (std::size_t cell = node.firstCell; cell < node.firstCell + node.cellCount; ++cell) {
        cluster.points.push_back(robot.ConvertToBase(cells[cell].position));
      }
      FinalizeCluster(cluster);
      clusters.push_back(std::move(cluster));
      continue;
    }
    // Wall: its cells sorted by chunk cell, one piece per chunk cell.
    wallCells.clear();
    for (std::size_t cell = node.firstCell; cell < node.firstCell + node.cellCount; ++cell) {
      wallCells.emplace_back(MakeChunkKey(cells[cell].position, chunkSize), cells[cell].position);
    }
    std::sort(wallCells.begin(), wallCells.end(),
      [](const auto & first, const auto & second) {return first.first < second.first;});
    for (std::size_t start = 0; start < wallCells.size(); ) {
      std::size_t end = start;
      Cluster piece;
      while (end < wallCells.size() && wallCells[end].first == wallCells[start].first) {
        piece.points.push_back(robot.ConvertToBase(wallCells[end].second));
        ++end;
      }
      piece.isChunk = true;
      piece.chunkKey = wallCells[start].first;
      FinalizeCluster(piece);
      clusters.push_back(std::move(piece));
      start = end;
    }
  }
  return clusters;
}

std::vector<WallLine> ConvertSegmentsToBase(const ObjectGraph & graph, const Pose2 & robot)
{
  std::vector<WallLine> lines;
  lines.reserve(graph.GetSegmentCount());
  for (std::size_t segmentIndex = 0; segmentIndex < graph.GetSegmentCount(); ++segmentIndex) {
    const GraphSegment & segment = graph.GetSegment(segmentIndex);
    lines.push_back({robot.ConvertToBase(segment.start), robot.ConvertToBase(segment.end)});
  }
  return lines;
}

}  // namespace lidar_graph
