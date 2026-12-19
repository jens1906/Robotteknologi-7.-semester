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
    const auto & leftoverCells = graph.GetLeftoverCells();
    for (std::size_t cell = node.firstLeftover; cell < node.firstLeftover + node.leftoverCount; ++cell) {
      wallCells.emplace_back(MakeChunkKey(leftoverCells[cell], chunkSize), leftoverCells[cell]);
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
  const auto & frontCells = graph.GetFrontCells();
  const Point2 robotPosition{robot.x, robot.y};
  for (std::size_t segmentIndex = 0; segmentIndex < graph.GetSegmentCount(); ++segmentIndex) {
    const GraphSegment & segment = graph.GetSegment(segmentIndex);
    const double length = CalculateDistance(segment.start, segment.end);
    const Point2 direction = length > 1e-9 ?
      Point2{(segment.end.x - segment.start.x) / length, (segment.end.y - segment.start.y) / length} : Point2{1.0, 0.0};
    auto Along = [&](const Point2 & point) {return point.x * direction.x + point.y * direction.y;};
    const double startAlong = Along(segment.start);
    const double endAlong = startAlong + length;
    auto PointAt = [&](double along) {
        return Point2{segment.start.x + (along - startAlong) * direction.x,
          segment.start.y + (along - startAlong) * direction.y};
      };
    const auto firstPiece = static_cast<std::int64_t>(std::floor(startAlong / chunkSize));
    const auto lastPiece = std::max(firstPiece, static_cast<std::int64_t>(std::floor((endAlong - 1e-9) / chunkSize)));
    Point2 normal{-direction.y, direction.x};
    if ((robot.x - segment.start.x) * normal.x + (robot.y - segment.start.y) * normal.y < 0.0) {
      normal = {-normal.x, -normal.y};
    }
    for (std::int64_t pieceIndex = firstPiece; pieceIndex <= lastPiece; ++pieceIndex) {
      const double from = std::max(startAlong, static_cast<double>(pieceIndex) * chunkSize);
      const double to = std::min(endAlong, static_cast<double>(pieceIndex + 1) * chunkSize);
      Cluster piece;
      piece.points.push_back(robot.ConvertToBase(PointAt(from)));
      piece.points.push_back(robot.ConvertToBase(PointAt(to)));
      piece.points.push_back(robot.ConvertToBase(PointAt(std::clamp(Along(robotPosition), from, to))));
      double frontOffset = 0.0;
      for (std::size_t cell = segment.firstFrontCell; cell < segment.firstFrontCell + segment.frontCellCount; ++cell) {
        const double cellAlong = Along(frontCells[cell]);
        if (cellAlong >= from - 1e-9 && cellAlong <= to + 1e-9) {
          piece.points.push_back(robot.ConvertToBase(frontCells[cell]));
          frontOffset = std::max(frontOffset, (frontCells[cell].x - segment.start.x) * normal.x +
            (frontCells[cell].y - segment.start.y) * normal.y);
        }
      }
      piece.isChunk = true;
      piece.chunkKey = MakeChunkKey(PointAt(0.5 * (from + to)), chunkSize);
      FinalizeCluster(piece);
      if (to - from > 1e-6) {
        const Point2 fromPoint = PointAt(from);
        const Point2 toPoint = PointAt(to);
        piece.wallStart = robot.ConvertToBase({fromPoint.x + frontOffset * normal.x, fromPoint.y + frontOffset * normal.y});
        piece.wallEnd = robot.ConvertToBase({toPoint.x + frontOffset * normal.x, toPoint.y + frontOffset * normal.y});
      }
      clusters.push_back(std::move(piece));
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
