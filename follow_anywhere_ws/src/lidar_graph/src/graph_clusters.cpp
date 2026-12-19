// Object graph -> clusters. No ROS. See graph_clusters.hpp.
#include "lidar_graph/graph_clusters.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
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

// A wall cell on its way into a piece.
struct WallCell
{
  std::int64_t chunkKey = 0;
  Point2 position;             // odom
  std::size_t segment = 0;     // index of the segment it was fitted to
};

// Fills the piece's line from the segment most of its cells [first, last) belong to. Left NaN when that segment is
// too short to trust its direction, or when a cell is off its line (a corner).
void FitPieceLine(Cluster & piece, const WallCell * first, const WallCell * last, const ObjectGraph & graph,
  const Pose2 & robot)
{
  std::size_t bestSegment = graph.GetSegmentCount();
  std::ptrdiff_t bestCount = 0;
  for (const WallCell * cell = first; cell != last; ++cell) {
    const auto count = std::count_if(first, last,
        [&](const WallCell & other) {return other.segment == cell->segment;});
    if (count > bestCount) {
      bestCount = count;
      bestSegment = cell->segment;
    }
  }
  if (last - first < 2 || bestSegment >= graph.GetSegmentCount()) {
    return;
  }
  const GraphSegment & segment = graph.GetSegment(bestSegment);
  const double length = CalculateDistance(segment.start, segment.end);
  if (length < 2.0 * graph.GetChunkSize()) {
    return;
  }
  const Point2 direction{(segment.end.x - segment.start.x) / length, (segment.end.y - segment.start.y) / length};
  // Normal towards the robot.
  Point2 normal{-direction.y, direction.x};
  if ((robot.x - segment.start.x) * normal.x + (robot.y - segment.start.y) * normal.y < 0.0) {
    normal = {-normal.x, -normal.y};
  }
  double minimumAlong = std::numeric_limits<double>::infinity();
  double maximumAlong = -std::numeric_limits<double>::infinity();
  double nearestOff = -std::numeric_limits<double>::infinity();
  for (const WallCell * cell = first; cell != last; ++cell) {
    const double offsetX = cell->position.x - segment.start.x;
    const double offsetY = cell->position.y - segment.start.y;
    const double along = offsetX * direction.x + offsetY * direction.y;
    const double off = offsetX * normal.x + offsetY * normal.y;
    if (std::abs(off) > graph.GetSegmentTolerance()) {
      return;
    }
    minimumAlong = std::min(minimumAlong, along);
    maximumAlong = std::max(maximumAlong, along);
    nearestOff = std::max(nearestOff, off);
  }
  auto MakePoint = [&](double along) {
      return robot.ConvertToBase({segment.start.x + along * direction.x + nearestOff * normal.x,
               segment.start.y + along * direction.y + nearestOff * normal.y});
    };
  piece.wallStart = MakePoint(minimumAlong);
  piece.wallEnd = MakePoint(maximumAlong);
}

}  // namespace

std::vector<Cluster> ConvertGraphToClusters(const ObjectGraph & graph, const Pose2 & robot)
{
  const double chunkSize = graph.GetChunkSize();
  std::vector<Cluster> clusters;
  const auto & cells = graph.GetCells();
  std::vector<WallCell> wallCells;   // of one wall
  std::vector<std::size_t> segmentOfCell(cells.size(), graph.GetSegmentCount());
  for (std::size_t segment = 0; segment < graph.GetSegmentCount(); ++segment) {
    for (std::size_t cell = graph.GetSegment(segment).firstCell; cell < graph.GetSegment(segment).endCell; ++cell) {
      segmentOfCell[cell] = segment;
    }
  }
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
      wallCells.push_back({MakeChunkKey(cells[cell].position, chunkSize), cells[cell].position, segmentOfCell[cell]});
    }
    std::sort(wallCells.begin(), wallCells.end(),
      [](const auto & first, const auto & second) {return first.chunkKey < second.chunkKey;});
    for (std::size_t start = 0; start < wallCells.size(); ) {
      std::size_t end = start;
      Cluster piece;
      while (end < wallCells.size() && wallCells[end].chunkKey == wallCells[start].chunkKey) {
        piece.points.push_back(robot.ConvertToBase(wallCells[end].position));
        ++end;
      }
      piece.isChunk = true;
      piece.chunkKey = wallCells[start].chunkKey;
      FinalizeCluster(piece);
      FitPieceLine(piece, wallCells.data() + start, wallCells.data() + end, graph, robot);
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
