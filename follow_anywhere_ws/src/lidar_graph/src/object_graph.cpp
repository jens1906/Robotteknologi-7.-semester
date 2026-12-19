// Object graph. No ROS. See object_graph.hpp.
#include "lidar_graph/object_graph.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

namespace lidar_graph
{

ObjectGraph::ObjectGraph(GraphParams graphParams)
: params(graphParams)
{
  params.maxRuns = std::max(1, params.maxRuns);
  params.maxNodes = std::max(1, params.maxNodes);
  params.maxSegments = std::max(1, params.maxSegments);
  params.maxReach = std::max(1, params.maxReach);
  runs.resize(static_cast<std::size_t>(params.maxRuns));
  parent.resize(static_cast<std::size_t>(params.maxRuns));
  componentOfRun.resize(static_cast<std::size_t>(params.maxRuns));
  nodes.resize(static_cast<std::size_t>(params.maxNodes));
  segments.resize(static_cast<std::size_t>(params.maxSegments));
}

// Edges reach this many cells: the link distance at this range in whole cells (1 = the 8 neighbours).
int ObjectGraph::CalculateReach(double range, double cellSize) const
{
  const double linkLength = std::max(params.linkDistance, range * params.linkAngle);
  const int reach = static_cast<int>(std::floor(linkLength / cellSize + 1e-6));
  return std::clamp(reach, 1, params.maxReach);
}

// Pass 1: runs of alive cells per row. countr_zero / countr_one find where a run starts and ends 64 cells at a
// time, so empty space costs nothing.
void ObjectGraph::ExtractRuns(const RollingBitGrid & grid, const Pose2 & robot)
{
  const int size = grid.GetSize();
  const double cellSize = grid.GetCellSize();
  rowFirstRun.assign(static_cast<std::size_t>(size) + 1, 0);
  runCount = 0;
  for (int row = 0; row < size; ++row) {
    rowFirstRun[static_cast<std::size_t>(row)] = static_cast<std::int32_t>(runCount);
    const std::uint64_t * aliveRow = grid.GetAliveRow(row);
    int column = 0;
    while (column < size) {
      const int word = column / 64;
      const std::uint64_t bits = aliveRow[word] >> (column % 64);
      if (bits == 0) {
        column = (word + 1) * 64;
        continue;
      }
      const int start = column + std::countr_zero(bits);
      // Extend the run over word borders: count ones until the first zero.
      int end = start;
      while (end < size) {
        const int endBit = end % 64;
        const int ones = std::countr_one(aliveRow[end / 64] >> endBit);
        end += std::min(ones, 64 - endBit);
        if (ones < 64 - endBit) {
          break;
        }
      }
      if (runCount >= runs.size()) {   // over capacity: the rest of the row is dropped
        break;
      }
      // Reach from the range of the run's middle cell.
      const double middleX = (static_cast<double>(grid.GetOriginX()) + 0.5 * (start + end)) * cellSize - robot.x;
      const double middleY = (static_cast<double>(grid.GetOriginY()) + row + 0.5) * cellSize - robot.y;
      Run & run = runs[runCount++];
      run.row = row;
      run.firstColumn = start;
      run.lastColumn = end - 1;
      run.reach = CalculateReach(std::hypot(middleX, middleY), cellSize);
      column = end;
    }
  }
  rowFirstRun[static_cast<std::size_t>(size)] = static_cast<std::int32_t>(runCount);
}

std::size_t ObjectGraph::FindRoot(std::size_t run)
{
  while (parent[run] != run) {
    parent[run] = parent[parent[run]];   // path halving
    run = parent[run];
  }
  return run;
}

void ObjectGraph::Join(std::size_t firstRun, std::size_t secondRun)
{
  const std::size_t firstRoot = FindRoot(firstRun);
  const std::size_t secondRoot = FindRoot(secondRun);
  if (firstRoot != secondRoot) {
    // The smaller index becomes the root, so components are numbered in row order (repeatable).
    parent[std::max(firstRoot, secondRoot)] = static_cast<std::uint32_t>(std::min(firstRoot, secondRoot));
  }
}

// Pass 2a: edges. A run joins every run in the maxReach rows above and in its own row whose
// column interval, widened by the larger reach of the two, overlaps its own, when the row distance is within that
// reach too.
void ObjectGraph::LinkRuns()
{
  for (std::size_t run = 0; run < runCount; ++run) {
    parent[run] = static_cast<std::uint32_t>(run);
  }
  for (std::size_t run = 0; run < runCount; ++run) {
    const Run & current = runs[run];
    const int firstRow = std::max(0, current.row - params.maxReach);
    for (int row = firstRow; row <= current.row; ++row) {
      const auto firstOther = static_cast<std::size_t>(rowFirstRun[static_cast<std::size_t>(row)]);
      const std::size_t endOther = row == current.row ? run :
        static_cast<std::size_t>(rowFirstRun[static_cast<std::size_t>(row) + 1]);
      for (std::size_t other = firstOther; other < endOther; ++other) {
        const Run & candidate = runs[other];
        const int reach = std::max(current.reach, candidate.reach);
        if (current.row - row > reach) {
          continue;
        }
        if (candidate.lastColumn + reach >= current.firstColumn && current.lastColumn + reach >= candidate.firstColumn) {
          Join(run, other);
        }
      }
    }
  }
}

// Pass 2b: every component becomes one node; its cells are stored together (counting sort by component).
void ObjectGraph::ContractComponents(RollingBitGrid & grid, const Pose2 & robot)
{
  const std::size_t cellCapacity = static_cast<std::size_t>(grid.GetSize()) * static_cast<std::size_t>(grid.GetSize());
  if (cells.size() < cellCapacity) {   // once, on the first Build
    cells.resize(cellCapacity);
  }
  // Number the components (roots in run order) and count their cells.
  std::size_t usedNodes = 0;
  for (std::size_t run = 0; run < runCount; ++run) {
    componentOfRun[run] = -1;
  }
  for (std::size_t run = 0; run < runCount; ++run) {
    const std::size_t root = FindRoot(run);
    if (componentOfRun[root] == -1) {
      if (usedNodes < nodes.size()) {
        nodes[usedNodes] = GraphNode{};
        componentOfRun[root] = static_cast<std::int32_t>(usedNodes++);
      } else {
        componentOfRun[root] = -2;   // over capacity: dropped
      }
    }
    const std::int32_t node = componentOfRun[root];
    if (node >= 0) {
      nodes[static_cast<std::size_t>(node)].cellCount +=
        static_cast<std::size_t>(runs[run].lastColumn - runs[run].firstColumn + 1);
    }
  }
  // Cell ranges per node, then the cells themselves (cellCount counts up again while filling).
  std::size_t nextCell = 0;
  for (std::size_t node = 0; node < usedNodes; ++node) {
    nodes[node].firstCell = nextCell;
    nextCell += nodes[node].cellCount;
    nodes[node].cellCount = 0;
  }
  for (std::size_t run = 0; run < runCount; ++run) {
    const std::int32_t node = componentOfRun[FindRoot(run)];
    if (node < 0) {
      continue;
    }
    GraphNode & target = nodes[static_cast<std::size_t>(node)];
    for (int column = runs[run].firstColumn; column <= runs[run].lastColumn; ++column) {
      GraphCell & cell = cells[target.firstCell + target.cellCount++];
      cell.position = grid.GetCellPoint(runs[run].row, column);
      cell.row = runs[run].row;
      cell.column = column;
    }
  }
  // Statistics per node and the size filter; valid nodes are moved to the front.
  nodeCount = 0;
  for (std::size_t node = 0; node < usedNodes; ++node) {
    GraphNode current = nodes[node];
    double sumX = 0.0;
    double sumY = 0.0;
    double nearestRange = std::numeric_limits<double>::infinity();
    std::size_t wallCells = 0;
    int mostHits = 0;
    for (std::size_t cell = current.firstCell; cell < current.firstCell + current.cellCount; ++cell) {
      sumX += cells[cell].position.x;
      sumY += cells[cell].position.y;
      nearestRange = std::min(nearestRange,
        std::hypot(cells[cell].position.x - robot.x, cells[cell].position.y - robot.y));
      wallCells += grid.GetWallMark(cells[cell].row, cells[cell].column) ? 1 : 0;
      mostHits = std::max(mostHits, grid.GetHitCount(cells[cell].row, cells[cell].column));
    }
    const auto count = static_cast<double>(current.cellCount);
    current.centroid = {sumX / count, sumY / count};
    current.radius = 0.0;
    for (std::size_t cell = current.firstCell; cell < current.firstCell + current.cellCount; ++cell) {
      current.radius = std::max(current.radius, CalculateDistance(cells[cell].position, current.centroid));
    }
    current.nearestRange = nearestRange;
    current.wasWall = 2 * wallCells > current.cellCount;
    // Noise filter: minObjectCells near, falling linearly to minObjectCellsFar at farRange.
    const double fraction = params.farRange > 0.0 ? std::clamp(nearestRange / params.farRange, 0.0, 1.0) : 1.0;
    const double minimumCells = params.minObjectCells + fraction * (params.minObjectCellsFar - params.minObjectCells);
    const bool steady = params.steadyCellHits > 0 && mostHits >= params.steadyCellHits;
    if (!steady && count + 1e-9 < std::max(1.0, std::round(minimumCells))) {
      continue;
    }
    nodes[nodeCount++] = current;
  }
}

void ObjectGraph::AddSegment(const Point2 & start, const Point2 & end, std::size_t firstCell, std::size_t endCell)
{
  if (segmentCount < segments.size()) {   // over capacity: dropped
    segments[segmentCount++] = GraphSegment{start, end, firstCell, endCell};
  }
}

// Pass 3: fits a line to cells [firstCell, endCell); splits at the farthest cell when it is too far off.
void ObjectGraph::SplitAndFit(std::size_t firstCell, std::size_t endCell, int depth)
{
  const std::size_t count = endCell - firstCell;
  if (count == 0) {
    return;
  }
  // Principal axis from the moments (relative to the mean, for precision).
  double meanX = 0.0;
  double meanY = 0.0;
  for (std::size_t cell = firstCell; cell < endCell; ++cell) {
    meanX += cells[cell].position.x;
    meanY += cells[cell].position.y;
  }
  meanX /= static_cast<double>(count);
  meanY /= static_cast<double>(count);
  double covarianceXX = 0.0;
  double covarianceXY = 0.0;
  double covarianceYY = 0.0;
  for (std::size_t cell = firstCell; cell < endCell; ++cell) {
    const double offsetX = cells[cell].position.x - meanX;
    const double offsetY = cells[cell].position.y - meanY;
    covarianceXX += offsetX * offsetX;
    covarianceXY += offsetX * offsetY;
    covarianceYY += offsetY * offsetY;
  }
  const double angle = 0.5 * std::atan2(2.0 * covarianceXY, covarianceXX - covarianceYY);
  const double directionX = std::cos(angle);
  const double directionY = std::sin(angle);
  double minimumAlong = std::numeric_limits<double>::infinity();
  double maximumAlong = -std::numeric_limits<double>::infinity();
  double farthestOff = 0.0;
  double farthestAlong = 0.0;
  for (std::size_t cell = firstCell; cell < endCell; ++cell) {
    const double offsetX = cells[cell].position.x - meanX;
    const double offsetY = cells[cell].position.y - meanY;
    const double along = offsetX * directionX + offsetY * directionY;
    const double off = std::abs(-offsetX * directionY + offsetY * directionX);
    minimumAlong = std::min(minimumAlong, along);
    maximumAlong = std::max(maximumAlong, along);
    if (off > farthestOff) {
      farthestOff = off;
      farthestAlong = along;
    }
  }
  const Point2 lineStart{meanX + minimumAlong * directionX, meanY + minimumAlong * directionY};
  const Point2 lineEnd{meanX + maximumAlong * directionX, meanY + maximumAlong * directionY};
  const bool straightEnough = farthestOff <= params.segmentTolerance;
  if (straightEnough || depth >= params.maxSplitDepth || count < 4) {
    AddSegment(lineStart, lineEnd, firstCell, endCell);
    return;
  }
  // Split at the farthest cell's position along the line; if that leaves a side with fewer than 2 cells (the
  // farthest cell is at an end), split in the middle instead.
  auto partitionAt = [&](double splitAlong) {
      return static_cast<std::size_t>(std::partition(cells.begin() + static_cast<std::ptrdiff_t>(firstCell),
               cells.begin() + static_cast<std::ptrdiff_t>(endCell), [&](const GraphCell & cell) {
                 return (cell.position.x - meanX) * directionX + (cell.position.y - meanY) * directionY < splitAlong;
               }) - cells.begin());
    };
  std::size_t middle = partitionAt(farthestAlong);
  if (middle - firstCell < 2 || endCell - middle < 2) {
    middle = partitionAt(0.5 * (minimumAlong + maximumAlong));
  }
  if (middle == firstCell || middle == endCell) {
    // Cannot split (all cells at one position along the line): keep as one segment.
    AddSegment(lineStart, lineEnd, firstCell, endCell);
    return;
  }
  SplitAndFit(firstCell, middle, depth + 1);
  SplitAndFit(middle, endCell, depth + 1);
}

void ObjectGraph::Build(RollingBitGrid & grid, const Pose2 & robot)
{
  segmentCount = 0;
  ExtractRuns(grid, robot);
  LinkRuns();
  ContractComponents(grid, robot);
  for (std::size_t node = 0; node < nodeCount; ++node) {
    GraphNode & current = nodes[node];
    // Hysteresis leaning to object: enter at wallEnterRadius, leave below wallExitRadius.
    current.isWall = current.radius > params.wallEnterRadius ||
      (current.wasWall && current.radius >= params.wallExitRadius);
    for (std::size_t cell = current.firstCell; cell < current.firstCell + current.cellCount; ++cell) {
      grid.SetWallMark(cells[cell].row, cells[cell].column, current.isWall);
    }
    if (!current.isWall) {
      continue;
    }
    SplitAndFit(current.firstCell, current.firstCell + current.cellCount, 0);
  }
}

}  // namespace lidar_graph
