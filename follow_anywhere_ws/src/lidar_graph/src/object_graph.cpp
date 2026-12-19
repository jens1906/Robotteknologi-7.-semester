// Object graph. No ROS. See object_graph.hpp.
#include "lidar_graph/object_graph.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

namespace lidar_graph
{

namespace
{

constexpr int RANSAC_ITERATIONS = 48;
constexpr double MINIMUM_SAMPLE_DISTANCE = 0.2;
constexpr unsigned RANSAC_SEED = 1;

}  // namespace

ObjectGraph::ObjectGraph(GraphParams graphParams)
: params(graphParams)
{
  params.maxRuns = std::max(1, params.maxRuns);
  params.maxNodes = std::max(1, params.maxNodes);
  params.maxSegments = std::max(1, params.maxSegments);
  params.maxReach = std::max(1, params.maxReach);
  params.minLineCells = std::max(2, params.minLineCells);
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

bool ObjectGraph::AddRun(const Point2 & lineMean, const Point2 & direction, double startAlong, double endAlong,
  const Pose2 & robot)
{
  if (segmentCount >= segments.size()) {
    return false;
  }
  const double robotOffset = -(robot.x - lineMean.x) * direction.y + (robot.y - lineMean.y) * direction.x;
  const double robotSide = robotOffset > 0.0 ? 1.0 : -1.0;
  const bool canAbsorb = std::abs(robotOffset) > params.segmentTolerance;
  GraphSegment & segment = segments[segmentCount++];
  segment.start = {lineMean.x + startAlong * direction.x, lineMean.y + startAlong * direction.y};
  segment.end = {lineMean.x + endAlong * direction.x, lineMean.y + endAlong * direction.y};
  segment.firstFrontCell = frontCells.size();
  for (std::size_t cell = 0; cell < remainingCells.size(); ++cell) {
    if (remainingTaken[cell]) {
      continue;
    }
    const double offsetX = remainingCells[cell].x - lineMean.x;
    const double offsetY = remainingCells[cell].y - lineMean.y;
    const double along = offsetX * direction.x + offsetY * direction.y;
    const double sideOffset = robotSide * (-offsetX * direction.y + offsetY * direction.x);
    if (along < startAlong - 1e-9 || along > endAlong + 1e-9) {
      continue;
    }
    if (std::abs(sideOffset) <= params.segmentTolerance) {
      remainingTaken[cell] = 1;
      if (sideOffset > 0.0) {
        frontCells.push_back(remainingCells[cell]);
      }
    } else if (canAbsorb && sideOffset < 0.0 && along > startAlong + params.segmentTolerance &&
      along < endAlong - params.segmentTolerance)
    {
      remainingTaken[cell] = 1;
    }
  }
  segment.frontCellCount = frontCells.size() - segment.firstFrontCell;
  return true;
}

void ObjectGraph::FitWallLines(GraphNode & node, const Pose2 & robot)
{
  remainingCells.clear();
  for (std::size_t cell = node.firstCell; cell < node.firstCell + node.cellCount; ++cell) {
    remainingCells.push_back(cells[cell].position);
  }
  remainingTaken.assign(remainingCells.size(), 0);
  std::uniform_int_distribution<std::size_t> pickCell(0, remainingCells.size() - 1);
  for (int line = 0; line < params.maxWallLines; ++line) {
    const auto untaken = static_cast<int>(std::count(remainingTaken.begin(), remainingTaken.end(), 0));
    if (untaken < params.minLineCells) {
      break;
    }
    Point2 bestPoint;
    Point2 bestNormal;
    int bestInliers = 0;
    for (int iteration = 0; iteration < RANSAC_ITERATIONS; ++iteration) {
      const std::size_t first = pickCell(randomGenerator);
      const std::size_t second = pickCell(randomGenerator);
      if (remainingTaken[first] || remainingTaken[second]) {
        continue;
      }
      const double length = CalculateDistance(remainingCells[first], remainingCells[second]);
      if (length < MINIMUM_SAMPLE_DISTANCE) {
        continue;
      }
      const Point2 normal{-(remainingCells[second].y - remainingCells[first].y) / length,
        (remainingCells[second].x - remainingCells[first].x) / length};
      int inliers = 0;
      for (std::size_t cell = 0; cell < remainingCells.size(); ++cell) {
        const double offset = (remainingCells[cell].x - remainingCells[first].x) * normal.x +
          (remainingCells[cell].y - remainingCells[first].y) * normal.y;
        inliers += !remainingTaken[cell] && std::abs(offset) <= params.segmentTolerance ? 1 : 0;
      }
      if (inliers > bestInliers) {
        bestInliers = inliers;
        bestPoint = remainingCells[first];
        bestNormal = normal;
      }
    }
    if (bestInliers < params.minLineCells) {
      break;
    }
    double meanX = 0.0;
    double meanY = 0.0;
    double covarianceXX = 0.0;
    double covarianceXY = 0.0;
    double covarianceYY = 0.0;
    int count = 0;
    for (int pass = 0; pass < 2; ++pass) {
      for (std::size_t cell = 0; cell < remainingCells.size(); ++cell) {
        const double offset = (remainingCells[cell].x - bestPoint.x) * bestNormal.x +
          (remainingCells[cell].y - bestPoint.y) * bestNormal.y;
        if (remainingTaken[cell] || std::abs(offset) > params.segmentTolerance) {
          continue;
        }
        if (pass == 0) {
          meanX += remainingCells[cell].x;
          meanY += remainingCells[cell].y;
          ++count;
        } else {
          const double offsetX = remainingCells[cell].x - meanX;
          const double offsetY = remainingCells[cell].y - meanY;
          covarianceXX += offsetX * offsetX;
          covarianceXY += offsetX * offsetY;
          covarianceYY += offsetY * offsetY;
        }
      }
      if (pass == 0) {
        meanX /= count;
        meanY /= count;
      }
    }
    const double angle = 0.5 * std::atan2(2.0 * covarianceXY, covarianceXX - covarianceYY);
    Point2 direction{std::cos(angle), std::sin(angle)};
    if (direction.x < 0.0 || (direction.x == 0.0 && direction.y < 0.0)) {
      direction = {-direction.x, -direction.y};
    }
    const Point2 lineMean{meanX, meanY};
    inlierAlong.clear();
    for (std::size_t cell = 0; cell < remainingCells.size(); ++cell) {
      const double offsetX = remainingCells[cell].x - meanX;
      const double offsetY = remainingCells[cell].y - meanY;
      if (!remainingTaken[cell] && std::abs(-offsetX * direction.y + offsetY * direction.x) <= params.segmentTolerance) {
        inlierAlong.push_back(offsetX * direction.x + offsetY * direction.y);
      }
    }
    if (static_cast<int>(inlierAlong.size()) < params.minLineCells) {
      break;
    }
    std::sort(inlierAlong.begin(), inlierAlong.end());
    double runStart = inlierAlong.front();
    for (std::size_t index = 1; index <= inlierAlong.size(); ++index) {
      if (index == inlierAlong.size() || inlierAlong[index] - inlierAlong[index - 1] > params.maxFillGap) {
        if (!AddRun(lineMean, direction, runStart, inlierAlong[index - 1], robot)) {
          break;
        }
        if (index < inlierAlong.size()) {
          runStart = inlierAlong[index];
        }
      }
    }
  }
  node.firstLeftover = leftoverCells.size();
  for (std::size_t cell = 0; cell < remainingCells.size(); ++cell) {
    if (!remainingTaken[cell]) {
      leftoverCells.push_back(remainingCells[cell]);
    }
  }
  node.leftoverCount = leftoverCells.size() - node.firstLeftover;
}

void ObjectGraph::Build(RollingBitGrid & grid, const Pose2 & robot)
{
  segmentCount = 0;
  frontCells.clear();
  leftoverCells.clear();
  randomGenerator.seed(RANSAC_SEED);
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
    FitWallLines(current, robot);
  }
}

}  // namespace lidar_graph
