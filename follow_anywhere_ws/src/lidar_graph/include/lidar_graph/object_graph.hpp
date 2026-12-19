// Object graph: alive grid cells -> objects and wall segments. No ROS.
//
// The graph
// Nodes are the alive cells of the RollingBitGrid; two cells are joined by an edge when they are at most `reach`
// cells apart in both directions (Chebyshev distance). The reach grows with range, as the lidar gets sparser:
// reach = floor(max(linkDistance, range * linkAngle) / cellSize), at least 1 (= the 8 neighbours) and at most
// maxReach: the L1 gets sparser far away and a gap of one empty cell there is still the same object.
//
// Reduction, in three passes, each on fixed-size arrays (no allocation per cloud):
// 1. Runs: each bitmap row is cut into runs of consecutive alive cells (found 64 cells at a time with countr_zero
//    on the u64 row words). The graph is built on runs instead of cells: far fewer elements.
// 2. Components: union-find over the runs (a run joins the runs of the rows above within reach that overlap it,
//    and the run before it in its row when the gap is within reach). Each connected component is contracted into
//    one node holding mergeable statistics (cell count, sums of x, y, xx, xy, yy, nearest cell).
// 3. Wall or object, with hysteresis leaning to object: a node becomes a wall only when its radius passes
//    wallEnterRadius, and a node that was a wall in the last cloud (most of its cells carry the grid's wall mark)
//    stays one down to wallExitRadius. Between the two it keeps what it was, so a node near the size limit does
//    not flip between one tracked object and a set of wall pieces every cloud (each flip is a new track).
//    A wall is reduced to line segments by recursive split-and-fit: a line
//    is fitted (principal axis of the moments); when the farthest cell is more than segmentTolerance off it, the
//    cells are split at that cell's position along the line and both halves are fitted again (maxSplitDepth).
//    A straight wall becomes one segment, a corner two, a room's corner set a polyline.
// Nodes smaller than minObjectCells (falling linearly to minObjectCellsFar at farRange) are dropped as noise,
// unless one of their cells was hit by at least steadyCellHits of the last clouds: a thin static obstacle (a pole,
// a chair leg) fits in one cell but keeps being hit there, while a speckle or a moving foot does not.
//
// In the pipeline: RollingBitGrid -> ObjectGraph::Build -> ConvertGraphToClusters (graph_clusters.hpp) -> tracker.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "lidar_graph/rolling_grid.hpp"
#include "lidar_graph/types.hpp"

namespace lidar_graph
{

// Settings of the graph (same names in the yaml, except chunkSize = wallChunk).
struct GraphParams
{
  double linkDistance = 0.15;      // m, cells this close are one object ...
  double linkAngle = 0.04;         // rad, ... or closer than range * this
  int maxReach = 3;                // cells, cap of the reach
  int minObjectCells = 2;          // smaller nodes are noise (near) ...
  int minObjectCellsFar = 1;       // ... falling linearly to this at farRange
  int steadyCellHits = 0;          // a smaller node is kept when a cell of it has this many hits (0 = off)
  double farRange = 6.0;
  double wallEnterRadius = 1.2;    // m, a node larger than this becomes a wall (reduced to segments) ...
  double wallExitRadius = 0.6;     // m, ... and stays one until it is smaller than this
  double segmentTolerance = 0.12;  // m, farthest cell off the fitted line before a segment is split
  int maxSplitDepth = 5;           // at most 2^depth segments per wall
  double chunkSize = 0.5;          // m, walls are published in pieces on this odom grid (graph_clusters.hpp)
  int maxRuns = 8192;              // fixed capacities (constant memory)
  int maxNodes = 1024;
  int maxSegments = 512;
};

// One alive cell of a node: its odom position (sub-cell mean) and window cell.
struct GraphCell
{
  Point2 position;
  std::int32_t row = 0;
  std::int32_t column = 0;
};

// A contracted component.
struct GraphNode
{
  std::size_t firstCell = 0;       // cells [firstCell, firstCell + cellCount) of ObjectGraph::GetCells()
  std::size_t cellCount = 0;
  Point2 centroid;                 // odom
  double radius = 0.0;             // largest cell distance from the centroid
  double nearestRange = 0.0;       // m, nearest cell from the robot
  bool isWall = false;             // reduced to segments
  bool wasWall = false;            // most of its cells were wall cells in the last cloud
};

// A wall segment: the fitted line from start to end (odom).
struct GraphSegment
{
  Point2 start;
  Point2 end;
  std::size_t firstCell = 0;       // the cells it was fitted to: [firstCell, endCell) of ObjectGraph::GetCells()
  std::size_t endCell = 0;
};

class ObjectGraph
{
public:
  explicit ObjectGraph(GraphParams graphParams = {});

  // Builds the graph of the grid's alive cells, seen from `robot` (odom), and reduces it. Writes the grid's wall
  // marks for the next cloud.
  void Build(RollingBitGrid & grid, const Pose2 & robot);

  const std::vector<GraphCell> & GetCells() const {return cells;}
  // Valid nodes and segments (the vectors keep their capacity; only the first Count entries are valid).
  std::size_t GetNodeCount() const {return nodeCount;}
  const GraphNode & GetNode(std::size_t index) const {return nodes[index];}
  std::size_t GetSegmentCount() const {return segmentCount;}
  const GraphSegment & GetSegment(std::size_t index) const {return segments[index];}
  double GetChunkSize() const {return params.chunkSize;}
  double GetSegmentTolerance() const {return params.segmentTolerance;}

private:
  struct Run
  {
    std::int32_t row = 0;
    std::int32_t firstColumn = 0;
    std::int32_t lastColumn = 0;
    std::int32_t reach = 1;
  };

  int CalculateReach(double range, double cellSize) const;
  void ExtractRuns(const RollingBitGrid & grid, const Pose2 & robot);
  std::size_t FindRoot(std::size_t run);
  void Join(std::size_t firstRun, std::size_t secondRun);
  void LinkRuns();
  void ContractComponents(RollingBitGrid & grid, const Pose2 & robot);
  void SplitAndFit(std::size_t firstCell, std::size_t endCell, int depth);
  void AddSegment(const Point2 & start, const Point2 & end, std::size_t firstCell, std::size_t endCell);

  GraphParams params;
  // Fixed-capacity work arrays, sized in the constructor.
  std::vector<Run> runs;
  std::vector<std::uint32_t> parent;          // union-find over runs
  std::vector<std::int32_t> rowFirstRun;      // runs of window row r: [rowFirstRun[r], rowFirstRun[r + 1])
  std::vector<std::int32_t> componentOfRun;   // node index per root run (-1 = none yet / dropped)
  std::vector<GraphCell> cells;
  std::vector<GraphNode> nodes;
  std::vector<GraphSegment> segments;
  std::size_t runCount = 0;
  std::size_t nodeCount = 0;
  std::size_t segmentCount = 0;
};

}  // namespace lidar_graph
