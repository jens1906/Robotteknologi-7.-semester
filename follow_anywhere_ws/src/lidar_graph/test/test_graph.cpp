// Tests of the graph mode: rolling bit grid, object graph, adapter to clusters, pipeline.
#include <gtest/gtest.h>

#include <cmath>
#include <set>
#include <vector>

#include "lidar_graph/graph_clusters.hpp"
#include "lidar_graph/object_graph.hpp"
#include "lidar_graph/pipeline.hpp"
#include "lidar_graph/rolling_grid.hpp"

using namespace lidar_graph;

namespace
{

// Centre of the 0.1 m cell with index (column, row).
Point2 CellCentre(int column, int row) {return {0.1 * column + 0.05, 0.1 * row + 0.05};}

// Feeds `clouds` clouds with the same odom points.
void Feed(RollingBitGrid & grid, const std::vector<Point2> & points, const Pose2 & robot, int clouds)
{
  for (int cloud = 0; cloud < clouds; ++cloud) {
    grid.Update(points, robot);
  }
}

// Is the cell holding `point` alive (window coordinates from the grid's origin)?
bool IsAlive(const RollingBitGrid & grid, const Point2 & point)
{
  const auto column = static_cast<int>(std::floor(point.x / grid.GetCellSize()) - grid.GetOriginX());
  const auto row = static_cast<int>(std::floor(point.y / grid.GetCellSize()) - grid.GetOriginY());
  if (column < 0 || row < 0 || column >= grid.GetSize() || row >= grid.GetSize()) {
    return false;
  }
  return (grid.GetAliveRow(row)[column / 64] >> (column % 64)) & 1u;
}

// A straight line of cell centres from (column, row), `count` cells in direction (stepColumn, stepRow).
std::vector<Point2> CellLine(int column, int row, int stepColumn, int stepRow, int count)
{
  std::vector<Point2> points;
  for (int index = 0; index < count; ++index) {
    points.push_back(CellCentre(column + index * stepColumn, row + index * stepRow));
  }
  return points;
}

// The wall radii the graph tests are written for (the defaults lean further to object).
GraphParams WallTestParams()
{
  GraphParams params;
  params.wallEnterRadius = 0.9;
  params.wallExitRadius = 0.6;
  return params;
}

std::vector<Point2> Join(std::vector<Point2> first, const std::vector<Point2> & second)
{
  first.insert(first.end(), second.begin(), second.end());
  return first;
}

}  // namespace

// ===== Hit pattern rule ============================================================================================

TEST(IsCellAlive, DenseHitsClearAfterMinHold)
{
  RollingGridParams params;   // minHold 5, holdFactor 3, minCellHits 2
  const HitBits threeInARow = 0b111;
  EXPECT_TRUE(IsCellAlive(threeInARow, params));
  EXPECT_TRUE(IsCellAlive(threeInARow << 4, params));    // 4 misses
  EXPECT_FALSE(IsCellAlive(threeInARow << 5, params));   // 5 misses: gone
}

TEST(IsCellAlive, SparseHitsAreHeldLonger)
{
  RollingGridParams params;
  const HitBits everyThird = 0b1001001001;   // spacing 3 -> held 3 * 3 = 9 clouds
  EXPECT_TRUE(IsCellAlive(everyThird << 8, params));
  EXPECT_FALSE(IsCellAlive(everyThird << 9, params));
  // Still capped by maxHold.
  params.maxHold = 7;
  EXPECT_FALSE(IsCellAlive(everyThird << 8, params));
}

TEST(IsCellAlive, SingleHitIsSpeckle)
{
  RollingGridParams params;
  EXPECT_FALSE(IsCellAlive(0b1, params));
  params.minCellHits = 1;
  EXPECT_TRUE(IsCellAlive(0b1, params));
  EXPECT_FALSE(IsCellAlive(0, params));
}

// ===== Rolling grid ================================================================================================

TEST(RollingBitGrid, HitsThenMissesClear)
{
  RollingBitGrid grid;
  const Point2 point = CellCentre(20, 3);
  Feed(grid, {point}, Pose2{}, 3);
  EXPECT_TRUE(IsAlive(grid, point));
  Feed(grid, {}, Pose2{}, 4);
  EXPECT_TRUE(IsAlive(grid, point));
  Feed(grid, {}, Pose2{}, 1);
  EXPECT_FALSE(IsAlive(grid, point));
}

TEST(RollingBitGrid, OdomPointStaysWhileRobotMovesAndTurns)
{
  RollingBitGrid grid;
  const Point2 point{4.02, 1.03};
  for (int step = 0; step <= 30; ++step) {
    const Pose2 robot{0.1 * step, -0.05 * step, 0.1 * step};
    grid.Update({point}, robot);
    if (step >= 1) {
      EXPECT_TRUE(IsAlive(grid, point)) << "step " << step;
    }
  }
  const auto column = static_cast<int>(std::floor(point.x / 0.1) - grid.GetOriginX());
  const auto row = static_cast<int>(std::floor(point.y / 0.1) - grid.GetOriginY());
  const Point2 cellPoint = grid.GetCellPoint(row, column);
  EXPECT_NEAR(cellPoint.x, point.x, 1e-3);   // sub-cell mean (1/256 cell), not the cell centre
  EXPECT_NEAR(cellPoint.y, point.y, 1e-3);
}

TEST(RollingBitGrid, CellsComingIntoTheWindowAreCleared)
{
  RollingBitGrid grid;   // 12.8 m window
  const Point2 point{3.0, 0.0};
  Feed(grid, {point}, Pose2{}, 3);
  // Drive far enough that the cell's slot is reused by a cell on the other side, then come back.
  Feed(grid, {}, Pose2{-9.0, 0.0, 0.0}, 1);
  Feed(grid, {}, Pose2{}, 1);
  EXPECT_FALSE(IsAlive(grid, point));
  EXPECT_EQ(grid.CountAlive(), 0u);
}

TEST(RollingBitGrid, CellsOutOfViewAreNotAged)
{
  RollingGridParams params;
  params.rangeMax = 3.0;
  RollingBitGrid grid(params);
  const Point2 point = CellCentre(20, 0);   // 2 m ahead
  Feed(grid, {point}, Pose2{}, 3);
  Feed(grid, {}, Pose2{-2.0, 0.0, 0.0}, 10);   // 4 m away: beyond range, not seen, not aged
  EXPECT_FALSE(IsAlive(grid, point));          // out of view is never alive ...
  Feed(grid, {}, Pose2{}, 1);
  EXPECT_TRUE(IsAlive(grid, point));           // ... but the history is still there (1 miss)
}

TEST(RollingBitGrid, CellsOutOfViewTooLongAreForgotten)
{
  RollingGridParams params;
  params.rangeMax = 3.0;
  params.maxUnseenClouds = 5;
  RollingBitGrid grid(params);
  const Point2 point = CellCentre(20, 0);
  Feed(grid, {point}, Pose2{}, 3);
  Feed(grid, {}, Pose2{-2.0, 0.0, 0.0}, 6);
  Feed(grid, {}, Pose2{}, 1);
  EXPECT_FALSE(IsAlive(grid, point));
}

TEST(RollingBitGrid, CellsInBlindZoneStayAlive)
{
  const Point2 point = CellCentre(20, 0);
  RollingBitGrid grid;
  Feed(grid, {point}, Pose2{}, 3);
  Feed(grid, {}, Pose2{2.05, -0.25, 0.0}, 20);   // 0.3 m beside the robot: blind, an aged cell would be gone after 5
  EXPECT_TRUE(IsAlive(grid, point));
  Feed(grid, {}, Pose2{2.05, -0.25, 0.0}, 56);   // 76 clouds out of view > maxUnseenClouds 75
  EXPECT_FALSE(IsAlive(grid, point));
}

TEST(RollingBitGrid, CellsInBodyBoxAreNeverAlive)
{
  const Point2 point = CellCentre(20, 0);
  RollingBitGrid grid;
  Feed(grid, {point}, Pose2{}, 3);
  Feed(grid, {}, Pose2{2.0, 0.0, 0.0}, 1);
  EXPECT_FALSE(IsAlive(grid, point));
}

TEST(RollingBitGrid, MemoryIsConstant)
{
  RollingBitGrid grid;
  const std::size_t before = grid.CalculateMemoryBytes();
  for (int step = 0; step < 50; ++step) {
    grid.Update(CellLine(10, -10, 0, 1, 20), Pose2{0.3 * step, 0.0, 0.0});
  }
  EXPECT_EQ(grid.CalculateMemoryBytes(), before);
  EXPECT_LT(before, 400u * 1024u);
}

// ===== Object graph ================================================================================================

TEST(ObjectGraph, SeparateBlobsAreSeparateNodes)
{
  RollingBitGrid grid;
  ObjectGraph graph(WallTestParams());
  const auto points = Join(Join(CellLine(15, 0, 0, 1, 3), CellLine(16, 0, 0, 1, 3)), CellLine(22, 0, 0, 1, 3));
  Feed(grid, points, Pose2{}, 3);
  graph.Build(grid, Pose2{});
  EXPECT_EQ(graph.GetNodeCount(), 2u);
  EXPECT_EQ(graph.GetSegmentCount(), 0u);
}

TEST(ObjectGraph, OneEmptyCellIsBridgedOnlyFarAway)
{
  RollingBitGrid grid;
  ObjectGraph graph(WallTestParams());
  // Near (1.5 m, link 0.15 m = reach 1): two 2-cell pieces with one empty column between -> 2 nodes.
  const auto near = Join(CellLine(15, 0, 0, 1, 2), CellLine(17, 0, 0, 1, 2));
  // Far (5 m, link 5 * 0.04 = 0.2 m = reach 2): the same shape -> 1 node.
  const auto far = Join(CellLine(50, 20, 0, 1, 2), CellLine(52, 20, 0, 1, 2));
  Feed(grid, Join(near, far), Pose2{}, 3);
  graph.Build(grid, Pose2{});
  ASSERT_EQ(graph.GetNodeCount(), 3u);
  std::size_t nearNodes = 0;
  for (std::size_t node = 0; node < graph.GetNodeCount(); ++node) {
    nearNodes += graph.GetNode(node).centroid.x < 3.0 ? 1 : 0;
  }
  EXPECT_EQ(nearNodes, 2u);
}

TEST(ObjectGraph, SingleCellsNearAreNoise)
{
  RollingBitGrid grid;
  ObjectGraph graph(WallTestParams());
  Feed(grid, {CellCentre(15, 0), CellCentre(15, 10)}, Pose2{}, 3);
  graph.Build(grid, Pose2{});
  EXPECT_EQ(graph.GetNodeCount(), 0u);
}

// A thin pole near the robot: one cell, hit only every 3rd cloud, but steadily. Kept once it has steadyCellHits.
TEST(ObjectGraph, SteadySingleCellNearIsKept)
{
  RollingBitGrid grid;
  GraphParams params = WallTestParams();
  params.steadyCellHits = 4;
  ObjectGraph graph(params);
  const std::vector<Point2> pole{CellCentre(15, 0)};
  auto feedSparse = [&](int hits) {
      for (int hit = 0; hit < hits; ++hit) {
        grid.Update(pole, Pose2{});
        grid.Update({}, Pose2{});
        grid.Update({}, Pose2{});
      }
      grid.Update(pole, Pose2{});
    };
  feedSparse(2);   // 3 hits: still noise
  graph.Build(grid, Pose2{});
  EXPECT_EQ(graph.GetNodeCount(), 0u);
  feedSparse(0);   // 4th hit
  graph.Build(grid, Pose2{});
  ASSERT_EQ(graph.GetNodeCount(), 1u);
  EXPECT_EQ(graph.GetNode(0).cellCount, 1u);
}

// Wall/object hysteresis: a 1.5 m line (radius 0.75, between wallExitRadius 0.6 and wallEnterRadius 0.9 of
// WallTestParams).
TEST(ObjectGraph, MediumNodeStartsAsObject)
{
  RollingBitGrid grid;
  ObjectGraph graph(WallTestParams());
  Feed(grid, CellLine(25, -7, 0, 1, 16), Pose2{}, 3);
  graph.Build(grid, Pose2{});
  ASSERT_EQ(graph.GetNodeCount(), 1u);
  EXPECT_FALSE(graph.GetNode(0).isWall);
}

TEST(ObjectGraph, WallStaysWallWhileItShrinksToTheExitRadius)
{
  RollingBitGrid grid;
  ObjectGraph graph(WallTestParams());
  Feed(grid, CellLine(25, -10, 0, 1, 21), Pose2{}, 3);   // 2 m: radius 1.0 -> wall
  graph.Build(grid, Pose2{});
  ASSERT_EQ(graph.GetNodeCount(), 1u);
  ASSERT_TRUE(graph.GetNode(0).isWall);
  // Only the middle 1.5 m keeps being hit: radius 0.75, still a wall (was one).
  const auto middle = CellLine(25, -7, 0, 1, 16);
  for (int cloud = 0; cloud < 8; ++cloud) {
    grid.Update(middle, Pose2{});
    graph.Build(grid, Pose2{});
  }
  ASSERT_EQ(graph.GetNodeCount(), 1u);
  EXPECT_NEAR(graph.GetNode(0).radius, 0.75, 0.05);
  EXPECT_TRUE(graph.GetNode(0).isWall);
  // Down to 1 m (radius 0.5 < wallExitRadius): an object again.
  const auto shorter = CellLine(25, -5, 0, 1, 11);
  for (int cloud = 0; cloud < 8; ++cloud) {
    grid.Update(shorter, Pose2{});
    graph.Build(grid, Pose2{});
  }
  ASSERT_EQ(graph.GetNodeCount(), 1u);
  EXPECT_FALSE(graph.GetNode(0).isWall);
}

TEST(ObjectGraph, StraightWallIsOneSegment)
{
  RollingBitGrid grid;
  ObjectGraph graph(WallTestParams());
  Feed(grid, CellLine(25, -12, 0, 1, 25), Pose2{}, 3);   // 2.5 m long at x = 2.5 m
  graph.Build(grid, Pose2{});
  ASSERT_EQ(graph.GetNodeCount(), 1u);
  EXPECT_TRUE(graph.GetNode(0).isWall);
  ASSERT_EQ(graph.GetSegmentCount(), 1u);
  const GraphSegment & segment = graph.GetSegment(0);
  EXPECT_NEAR(CalculateDistance(segment.start, segment.end), 2.4, 0.05);
  EXPECT_NEAR(segment.start.x, 2.55, 0.02);
}

TEST(ObjectGraph, CornerIsTwoSegments)
{
  RollingBitGrid grid;
  ObjectGraph graph(WallTestParams());
  const auto corner = Join(CellLine(20, 0, 0, 1, 20), CellLine(21, 19, 1, 0, 19));   // up 2 m, then right 2 m
  Feed(grid, corner, Pose2{}, 3);
  graph.Build(grid, Pose2{});
  ASSERT_EQ(graph.GetNodeCount(), 1u);
  EXPECT_EQ(graph.GetSegmentCount(), 2u);
  for (std::size_t index = 0; index < graph.GetSegmentCount(); ++index) {
    EXPECT_GT(CalculateDistance(graph.GetSegment(index).start, graph.GetSegment(index).end), 1.5);
  }
}

TEST(ObjectGraph, NarrowRecessIsClosedByTheWallLine)
{
  RollingBitGrid grid;
  ObjectGraph graph(WallTestParams());
  const auto wall = Join(CellLine(20, -15, 0, 1, 13), CellLine(20, 2, 0, 1, 13));
  const auto recess = Join(Join(CellLine(21, -3, 1, 0, 7), CellLine(21, 2, 1, 0, 7)), CellLine(28, -2, 0, 1, 4));
  Feed(grid, Join(wall, recess), Pose2{}, 3);
  graph.Build(grid, Pose2{});
  ASSERT_EQ(graph.GetNodeCount(), 1u);
  EXPECT_EQ(graph.GetSegmentCount(), 1u);
  bool closedInFront = false;
  for (const auto & cluster : ConvertGraphToClusters(graph, Pose2{})) {
    for (const auto & point : cluster.points) {
      EXPECT_LT(point.x, 2.15);
    }
    closedInFront = closedInFront || CalculateDistance(cluster.closest, Point2{2.05, 0.0}) < 0.05;
  }
  EXPECT_TRUE(closedInFront);
}

TEST(ObjectGraph, DoorwayStaysOpen)
{
  RollingBitGrid grid;
  ObjectGraph graph(WallTestParams());
  const auto wall = Join(CellLine(20, -15, 0, 1, 11), CellLine(20, 5, 0, 1, 10));
  const auto backRoom = Join(Join(CellLine(21, -5, 1, 0, 3), CellLine(21, 5, 1, 0, 3)), CellLine(24, -5, 0, 1, 11));
  Feed(grid, Join(wall, backRoom), Pose2{}, 3);
  graph.Build(grid, Pose2{});
  ASSERT_EQ(graph.GetNodeCount(), 1u);
  bool backRoomVisible = false;
  for (const auto & cluster : ConvertGraphToClusters(graph, Pose2{})) {
    for (const auto & point : cluster.points) {
      EXPECT_FALSE(point.x < 2.2 && std::abs(point.y) < 0.3);
      backRoomVisible = backRoomVisible || (point.x > 2.3 && std::abs(point.y) < 0.3);
    }
  }
  EXPECT_TRUE(backRoomVisible);
}

TEST(ObjectGraph, CabinetInFrontOfTheWallKeepsItsFront)
{
  RollingBitGrid grid;
  ObjectGraph graph(WallTestParams());
  const auto cabinet = Join(Join(CellLine(17, -1, 0, 1, 3), CellLine(18, -1, 0, 1, 3)), CellLine(19, -1, 0, 1, 3));
  Feed(grid, Join(CellLine(20, -15, 0, 1, 30), cabinet), Pose2{}, 3);
  graph.Build(grid, Pose2{});
  ASSERT_EQ(graph.GetNodeCount(), 1u);
  double nearestFront = 10.0;
  for (const auto & cluster : ConvertGraphToClusters(graph, Pose2{})) {
    if (std::abs(cluster.closest.y) < 0.2) {
      nearestFront = std::min(nearestFront, cluster.closest.x);
    }
  }
  EXPECT_LT(nearestFront, 1.8);
}

// ===== Adapter =====================================================================================================

TEST(GraphClusters, StraightWallPiecesAreAtMostOneChunkLong)
{
  RollingBitGrid grid;
  ObjectGraph graph(WallTestParams());
  Feed(grid, CellLine(20, -15, 1, 1, 30), Pose2{}, 3);
  graph.Build(grid, Pose2{});
  const auto clusters = ConvertGraphToClusters(graph, Pose2{});
  EXPECT_GE(clusters.size(), 13u);
  for (const auto & cluster : clusters) {
    EXPECT_TRUE(cluster.isChunk);
    for (const auto & first : cluster.points) {
      for (const auto & second : cluster.points) {
        EXPECT_LE(CalculateDistance(first, second), 0.3 + 1e-6);
      }
    }
  }
}

TEST(GraphClusters, WallPiecesKeepTheirKeysWhileTheRobotMoves)
{
  RollingBitGrid grid;
  ObjectGraph graph(WallTestParams());
  const auto wall = CellLine(20, -10, 0, 1, 20);
  std::set<std::int64_t> firstKeys;
  for (int step = 0; step < 8; ++step) {
    const Pose2 robot{0.0, 0.05 * step, 0.02 * step};
    grid.Update(wall, robot);
    graph.Build(grid, robot);
    const auto clusters = ConvertGraphToClusters(graph, robot);
    std::set<std::int64_t> keys;
    for (const auto & cluster : clusters) {
      EXPECT_TRUE(cluster.isChunk);
      keys.insert(cluster.chunkKey);
    }
    if (step == 2) {
      firstKeys = keys;
      EXPECT_GE(keys.size(), 4u);
    } else if (step > 2) {
      EXPECT_EQ(keys, firstKeys);
    }
  }
}

TEST(GraphClusters, StraightWallPiecesCarryTheirLine)
{
  RollingBitGrid grid;
  ObjectGraph graph(WallTestParams());
  const Pose2 robot{0.0, 0.0, 0.3};
  Feed(grid, CellLine(-10, 10, 1, 0, 25), robot, 3);   // along odom x at y = 1.05 m
  graph.Build(grid, robot);
  const auto clusters = ConvertGraphToClusters(graph, robot);
  ASSERT_GE(clusters.size(), 5u);
  for (const auto & cluster : clusters) {
    ASSERT_TRUE(IsFinite(cluster.wallStart));
    const Point2 start = robot.ConvertToOdom(cluster.wallStart);
    const Point2 end = robot.ConvertToOdom(cluster.wallEnd);
    EXPECT_NEAR(start.y, 1.05, 0.01);
    EXPECT_NEAR(end.y, 1.05, 0.01);
    // The piece's own extent, not the whole wall's.
    EXPECT_LE(CalculateDistance(start, end), 0.45);
  }
}

TEST(GraphClusters, CornerPiecesStayBehindTheirLines)
{
  RollingBitGrid grid;
  ObjectGraph graph(WallTestParams());
  Feed(grid, Join(CellLine(22, -3, 0, 1, 21), CellLine(23, 17, 1, 0, 19)), Pose2{}, 3);
  graph.Build(grid, Pose2{});
  int withLine = 0;
  for (const auto & cluster : ConvertGraphToClusters(graph, Pose2{})) {
    if (!IsFinite(cluster.wallStart)) {
      continue;
    }
    ++withLine;
    const Point2 direction{cluster.wallEnd.x - cluster.wallStart.x, cluster.wallEnd.y - cluster.wallStart.y};
    Point2 normal{-direction.y, direction.x};
    if (-cluster.wallStart.x * normal.x - cluster.wallStart.y * normal.y < 0.0) {
      normal = {-normal.x, -normal.y};
    }
    for (const auto & point : cluster.points) {
      EXPECT_LE((point.x - cluster.wallStart.x) * normal.x + (point.y - cluster.wallStart.y) * normal.y, 1e-6);
    }
  }
  EXPECT_GE(withLine, 10);
}

TEST(GraphClusters, CoastingWallPieceKeepsItsLine)
{
  RollingBitGrid grid;
  ObjectGraph graph(WallTestParams());
  ClusterTracker tracker;
  const auto wall = CellLine(-10, 10, 1, 0, 25);
  for (int cloud = 0; cloud < 8; ++cloud) {
    grid.Update(wall, Pose2{});
    graph.Build(grid, Pose2{});
    auto clusters = ConvertGraphToClusters(graph, Pose2{});
    tracker.Update(clusters, Pose2{}, true, 0.066 * cloud);
  }
  const Pose2 moved{0.2, 0.0, 0.1};
  std::vector<Cluster> nothing;
  tracker.Update(nothing, moved, true, 0.066 * 8);
  const auto coasting = tracker.FindPublishable(nothing, moved, 0.066 * 8);
  ASSERT_FALSE(coasting.empty());
  for (const auto & cluster : coasting) {
    EXPECT_TRUE(cluster.isCoasting);
    ASSERT_TRUE(IsFinite(cluster.wallStart));
    EXPECT_NEAR(moved.ConvertToOdom(cluster.wallStart).y, 1.05, 0.01);
  }
}

TEST(GraphClusters, ObjectsComeOutInBaseLink)
{
  RollingBitGrid grid;
  ObjectGraph graph(WallTestParams());
  const Pose2 robot{1.0, 1.0, M_PI / 2};
  Feed(grid, Join(CellLine(10, 30, 0, 1, 2), CellLine(11, 30, 0, 1, 2)), robot, 3);   // ~2 m ahead of the robot
  graph.Build(grid, robot);
  const auto clusters = ConvertGraphToClusters(graph, robot);
  ASSERT_EQ(clusters.size(), 1u);
  EXPECT_FALSE(clusters[0].isChunk);
  EXPECT_NEAR(clusters[0].centroid.x, 2.1, 0.06);
  EXPECT_NEAR(clusters[0].centroid.y, -0.1, 0.06);
}

// ===== Pipeline ====================================================================================================

TEST(ObstaclePipeline, PoleBecomesSteadyCluster)
{
  PipelineParams params;
  ObstaclePipeline pipeline(params);
  std::vector<Point3> cloud;
  for (double x = -3.0; x <= 3.0; x += 0.1) {
    for (double y = -3.0; y <= 3.0; y += 0.1) {
      cloud.push_back({x, y, -0.38});
    }
  }
  for (double z = -0.2; z <= 0.8; z += 0.1) {
    for (double angle = -1.0; angle <= 1.0; angle += 0.25) {
      cloud.push_back({2.0 - 0.1 * std::cos(angle), 0.1 * std::sin(angle), z});
    }
  }
  PipelineResult result;
  for (int cloudIndex = 0; cloudIndex < 6; ++cloudIndex) {
    result = pipeline.Process(cloud, Pose2{}, 0.066 * cloudIndex);
  }
  ASSERT_FALSE(result.skipped);
  ASSERT_EQ(result.steadyClusters.size(), 1u);
  EXPECT_NEAR(result.steadyClusters[0].centroid.x, 1.92, 0.08);
  EXPECT_NEAR(result.steadyClusters[0].centroid.y, 0.0, 0.08);
  EXPECT_EQ(result.steadyClusters[0].velocity.x, 0.0);
  EXPECT_EQ(result.steadyClusters[0].velocity.y, 0.0);
}
