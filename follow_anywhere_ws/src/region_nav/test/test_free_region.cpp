// Tests of the free region (free_region.hpp): ellipse fit, clipping, rectangle + IRIS on synthetic hit grids.
#include <gtest/gtest.h>

#include <cmath>
#include <optional>
#include <vector>

#include "region_nav/free_region.hpp"
#include "region_nav/rolling_grid.hpp"

using namespace region_nav;

namespace
{

RollingGridParams MakeGridParams()
{
  RollingGridParams params;
  params.minCellHits = 1;   // one cloud makes a cell alive
  return params;
}

// A grid that has seen `points` (odom) from `robot` in a few clouds.
RollingBitGrid MakeGrid(const std::vector<Point2> & points, const Pose2 & robot)
{
  RollingBitGrid grid(MakeGridParams());
  for (int cloud = 0; cloud < 3; ++cloud) {
    grid.Update(points, robot);
  }
  return grid;
}

void AddSegment(std::vector<Point2> & points, Point2 start, Point2 end, double step = 0.05)
{
  const double length = std::hypot(end.x - start.x, end.y - start.y);
  const int count = std::max(1, static_cast<int>(std::ceil(length / step)));
  for (int index = 0; index <= count; ++index) {
    const double fraction = static_cast<double>(index) / count;
    points.push_back({start.x + fraction * (end.x - start.x), start.y + fraction * (end.y - start.y)});
  }
}

double MinimumValue(const std::vector<RegionLine> & lines, const Point2 & point)
{
  double value = std::numeric_limits<double>::infinity();
  for (const auto & line : lines) {
    value = std::min(value, line.Evaluate(point));
  }
  return value;
}

// Every obstacle point lies outside the region (within half a cell: the lines go through cell corners), the robot
// inside, and there are at most maxLines lines.
void ExpectSafe(const FreeRegionResult & region, const std::vector<Point2> & obstacles, const Pose2 & robot,
  const FreeRegionParams & params)
{
  ASSERT_TRUE(region.valid);
  EXPECT_LE(static_cast<int>(region.lines.size()), params.maxLines);
  EXPECT_GT(MinimumValue(region.lines, {robot.x, robot.y}), 0.0);
  for (const auto & point : obstacles) {
    const double distanceFromRobot = std::hypot(point.x - robot.x, point.y - robot.y);
    if (distanceFromRobot > params.windowHalfSize - 0.2) {
      continue;   // outside the window
    }
    EXPECT_LE(MinimumValue(region.lines, point), 0.75 * params.cellSize)
      << "obstacle point " << point.x << ", " << point.y << " is inside the region";
  }
}

}  // namespace

TEST(FitInscribedEllipse, UnitSquareGivesCircle)
{
  const std::vector<RegionLine> square{{{1.0, 0.0}, 0.0}, {{-1.0, 0.0}, -1.0}, {{0.0, 1.0}, 0.0}, {{0.0, -1.0}, -1.0}};
  RegionEllipse start{0.1, 0.0, 0.1, {0.3, 0.6}};
  RegionEllipse result;
  ASSERT_TRUE(FitInscribedEllipse(square, start, result));
  EXPECT_NEAR(result.c11, 0.5, 1e-3);
  EXPECT_NEAR(result.c22, 0.5, 1e-3);
  EXPECT_NEAR(result.c12, 0.0, 1e-3);
  EXPECT_NEAR(result.centre.x, 0.5, 1e-3);
  EXPECT_NEAR(result.centre.y, 0.5, 1e-3);
}

TEST(FitInscribedEllipse, TriangleMatchesSteinerInellipse)
{
  // The max-area ellipse of a triangle is its Steiner inellipse: area pi / (3 sqrt 3) * triangle area.
  // Triangle (0,0), (2,0), (0,2): area 2.
  const double side = 1.0 / std::sqrt(2.0);
  const std::vector<RegionLine> triangle{{{1.0, 0.0}, 0.0}, {{0.0, 1.0}, 0.0}, {{-side, -side}, -2.0 * side}};
  RegionEllipse result;
  ASSERT_TRUE(FitInscribedEllipse(triangle, RegionEllipse{0.1, 0.0, 0.1, {0.5, 0.5}}, result));
  EXPECT_NEAR(result.CalculateArea(), M_PI / (3.0 * std::sqrt(3.0)) * 2.0, 1e-3);
  EXPECT_NEAR(result.centre.x, 2.0 / 3.0, 1e-3);
  EXPECT_NEAR(result.centre.y, 2.0 / 3.0, 1e-3);
}

TEST(FitInscribedEllipse, RejectsStartOutside)
{
  const std::vector<RegionLine> square{{{1.0, 0.0}, 0.0}, {{-1.0, 0.0}, -1.0}, {{0.0, 1.0}, 0.0}, {{0.0, -1.0}, -1.0}};
  RegionEllipse result;
  EXPECT_FALSE(FitInscribedEllipse(square, RegionEllipse{0.6, 0.0, 0.1, {0.5, 0.5}}, result));
}

TEST(ClipPolygon, HalvesSquare)
{
  const std::vector<Point2> square{{0.0, 0.0}, {2.0, 0.0}, {2.0, 2.0}, {0.0, 2.0}};
  const auto clipped = ClipPolygon(square, {RegionLine{{-1.0, 0.0}, -1.0}});   // x <= 1
  ASSERT_EQ(clipped.size(), 4u);
  for (const auto & point : clipped) {
    EXPECT_LE(point.x, 1.0 + 1e-12);
  }
}

TEST(FreeRegion, EmptyGridHasNoLines)
{
  const Pose2 robot{0.05, 0.05, 0.0};
  RollingBitGrid grid = MakeGrid({}, robot);
  FreeRegion region;
  const FreeRegionResult & result = region.Update(grid, robot, Point2{3.0, 0.0});
  ASSERT_TRUE(result.valid);
  EXPECT_TRUE(result.lines.empty());
  EXPECT_FALSE(result.ranOutOfLines);
}

TEST(FreeRegion, CorridorKeepsWallsOut)
{
  const Pose2 robot{0.05, 0.05, 0.3};
  std::vector<Point2> walls;
  AddSegment(walls, {-3.0, 1.0}, {4.0, 1.0});
  AddSegment(walls, {-3.0, -0.9}, {4.0, -0.9});
  RollingBitGrid grid = MakeGrid(walls, robot);
  FreeRegionParams params;
  FreeRegion region(params);
  const FreeRegionResult & result = region.Update(grid, robot, Point2{3.0, 0.05});
  ExpectSafe(result, walls, robot, params);
  EXPECT_GE(result.iterations, 1);
  // The rectangle fills the corridor's width and reaches far towards the leader.
  double minY = 1e9;
  double maxY = -1e9;
  double maxX = -1e9;
  for (const auto & corner : result.rectangle) {
    minY = std::min(minY, corner.y);
    maxY = std::max(maxY, corner.y);
    maxX = std::max(maxX, corner.x);
  }
  EXPECT_LT(maxY, 1.0);
  EXPECT_GT(maxY, 0.7);
  EXPECT_GT(minY, -0.9);
  EXPECT_LT(minY, -0.6);
  EXPECT_GT(maxX, 2.0);
  // The polygon holds the corridor ahead.
  EXPECT_GT(MinimumValue(result.lines, {2.0, 0.05}), 0.0);
  // The region holds the rectangle.
  for (const auto & corner : result.rectangle) {
    EXPECT_GT(MinimumValue(result.lines, corner), -0.03);   // the rectangle is kept pulled in by 0.02 m
  }
}

// A doorway ahead, a wide room behind: the region reaches through the door towards the leader.
TEST(FreeRegion, ReachesThroughADoor)
{
  const Pose2 robot{0.05, 0.05, 0.0};
  std::vector<Point2> walls;
  AddSegment(walls, {-1.5, 1.95}, {4.0, 1.95});
  AddSegment(walls, {-1.5, -1.95}, {4.0, -1.95});
  AddSegment(walls, {1.5, 0.45}, {1.5, 1.95});     // door from y -0.45 to 0.45 at x 1.5
  AddSegment(walls, {1.5, -0.45}, {1.5, -1.95});
  RollingBitGrid grid = MakeGrid(walls, robot);
  FreeRegionParams params;
  FreeRegion region(params);
  const FreeRegionResult & result = region.Update(grid, robot, Point2{3.0, 0.05});
  ExpectSafe(result, walls, robot, params);
  EXPECT_GT(MinimumValue(result.lines, {2.0, 0.05}), 0.0) << "the region stops at the door";
}

TEST(FreeRegion, ClutterKeepsEveryPointOut)
{
  const Pose2 robot{0.05, 0.05, 0.0};
  std::vector<Point2> obstacles;
  // A room with a few posts and a box.
  AddSegment(obstacles, {-2.0, -2.0}, {3.0, -2.0});
  AddSegment(obstacles, {3.0, -2.0}, {3.0, 2.0});
  AddSegment(obstacles, {3.0, 2.0}, {-2.0, 2.0});
  AddSegment(obstacles, {-2.0, 2.0}, {-2.0, -2.0});
  for (const Point2 post : {Point2{1.2, 0.6}, Point2{0.8, -0.9}, Point2{-0.9, 0.7}, Point2{2.0, -1.2}}) {
    AddSegment(obstacles, {post.x - 0.1, post.y}, {post.x + 0.1, post.y});
  }
  AddSegment(obstacles, {1.8, 0.8}, {2.3, 1.3});
  RollingBitGrid grid = MakeGrid(obstacles, robot);
  for (const int maxLines : {4, 6, 10, 16}) {
    FreeRegionParams params;
    params.maxLines = maxLines;
    FreeRegion region(params);
    const FreeRegionResult & result = region.Update(grid, robot, Point2{2.5, 0.0});
    SCOPED_TRACE("maxLines " + std::to_string(maxLines));
    ExpectSafe(result, obstacles, robot, params);
  }
}

TEST(FreeRegion, LeaderIsNotAnObstacle)
{
  const Pose2 robot{0.05, 0.05, 0.0};
  std::vector<Point2> leaderBody;
  AddSegment(leaderBody, {1.5, -0.15}, {1.5, 0.15});
  RollingBitGrid grid = MakeGrid(leaderBody, robot);
  FreeRegion region;
  const FreeRegionResult & result = region.Update(grid, robot, Point2{1.5, 0.0});
  ASSERT_TRUE(result.valid);
  EXPECT_TRUE(result.lines.empty());
}

TEST(FreeRegion, WarmStartGivesTheSameRegion)
{
  const Pose2 robot{0.05, 0.05, 0.0};
  std::vector<Point2> walls;
  AddSegment(walls, {-3.0, 1.2}, {4.0, 1.2});
  AddSegment(walls, {-3.0, -1.0}, {4.0, -1.0});
  AddSegment(walls, {2.5, -1.0}, {2.5, 0.2});
  RollingBitGrid grid = MakeGrid(walls, robot);
  FreeRegion region;
  const FreeRegionResult first = region.Update(grid, robot, Point2{3.0, 0.8});
  const FreeRegionResult & second = region.Update(grid, robot, Point2{3.0, 0.8});
  EXPECT_FALSE(second.reanchored);
  for (int index = 0; index < 4; ++index) {
    EXPECT_NEAR(first.rectangle[index].x, second.rectangle[index].x, 1e-9);
    EXPECT_NEAR(first.rectangle[index].y, second.rectangle[index].y, 1e-9);
  }
  ASSERT_EQ(first.lines.size(), second.lines.size());
}

TEST(FreeRegion, ReanchorsWhenTheLeaderTurns)
{
  const Pose2 robot{0.05, 0.05, 0.0};
  std::vector<Point2> walls;
  AddSegment(walls, {-3.0, 1.0}, {4.0, 1.0});
  RollingBitGrid grid = MakeGrid(walls, robot);
  FreeRegion region;
  region.Update(grid, robot, Point2{3.0, 0.0});
  EXPECT_FALSE(region.Update(grid, robot, Point2{3.0, 0.15}).reanchored);   // ~3 deg
  const FreeRegionResult & turned = region.Update(grid, robot, Point2{0.0, -3.0});
  EXPECT_TRUE(turned.reanchored);
  ExpectSafe(turned, walls, robot, region.GetParams());
}

// Line of sight: a post just beside the robot -> leader line. The region holds the leader (so the whole segment) and
// keeps the post out; without the leader containment it need not.
TEST(FreeRegion, KeepsTheLineOfSightBesideAPost)
{
  const Pose2 robot{0.05, 0.05, 0.0};
  std::vector<Point2> obstacles;
  AddSegment(obstacles, {1.4, 0.35}, {1.4, 0.9});   // post 0.3 m left of the line of sight
  AddSegment(obstacles, {1.6, 0.35}, {1.6, 0.9});
  AddSegment(obstacles, {-2.0, -1.2}, {4.0, -1.2}); // wall on the right
  RollingBitGrid grid = MakeGrid(obstacles, robot);
  const Point2 leader{3.0, 0.05};
  FreeRegionParams params;
  FreeRegion region(params);
  const FreeRegionResult & result = region.Update(grid, robot, leader);
  ExpectSafe(result, obstacles, robot, params);
  EXPECT_TRUE(result.leaderInside);
  for (int step = 0; step <= 20; ++step) {
    const double fraction = step / 20.0;
    EXPECT_GE(MinimumValue(result.lines, {robot.x + fraction * (leader.x - robot.x),
        robot.y + fraction * (leader.y - robot.y)}), -1e-6) << "line of sight cut at " << fraction;
  }
}

// A post on the line of sight: no free convex region holds robot and leader. The region falls back to IRIS without
// the leader, still keeps the post out, and says so.
TEST(FreeRegion, BlockedLineOfSightFallsBack)
{
  const Pose2 robot{0.05, 0.05, 0.0};
  std::vector<Point2> obstacles;
  AddSegment(obstacles, {1.5, -0.3}, {1.5, 0.4});
  RollingBitGrid grid = MakeGrid(obstacles, robot);
  FreeRegionParams params;
  FreeRegion region(params);
  const FreeRegionResult & result = region.Update(grid, robot, Point2{3.0, 0.05});
  ExpectSafe(result, obstacles, robot, params);
  EXPECT_FALSE(result.leaderInside);
  EXPECT_GE(result.iterations, 1);
}
