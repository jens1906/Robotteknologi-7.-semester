// Free region: a convex obstacle-free polygon around the robot, of at most Z (= maxLines) lines, built from the
// rolling hit grid. No ROS. Replaces the obstacle list for navigation (the MPC keeps the robot inside it).
//
// 1. Local grid
//    A square window of side 2 * windowHalfSize around an anchor, its x axis turned to the robot -> leader direction.
//    The occupied ("alive") cells of the hit grid inside it are copied in (each hit cell marks the local cells under
//    its centre and four points at +-0.25 cell, so a rotated thin wall has no holes). The window is allocated once. The anchor and
//    its angle stay put in odom until the robot has moved reanchorDistance away from it or the leader direction has
//    turned reanchorAngle, so from one tick to the next only the cells the hit grid changed are different.
//    Cells within robotClearRadius of the robot (its own body), within leaderClearRadius of the leader (the
//    leader is not an obstacle, the MPC keeps its distance) and within movingClearRadius of the moving obstacles
//    handed to the MPC (it keeps clear of them along their predicted motion) are free.
// 2. Rectangle
//    Grown from the robot's cell in the local grid: each side is pushed outward one cell at a time until the new row
//    would hold an occupied cell (or leave the window, or reach maxRectangleReach). The leader-facing side goes first:
//    until it is blocked (leaderSideSteps 0), or leaderSideSteps cells per round against one for the others. Warm
//    start: the last tick's rectangle, shrunk (the side with the most occupied cells in its edge row first, never past
//    the robot's cell) until it is free again, then grown; it is dropped (start from the robot's cell) when the robot's
//    own row reaches farther towards the leader, so the leader side keeps priority (a door ahead is not hidden behind
//    a room-wide rectangle). Occupied cell counts come from a summed area table, so each test is O(1).
// 3. IRIS
//    Obstacle points: the corners of the occupied frontier cells (occupied, with a free 4-neighbour) in the window.
//    Start ellipse: the one inscribed in the rectangle (its 4 corners). Then repeat
//      - separating lines: take the obstacle point closest to the ellipse (in the ellipse's own metric), add the line
//        tangent to the ellipse grown through it, which excludes it; drop the points it excludes; until none remain.
//        A line that would cut off the robot, the rectangle or the visible leader is turned about the point as little
//        as needed to keep them (IRIS containment points): the region keeps the rectangle's reach towards the leader,
//        and, being convex, holds the whole robot -> leader segment, so the view of the leader stays clear wherever
//        the robot is inside (keepLeaderInside). If an obstacle already blocks that segment, IRIS runs again without
//        the leader.
//      - ellipse: the max-area ellipse inside those lines and the window (barrier Newton, 5 unknowns).
//    until the ellipse grows less than minAreaGain (relative), maxIterations are done, or the points need more than
//    maxLines lines; then the last polygon that excluded every point is kept (the rectangle itself, 4 lines, if even
//    the first one needed too many).
//
// Lines are h(p) = normal . p - offset >= 0 on the free side, normal unit length.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "region_nav/rolling_grid.hpp"
#include "region_nav/types.hpp"

namespace region_nav
{

struct FreeRegionParams
{
  double cellSize = 0.1;            // m, the hit grid's (the local grid uses the same)
  double windowHalfSize = 3.5;      // m; must exceed the MPC's reach over its horizon + reanchorDistance
  double reanchorDistance = 0.5;    // m the robot may move from the anchor before the window is moved
  double reanchorAngle = 0.1;       // rad the leader direction may turn before the window is turned (6 deg)
  int maxLines = 8;                 // Z: lines of the region at most
  int leaderSideSteps = 0;          // cells the leader-facing side grows per round (the others 1); 0 = until blocked
  double maxRectangleReach = 3.0;   // m from the robot's cell to any side of the rectangle
  int maxIterations = 8;            // IRIS iterations at most
  double minAreaGain = 0.02;        // stop when the ellipse grows less than this (relative)
  double leaderClearRadius = 0.5;   // m around the leader that is free
  double robotClearRadius = 0.25;   // m around the robot that is free
  double movingClearRadius = 0.4;   // m around each moving obstacle handed to the MPC that is free (the MPC predicts it)
  bool keepLeaderInside = true;     // line of sight: the leader is an IRIS containment point (dropped when blocked)
  double leaderMinRobotSlack = 0.3; // m every line must leave the robot while the leader is held; less: blocked
};

// h(p) = normal . p - offset >= 0 on the free side.
struct RegionLine
{
  Point2 normal;
  double offset = 0.0;

  double Evaluate(const Point2 & point) const {return normal.x * point.x + normal.y * point.y - offset;}
};

// {centre + C u : |u| <= 1}, C = [c11 c12; c12 c22] symmetric positive definite.
struct RegionEllipse
{
  double c11 = 0.0;
  double c12 = 0.0;
  double c22 = 0.0;
  Point2 centre;

  double CalculateDeterminant() const {return c11 * c22 - c12 * c12;}
  double CalculateArea() const;
};

struct FreeRegionResult
{
  bool valid = false;
  std::vector<RegionLine> lines;     // odom
  std::vector<Point2> polygon;       // odom, the region clipped to the window, counter-clockwise
  std::array<Point2, 4> rectangle{}; // odom, counter-clockwise from the back right corner
  RegionEllipse ellipse;             // odom, the last inscribed ellipse
  int iterations = 0;                // IRIS iterations behind the lines; 0 = the rectangle
  bool ranOutOfLines = false;        // stopped because the points needed more than maxLines lines
  bool reanchored = false;           // the window moved this tick
  bool leaderInside = false;         // the region holds the leader, so the whole robot -> leader segment
  std::size_t occupiedCells = 0;     // local grid
  std::size_t obstaclePoints = 0;    // frontier corners
  double seconds = 0.0;              // wall-clock time of Update
};

// Max-area ellipse inside lines (free side), Newton on a log barrier. start must lie strictly inside every line.
// False when it does not or the solve fails (result untouched).
bool FitInscribedEllipse(const std::vector<RegionLine> & lines, const RegionEllipse & start, RegionEllipse & result);

// The part of the convex polygon (counter-clockwise) on the free side of every line (Sutherland-Hodgman).
std::vector<Point2> ClipPolygon(std::vector<Point2> polygon, const std::vector<RegionLine> & lines);

class FreeRegion
{
public:
  explicit FreeRegion(FreeRegionParams regionParams = {});

  // One tick: robot pose and leader position (odom) at the moment the region is for. Without a leader the window
  // keeps its last direction (the robot's heading at first).
  // movingObstacles (odom): people / moving objects the MPC keeps clear of with their predicted motion; their cells
  // are cleared (movingClearRadius) so the region's lines go to the static surroundings.
  const FreeRegionResult & Update(const RollingBitGrid & grid, const Pose2 & robot, const std::optional<Point2> & leader,
    const std::vector<Point2> & movingObstacles = {});

  // Forget the anchor and the warm start.
  void Reset();

  const FreeRegionResult & GetResult() const {return result;}
  const FreeRegionParams & GetParams() const {return params;}
  // Local grid (tests, debug): cells per side, and whether a cell is occupied.
  int GetWindowCells() const {return cells;}
  bool IsLocalOccupied(int column, int row) const {return occupied[Index(column, row)] != 0;}

private:
  // Inclusive cell index ranges: column along the local x axis (towards the leader), row along y.
  struct Rectangle
  {
    int column0 = 0;
    int column1 = 0;
    int row0 = 0;
    int row1 = 0;
  };

  std::size_t Index(int column, int row) const
  {
    return static_cast<std::size_t>(row) * static_cast<std::size_t>(cells) + static_cast<std::size_t>(column);
  }
  Point2 ToLocal(const Point2 & odomPoint) const;
  Point2 ToOdom(const Point2 & localPoint) const;
  void UpdateAnchor(const Pose2 & robot, const std::optional<Point2> & leader);
  void BuildLocalGrid(const RollingBitGrid & grid, const Point2 & robotLocal, const std::optional<Point2> & leaderLocal,
    const std::vector<Point2> & movingObstacles);
  void ClearDisc(const Point2 & centre, double radius);
  int CountOccupied(int column0, int column1, int row0, int row1) const;
  int CountOccupied(const Rectangle & rectangle) const
  {
    return CountOccupied(rectangle.column0, rectangle.column1, rectangle.row0, rectangle.row1);
  }
  Rectangle MakeWarmStart(int robotColumn, int robotRow) const;
  void ShrinkUntilFree(Rectangle & rectangle, int robotColumn, int robotRow) const;
  bool TryPush(Rectangle & rectangle, int side, int robotColumn, int robotRow) const;
  void CollectObstaclePoints();
  // Separating lines around the ellipse (local frame); false when more than maxLines lines are needed.
  enum class Separation {SEPARATED, OUT_OF_LINES, CONFLICT};
  // CONFLICT: a point cannot be separated from the containment points (with the leader: it blocks the view).
  Separation FindSeparatingLines(const RegionEllipse & ellipse, const Point2 & robotLocal,
    std::vector<RegionLine> & lines);
  RegionEllipse MakeStartEllipse(const RegionEllipse & previous, const std::vector<RegionLine> & lines,
    const Point2 & robotLocal) const;
  std::vector<RegionLine> MakeRectangleLines(const Rectangle & rectangle) const;
  std::vector<RegionLine> MakeWindowLines() const;
  Point2 GetCellCorner(int column, int row) const   // lower-left corner of a cell, local frame
  {
    return {-halfSize + column * params.cellSize, -halfSize + row * params.cellSize};
  }

  FreeRegionParams params;
  int cells = 70;          // local grid cells per side
  double halfSize = 3.5;   // cells * cellSize / 2

  // Anchor of the local window in odom: local p = R(-angle) (odom p - anchor).
  bool hasAnchor = false;
  Point2 anchor;
  double angle = 0.0;
  double cosine = 1.0;
  double sine = 0.0;
  std::uint32_t anchorGeneration = 0;

  // Warm start
  bool hasRectangle = false;
  Rectangle lastRectangle;
  std::uint32_t lastRectangleGeneration = 0;
  std::array<Point2, 4> lastRectangleOdom{};

  // Preallocated (constructor), reused every tick.
  std::unique_ptr<std::uint8_t[]> occupied;     // cells * cells
  std::unique_ptr<std::int32_t[]> summedArea;   // (cells + 1)^2, row-major: occupied cells below and left
  std::unique_ptr<std::uint8_t[]> cornerMark;   // (cells + 1)^2
  std::vector<Point2> obstaclePoints;           // local frame
  std::vector<std::pair<double, std::uint32_t>> order;   // (ellipse distance^2, point index)
  std::vector<RegionLine> lineScratch;
  std::vector<RegionLine> bestLines;
  std::vector<RegionLine> fitLines;
  std::array<Point2, 4> containmentCorners{};   // the rectangle, local frame: every region holds it
  std::optional<Point2> leaderContainment;      // the leader (line of sight), local frame, while it can be held
  FreeRegionResult result;
};

}  // namespace region_nav
