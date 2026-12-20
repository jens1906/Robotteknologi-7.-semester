// Rolling bit-history grid: the short (and longer) memory of lidar hits in odom. No ROS.
//
// Layout
// A fixed N x N grid (N = gridCells, a power of two and a multiple of 64) of cellSize cells. Its axes are the odom
// axes, so the grid never turns with the robot (turning would mean resampling and smearing the histories); its
// window follows the robot: the window's lower-left cell is the robot's cell - N/2. A cell with odom index
// (ix, iy) is stored at slot (iy mod N) * N + (ix mod N) ("toroidal" addressing): when the robot crosses a cell
// border nothing is copied, only the rows / columns that just came into the window are cleared.
// Everything is stored as separate flat arrays (structure of arrays), allocated once in the constructor: the
// memory does not change while running, and the per-cloud passes are plain loops over contiguous arrays that the
// compiler vectorises.
//
// Hit history
// Every cell keeps a HitBits word: bit 0 = hit by the newest cloud, bit 1 = the cloud before, ... (32 clouds,
// ~2.1 s at the L1's 15 Hz). Each cloud shifts the word by one and ORs in whether this cloud hit the cell. Cells
// the lidar cannot see (inside rangeMin or the robot's body box, beyond rangeMax) are not shifted: a "miss" there is
// no evidence. Such a cell is forgotten after maxUnseenClouds clouds out of view. In the blind zone (inside rangeMin,
// outside the body box) a cell keeps its alive verdict meanwhile: it is the only memory of a wall next to the robot.
//
// When is a cell occupied ("alive")? From the pattern of its hits alone:
//   count    = hits in the last historyWindow clouds (popcount)
//   gap      = clouds since the newest hit (count trailing zeros)
//   interval = typical spacing of the hits = (age of the oldest hit - gap) / (count - 1)
//   alive  <=> count >= minCellHits  and  gap < clamp(holdFactor * interval, minHold, maxHold)
// So an object hit 3 clouds in a row and then missed minHold (5) clouds is gone, while a far, sparse object that is
// hit only every 2-4 clouds is held holdFactor times its own spacing (~9 clouds). A walking person leaves no long
// trail (their cells were hit densely, so they clear after minHold), a sparse wall does not blink.
//
// Wall mark
// One byte per cell the object graph writes and reads back next cloud (was this cell part of a wall?), for its
// wall/object hysteresis. It lives here so it moves with the window and is cleared with the cell.
//
// Sub-cell position
// Each cell also keeps where inside it the hits fall (a running mean of the points, centroidRate per cloud), so
// the points handed to the clustering are not rounded to the 0.1 m cell grid.
//
// In the pipeline: FilterCloud (obstacle points, moved to odom) -> RollingBitGrid::Update -> ObjectGraph::Build.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "region_nav/types.hpp"

namespace region_nav
{

// One bit per cloud. Change this one line (and HIT_HISTORY_BITS) for a longer or shorter memory.
using HitBits = std::uint32_t;
constexpr int HIT_HISTORY_BITS = 32;

// Settings of the grid (parameter names the same; values in region_lidar.cpp).
struct RollingGridParams
{
  int gridCells = 128;          // N, cells per side (power of two, multiple of 64): 128 x 0.1 m = 12.8 m
  double cellSize = 0.1;        // m
  int historyWindow = 32;       // clouds of history used (<= HIT_HISTORY_BITS)
  int minCellHits = 2;          // hits in the window before a cell can be alive (1 = no speckle filter)
  int minHold = 5;              // clouds without a hit a cell always survives ...
  double holdFactor = 3.0;      // ... or this times its own hit spacing, ...
  int maxHold = 16;             // ... but never more than this
  double centroidRate = 0.3;    // weight of a new cloud in the cell's sub-cell position
  int maxUnseenClouds = 75;     // clouds out of view after which a cell's history is dropped (~5 s)
  int maxCellsPerCloud = 4096;  // cells one cloud can hit; more are ignored (fixed scratch; the L1 has ~1400 points)

  // The lidar's view (set from the filter's parameters): cells outside it are not aged, and alive only in the blind
  // zone (inside rangeMin, outside the body box).
  double rangeMin = 0.35;
  double rangeMax = 6.0;
  Point2 bodyMin{-0.45, -0.2};
  Point2 bodyMax{0.45, 0.2};
};

// The alive rule of the header comment for one history word (also used by the tests).
bool IsCellAlive(HitBits history, const RollingGridParams & params);

class RollingBitGrid
{
public:
  explicit RollingBitGrid(RollingGridParams gridParams = {});

  // Adds one cloud: odomPoints are this cloud's obstacle points in odom, robot the pose of the cloud.
  // Moves the window to the robot, ages every visible cell by one cloud, marks the hit cells, then judges every
  // cell (alive bitmap below). singleCloud (no odometry): only this cloud's hits count.
  void Update(const std::vector<Point2> & odomPoints, const Pose2 & robot, bool singleCloud = false);

  // Forget everything (no odometry, odometry restarted, time jumped back).
  void Clear();

  // --- read access for the object graph ----------------------------------------------------------------------
  // Window coordinates: row r, column c (0..N-1) = odom cell (originX + c, originY + r).
  int GetSize() const {return size;}
  double GetCellSize() const {return params.cellSize;}
  std::int64_t GetOriginX() const {return originX;}
  std::int64_t GetOriginY() const {return originY;}
  // Bitmaps in window order, one row = wordsPerRow uint64 words, bit c % 64 of word c / 64 = column c.
  const std::uint64_t * GetAliveRow(int row) const {return aliveBits.get() + static_cast<std::size_t>(row) * wordsPerRow;}
  // The object graph's wall mark of a cell (see the header comment); cleared when the cell is not alive.
  bool GetWallMark(int row, int column) const {return wallMark[FindSlot(row, column)] != 0;}
  void SetWallMark(int row, int column, bool isWall) {wallMark[FindSlot(row, column)] = isWall ? 1 : 0;}
  // Clouds that hit the cell in its whole history (popcount, up to HIT_HISTORY_BITS).
  int GetHitCount(int row, int column) const;
  // The odom position of a cell's hits (sub-cell mean).
  Point2 GetCellPoint(int row, int column) const;
  // Number of alive cells after the last Update (debug).
  std::size_t CountAlive() const {return aliveCount;}
  // Bytes held by the grid (constant after construction).
  std::size_t CalculateMemoryBytes() const;

private:
  std::size_t FindSlot(int row, int column) const
  {
    const auto slotX = static_cast<std::size_t>((originX + column) & mask);
    const auto slotY = static_cast<std::size_t>((originY + row) & mask);
    return slotY * static_cast<std::size_t>(size) + slotX;
  }
  void MoveWindow(std::int64_t newOriginX, std::int64_t newOriginY);
  void ClearSlot(std::size_t slot);
  void BuildViewMask(const Pose2 & robot);
  void Judge(const RollingGridParams & judgeParams);

  RollingGridParams params;
  int size = 128;
  std::int64_t mask = 127;
  int wordsPerRow = 2;
  std::int64_t originX = 0;   // odom cell index of window column 0
  std::int64_t originY = 0;   // odom cell index of window row 0
  bool hasOrigin = false;
  std::size_t aliveCount = 0;

  // This cloud's points in one hit cell (scratch, one per touched cell).
  struct CellSum
  {
    std::uint32_t slot = 0;
    float sumX = 0.0f;   // in cells, from the cell's lower edge
    float sumY = 0.0f;
    std::uint32_t count = 0;
  };

  // Per cell, slot order (N * N each). State kept between clouds: history, offsets, unseen, wallMark (8 bytes a cell).
  std::unique_ptr<HitBits[]> history;
  std::unique_ptr<std::uint8_t[]> offsetX;   // sub-cell mean in 1/256 of a cell from the cell's lower edge
  std::unique_ptr<std::uint8_t[]> offsetY;
  std::unique_ptr<std::uint8_t[]> unseen;    // clouds in a row out of view (saturating)
  std::unique_ptr<std::uint8_t[]> inView;    // scratch: 1 = visible this cloud
  std::unique_ptr<std::uint8_t[]> inBlindZone;   // scratch: 1 = inside rangeMin, outside the body box this cloud
  std::unique_ptr<std::uint8_t[]> hitNow;    // scratch: 1 = hit by this cloud
  std::unique_ptr<std::uint16_t[]> sumIndex; // scratch: index into sums + 1 (0 = not hit by this cloud)
  std::unique_ptr<CellSum[]> sums;           // scratch: the hit cells of this cloud
  std::size_t touchedCount = 0;
  std::unique_ptr<std::uint8_t[]> aliveSlot;       // scratch: verdict per slot
  std::unique_ptr<std::uint8_t[]> wallMark;        // kept between clouds (see the header comment)
  // Window order bitmaps (N * wordsPerRow each).
  std::unique_ptr<std::uint64_t[]> aliveBits;
  std::unique_ptr<float[]> columnOffset;     // scratch: cell centre x - robot x per slot column
};

}  // namespace region_nav
