// Rolling bit-history grid. No ROS. See rolling_grid.hpp.
#include "lidar_graph/rolling_grid.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>

namespace lidar_graph
{

bool IsCellAlive(HitBits history, const RollingGridParams & params)
{
  const int window = std::clamp(params.historyWindow, 1, HIT_HISTORY_BITS);
  const HitBits windowMask = window >= HIT_HISTORY_BITS ? ~HitBits{0} : static_cast<HitBits>((HitBits{1} << window) - 1);
  const HitBits bits = history & windowMask;
  const int count = std::popcount(bits);
  const int gap = std::countr_zero(bits);                          // clouds since the newest hit (32 when none)
  const int oldest = HIT_HISTORY_BITS - 1 - std::countl_zero(bits);   // age of the oldest hit (-1 when none)
  // Typical spacing of the hits; a single hit has none, then only minHold applies.
  const double interval = count > 1 ? static_cast<double>(oldest - gap) / static_cast<double>(count - 1) : 0.0;
  const double hold = std::clamp(params.holdFactor * interval, static_cast<double>(params.minHold),
    static_cast<double>(std::max(params.minHold, params.maxHold)));
  return count >= std::max(1, params.minCellHits) && static_cast<double>(gap) < hold;
}

RollingBitGrid::RollingBitGrid(RollingGridParams gridParams)
: params(gridParams), size(gridParams.gridCells)
{
  if (size < 64 || (size & (size - 1)) != 0) {
    throw std::invalid_argument("gridCells must be a power of two >= 64");
  }
  params.maxCellsPerCloud = std::clamp(params.maxCellsPerCloud, 1, 65535);
  mask = size - 1;
  wordsPerRow = size / 64;
  const auto cellCount = static_cast<std::size_t>(size) * static_cast<std::size_t>(size);
  history = std::make_unique<HitBits[]>(cellCount);
  offsetX = std::make_unique<std::uint8_t[]>(cellCount);
  offsetY = std::make_unique<std::uint8_t[]>(cellCount);
  unseen = std::make_unique<std::uint8_t[]>(cellCount);
  inView = std::make_unique<std::uint8_t[]>(cellCount);
  inBlindZone = std::make_unique<std::uint8_t[]>(cellCount);
  hitNow = std::make_unique<std::uint8_t[]>(cellCount);
  sumIndex = std::make_unique<std::uint16_t[]>(cellCount);
  sums = std::make_unique<CellSum[]>(static_cast<std::size_t>(params.maxCellsPerCloud));
  aliveSlot = std::make_unique<std::uint8_t[]>(cellCount);
  wallMark = std::make_unique<std::uint8_t[]>(cellCount);
  aliveBits = std::make_unique<std::uint64_t[]>(static_cast<std::size_t>(size) * wordsPerRow);
  columnOffset = std::make_unique<float[]>(static_cast<std::size_t>(size));
  Clear();
}

std::size_t RollingBitGrid::CalculateMemoryBytes() const
{
  const auto cellCount = static_cast<std::size_t>(size) * static_cast<std::size_t>(size);
  const std::size_t perCell = sizeof(HitBits) + 8 * sizeof(std::uint8_t) + sizeof(std::uint16_t);
  return cellCount * perCell + static_cast<std::size_t>(params.maxCellsPerCloud) * sizeof(CellSum) +
         static_cast<std::size_t>(size) * wordsPerRow * sizeof(std::uint64_t) + size * sizeof(float);
}

void RollingBitGrid::ClearSlot(std::size_t slot)
{
  history[slot] = 0;
  offsetX[slot] = 128;
  offsetY[slot] = 128;
  unseen[slot] = 0;
  wallMark[slot] = 0;
}

void RollingBitGrid::Clear()
{
  const auto cellCount = static_cast<std::size_t>(size) * static_cast<std::size_t>(size);
  for (std::size_t slot = 0; slot < cellCount; ++slot) {
    ClearSlot(slot);
    inView[slot] = 0;
    inBlindZone[slot] = 0;
    hitNow[slot] = 0;
    sumIndex[slot] = 0;
    aliveSlot[slot] = 0;
  }
  std::fill_n(aliveBits.get(), static_cast<std::size_t>(size) * wordsPerRow, 0);
  touchedCount = 0;
  aliveCount = 0;
  hasOrigin = false;
}

// Moves the window so its lower-left cell is (newOriginX, newOriginY). Only the columns and rows that come into
// the window are cleared: their slots still hold the cells that just left on the other side.
void RollingBitGrid::MoveWindow(std::int64_t newOriginX, std::int64_t newOriginY)
{
  const std::int64_t shiftX = newOriginX - originX;
  const std::int64_t shiftY = newOriginY - originY;
  if (std::abs(shiftX) >= size || std::abs(shiftY) >= size) {
    Clear();
    hasOrigin = true;
    originX = newOriginX;
    originY = newOriginY;
    return;
  }
  // Entering columns: [oldOrigin + N, newOrigin + N) when moving +x, [newOrigin, oldOrigin) when moving -x.
  const std::int64_t firstColumn = shiftX > 0 ? originX + size : newOriginX;
  const std::int64_t endColumn = shiftX > 0 ? newOriginX + size : originX;
  for (std::int64_t column = firstColumn; column < endColumn; ++column) {
    const auto slotX = static_cast<std::size_t>(column & mask);
    for (std::size_t slotY = 0; slotY < static_cast<std::size_t>(size); ++slotY) {
      ClearSlot(slotY * static_cast<std::size_t>(size) + slotX);
    }
  }
  const std::int64_t firstRow = shiftY > 0 ? originY + size : newOriginY;
  const std::int64_t endRow = shiftY > 0 ? newOriginY + size : originY;
  for (std::int64_t row = firstRow; row < endRow; ++row) {
    const auto rowStart = static_cast<std::size_t>(row & mask) * static_cast<std::size_t>(size);
    for (std::size_t slotX = 0; slotX < static_cast<std::size_t>(size); ++slotX) {
      ClearSlot(rowStart + slotX);
    }
  }
  originX = newOriginX;
  originY = newOriginY;
}

// inView[slot] = 1 when the lidar can see the cell centre from `robot`: rangeMin..rangeMax and outside the body
// box. One pass over all cells; the inner loop is branch-free float arithmetic (vectorised).
void RollingBitGrid::BuildViewMask(const Pose2 & robot)
{
  // Slot column sx holds odom column originX + ((sx - originX) mod N): its centre relative to the robot.
  for (int slotX = 0; slotX < size; ++slotX) {
    const std::int64_t column = originX + ((slotX - originX) & mask);
    columnOffset[static_cast<std::size_t>(slotX)] =
      static_cast<float>((static_cast<double>(column) + 0.5) * params.cellSize - robot.x);
  }
  const auto cosine = static_cast<float>(std::cos(robot.yaw));
  const auto sine = static_cast<float>(std::sin(robot.yaw));
  const auto rangeMinSquared = static_cast<float>(params.rangeMin * params.rangeMin);
  const auto rangeMaxSquared = static_cast<float>(params.rangeMax * params.rangeMax);
  const auto bodyMinX = static_cast<float>(params.bodyMin.x);
  const auto bodyMinY = static_cast<float>(params.bodyMin.y);
  const auto bodyMaxX = static_cast<float>(params.bodyMax.x);
  const auto bodyMaxY = static_cast<float>(params.bodyMax.y);
  for (int slotY = 0; slotY < size; ++slotY) {
    const std::int64_t row = originY + ((slotY - originY) & mask);
    const auto offsetRow = static_cast<float>((static_cast<double>(row) + 0.5) * params.cellSize - robot.y);
    std::uint8_t * viewRow = inView.get() + static_cast<std::size_t>(slotY) * static_cast<std::size_t>(size);
    std::uint8_t * blindRow = inBlindZone.get() + static_cast<std::size_t>(slotY) * static_cast<std::size_t>(size);
    const float * columns = columnOffset.get();
    for (int slotX = 0; slotX < size; ++slotX) {
      const float offsetColumn = columns[slotX];
      const float distanceSquared = offsetColumn * offsetColumn + offsetRow * offsetRow;
      const float baseX = cosine * offsetColumn + sine * offsetRow;
      const float baseY = -sine * offsetColumn + cosine * offsetRow;
      const bool inBody = (baseX > bodyMinX) & (baseX < bodyMaxX) & (baseY > bodyMinY) & (baseY < bodyMaxY);
      const bool inRange = (distanceSquared >= rangeMinSquared) & (distanceSquared <= rangeMaxSquared);
      viewRow[slotX] = static_cast<std::uint8_t>(inRange & !inBody);
      blindRow[slotX] = static_cast<std::uint8_t>((distanceSquared < rangeMinSquared) & !inBody);
    }
  }
}

void RollingBitGrid::Update(const std::vector<Point2> & odomPoints, const Pose2 & robot, bool singleCloud)
{
  if (singleCloud) {
    Clear();
  }
  // 1. Window follows the robot.
  const auto robotColumn = static_cast<std::int64_t>(std::floor(robot.x / params.cellSize));
  const auto robotRow = static_cast<std::int64_t>(std::floor(robot.y / params.cellSize));
  const std::int64_t newOriginX = robotColumn - size / 2;
  const std::int64_t newOriginY = robotRow - size / 2;
  if (!hasOrigin) {
    hasOrigin = true;
    originX = newOriginX;
    originY = newOriginY;
  } else if (newOriginX != originX || newOriginY != originY) {
    MoveWindow(newOriginX, newOriginY);
  }

  // 2. This cloud's points into their cells (sums for the sub-cell position).
  touchedCount = 0;
  for (const Point2 & point : odomPoints) {
    const double cellX = point.x / params.cellSize;
    const double cellY = point.y / params.cellSize;
    if (!std::isfinite(cellX) || !std::isfinite(cellY)) {
      continue;
    }
    const auto column = static_cast<std::int64_t>(std::floor(cellX));
    const auto row = static_cast<std::int64_t>(std::floor(cellY));
    if (column < originX || column >= originX + size || row < originY || row >= originY + size) {
      continue;
    }
    const std::size_t slot = static_cast<std::size_t>(row & mask) * static_cast<std::size_t>(size) +
      static_cast<std::size_t>(column & mask);
    if (sumIndex[slot] == 0) {
      if (touchedCount >= static_cast<std::size_t>(params.maxCellsPerCloud)) {
        continue;
      }
      sums[touchedCount] = CellSum{static_cast<std::uint32_t>(slot), 0.0f, 0.0f, 0};
      sumIndex[slot] = static_cast<std::uint16_t>(++touchedCount);
      hitNow[slot] = 1;
    }
    CellSum & sum = sums[sumIndex[slot] - 1];
    sum.sumX += static_cast<float>(cellX - static_cast<double>(column));
    sum.sumY += static_cast<float>(cellY - static_cast<double>(row));
    ++sum.count;
  }
  // Sub-cell position: a running mean; a cell without history takes this cloud's mean directly.
  const auto rate = static_cast<float>(std::clamp(params.centroidRate, 0.0, 1.0));
  auto blend = [](std::uint8_t stored, float mean, float weight) {
      const float storedFraction = (static_cast<float>(stored) + 0.5f) / 256.0f;
      const float blended = storedFraction + weight * (mean - storedFraction);
      return static_cast<std::uint8_t>(std::clamp(blended * 256.0f, 0.0f, 255.0f));
    };
  for (std::size_t touchedIndex = 0; touchedIndex < touchedCount; ++touchedIndex) {
    const CellSum & sum = sums[touchedIndex];
    const float weight = history[sum.slot] == 0 ? 1.0f : rate;
    offsetX[sum.slot] = blend(offsetX[sum.slot], sum.sumX / static_cast<float>(sum.count), weight);
    offsetY[sum.slot] = blend(offsetY[sum.slot], sum.sumY / static_cast<float>(sum.count), weight);
  }

  // 3. Age every cell by one cloud (branch-free, vectorised). A cell hit by this cloud always counts as seen.
  BuildViewMask(robot);
  const auto cellCount = static_cast<std::size_t>(size) * static_cast<std::size_t>(size);
  const auto unseenLimit = static_cast<std::uint8_t>(std::clamp(params.maxUnseenClouds, 1, 254));
  HitBits * histories = history.get();
  std::uint8_t * views = inView.get();
  const std::uint8_t * hits = hitNow.get();
  std::uint8_t * unseenCounts = unseen.get();
  for (std::size_t slot = 0; slot < cellCount; ++slot) {
    const std::uint8_t seen = views[slot] | hits[slot];
    views[slot] = seen;
    const HitBits shifted = static_cast<HitBits>(histories[slot] << 1) | static_cast<HitBits>(hits[slot]);
    const HitBits kept = seen ? shifted : histories[slot];
    const std::uint8_t unseenCount = seen ? std::uint8_t{0} :
      static_cast<std::uint8_t>(std::min<int>(unseenCounts[slot] + 1, 255));
    unseenCounts[slot] = unseenCount;
    histories[slot] = unseenCount > unseenLimit ? HitBits{0} : kept;
  }

  // 4. Reset the scratch of this cloud.
  for (std::size_t touchedIndex = 0; touchedIndex < touchedCount; ++touchedIndex) {
    sumIndex[sums[touchedIndex].slot] = 0;
    hitNow[sums[touchedIndex].slot] = 0;
  }

  // 5. Judge every cell.
  RollingGridParams judgeParams = params;
  if (singleCloud) {
    judgeParams.minCellHits = 1;
  }
  Judge(judgeParams);
}

// aliveSlot per slot, then packed into the window-order bitmap the object graph reads. A dead cell loses its wall
// mark (when it comes back it starts as part of whatever node it joins).
// Visible cells and blind-zone cells (inside rangeMin, outside the body box) can be alive; the body box and beyond
// rangeMax never (an obstacle inside the robot is a ghost: feet or cells it walked onto).
// A blind-zone cell is not aged, so it keeps the verdict it had when it left the view (a wall right next to the
// robot stays) until maxUnseenClouds drops its history.
void RollingBitGrid::Judge(const RollingGridParams & judgeParams)
{
  const auto cellCount = static_cast<std::size_t>(size) * static_cast<std::size_t>(size);
  aliveCount = 0;
  for (std::size_t slot = 0; slot < cellCount; ++slot) {
    const HitBits bits = history[slot];
    const bool alive = bits != 0 && (inView[slot] | inBlindZone[slot]) && IsCellAlive(bits, judgeParams);
    aliveSlot[slot] = alive;
    wallMark[slot] = alive ? wallMark[slot] : std::uint8_t{0};
    aliveCount += alive ? 1 : 0;
  }
  for (int row = 0; row < size; ++row) {
    const std::size_t rowStart = static_cast<std::size_t>((originY + row) & mask) * static_cast<std::size_t>(size);
    std::uint64_t * aliveRow = aliveBits.get() + static_cast<std::size_t>(row) * wordsPerRow;
    for (int word = 0; word < wordsPerRow; ++word) {
      std::uint64_t aliveWord = 0;
      for (int bit = 0; bit < 64; ++bit) {
        const int column = word * 64 + bit;
        const std::size_t slot = rowStart + static_cast<std::size_t>((originX + column) & mask);
        aliveWord |= static_cast<std::uint64_t>(aliveSlot[slot]) << bit;
      }
      aliveRow[word] = aliveWord;
    }
  }
}

int RollingBitGrid::GetHitCount(int row, int column) const
{
  return std::popcount(history[FindSlot(row, column)]);
}

Point2 RollingBitGrid::GetCellPoint(int row, int column) const
{
  const std::size_t slot = FindSlot(row, column);
  return {(static_cast<double>(originX + column) + (offsetX[slot] + 0.5) / 256.0) * params.cellSize,
    (static_cast<double>(originY + row) + (offsetY[slot] + 0.5) / 256.0) * params.cellSize};
}

}  // namespace lidar_graph
