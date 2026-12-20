// Free region from the hit grid: local grid, rectangle, IRIS. No ROS. See free_region.hpp.
#include "region_nav/free_region.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <limits>

#include <Eigen/Dense>

namespace region_nav
{

namespace
{

// Rectangle sides, in the order they grow in one round: the leader-facing one first.
constexpr int SIDE_FRONT = 0;   // +x, towards the leader
constexpr int SIDE_LEFT = 1;    // +y
constexpr int SIDE_BACK = 2;    // -x
constexpr int SIDE_RIGHT = 3;   // -y

// A leader nearer than this to the robot gives no direction.
constexpr double MIN_LEADER_DISTANCE = 0.3;
// The robot must be at least this far inside a separating line (m).
constexpr double MIN_ROBOT_SLACK = 1e-3;

double WrapAngle(double value) {return std::atan2(std::sin(value), std::cos(value));}

// Smallest n . centre - offset - |C n| over the lines: > 0 when the ellipse is strictly inside all of them.
double CalculateEllipseSlack(const RegionEllipse & ellipse, const std::vector<RegionLine> & lines)
{
  double slack = std::numeric_limits<double>::infinity();
  for (const auto & line : lines) {
    const double vx = ellipse.c11 * line.normal.x + ellipse.c12 * line.normal.y;
    const double vy = ellipse.c12 * line.normal.x + ellipse.c22 * line.normal.y;
    slack = std::min(slack, line.Evaluate(ellipse.centre) - std::hypot(vx, vy));
  }
  return slack;
}

RegionEllipse ScaleEllipse(RegionEllipse ellipse, double scale)
{
  ellipse.c11 *= scale;
  ellipse.c12 *= scale;
  ellipse.c22 *= scale;
  return ellipse;
}

}  // namespace

double RegionEllipse::CalculateArea() const {return M_PI * std::max(0.0, CalculateDeterminant());}

// ===== Max-area inscribed ellipse ===================================================================================
// Unknowns theta = (c11, c12, c22, dx, dy). Maximise log det C subject to |C n_i| <= n_i . d - o_i for every line
// (the ellipse {d + C u : |u| <= 1} on the free side of line i). Barrier method: minimise
//   F = -t log det C - sum_i log s_i,   s_i = n_i . d - o_i - |C n_i|,
// by Newton steps with backtracking, t growing until the duality gap (lines / t) is negligible.
bool FitInscribedEllipse(const std::vector<RegionLine> & lines, const RegionEllipse & start, RegionEllipse & result)
{
  using Vector5 = Eigen::Matrix<double, 5, 1>;
  using Matrix5 = Eigen::Matrix<double, 5, 5>;
  if (lines.empty() || start.c11 <= 0.0 || start.CalculateDeterminant() <= 0.0 ||
    !(CalculateEllipseSlack(start, lines) > 0.0))
  {
    return false;
  }

  // F, and with derivatives its gradient and Hessian; false outside the domain.
  auto Evaluate = [&lines](const Vector5 & theta, double weight, double & value, Vector5 * gradient,
      Matrix5 * hessian) {
      const double c11 = theta(0);
      const double c12 = theta(1);
      const double c22 = theta(2);
      const double determinant = c11 * c22 - c12 * c12;
      if (!(c11 > 0.0) || !(determinant > 0.0)) {
        return false;
      }
      value = -weight * std::log(determinant);
      if (gradient) {
        const Eigen::Vector3d determinantGradient(c22, -2.0 * c12, c11);
        Eigen::Matrix3d determinantHessian;
        determinantHessian << 0.0, 0.0, 1.0, 0.0, -2.0, 0.0, 1.0, 0.0, 0.0;
        gradient->setZero();
        hessian->setZero();
        gradient->head<3>() = -weight * determinantGradient / determinant;
        hessian->topLeftCorner<3, 3>() = -weight * (determinantHessian / determinant -
          determinantGradient * determinantGradient.transpose() / (determinant * determinant));
      }
      for (const auto & line : lines) {
        const double nx = line.normal.x;
        const double ny = line.normal.y;
        const Eigen::Vector2d v(c11 * nx + c12 * ny, c12 * nx + c22 * ny);
        const double length = v.norm();
        const double slack = nx * theta(3) + ny * theta(4) - line.offset - length;
        if (!(slack > 0.0) || !(length > 0.0)) {
          return false;
        }
        value -= std::log(slack);
        if (gradient) {
          Eigen::Matrix<double, 2, 3> jacobian;   // dv / d(c11, c12, c22)
          jacobian << nx, ny, 0.0, 0.0, nx, ny;
          Vector5 slackGradient;
          slackGradient.head<3>() = -jacobian.transpose() * v / length;
          slackGradient(3) = nx;
          slackGradient(4) = ny;
          const Eigen::Matrix2d normHessian =
            (Eigen::Matrix2d::Identity() - v * v.transpose() / (length * length)) / length;
          *gradient -= slackGradient / slack;
          *hessian += slackGradient * slackGradient.transpose() / (slack * slack);
          hessian->topLeftCorner<3, 3>() += jacobian.transpose() * normHessian * jacobian / slack;
        }
      }
      return true;
    };

  Vector5 theta(start.c11, start.c12, start.c22, start.centre.x, start.centre.y);
  const double lineCount = static_cast<double>(lines.size());
  double weight = 1.0;
  for (int outer = 0; outer < 40; ++outer) {
    for (int inner = 0; inner < 80; ++inner) {
      double value = 0.0;
      Vector5 gradient;
      Matrix5 hessian;
      if (!Evaluate(theta, weight, value, &gradient, &hessian)) {
        return false;
      }
      const Eigen::LDLT<Matrix5> factor(hessian);
      if (factor.info() != Eigen::Success) {
        return false;
      }
      const Vector5 step = factor.solve(-gradient);
      const double decrement = -gradient.dot(step);
      if (!std::isfinite(decrement) || decrement < 2e-10) {
        break;
      }
      double size = 1.0;
      bool accepted = false;
      while (size > 1e-12) {
        const Vector5 candidate = theta + size * step;
        double candidateValue = 0.0;
        if (Evaluate(candidate, weight, candidateValue, nullptr, nullptr) &&
          candidateValue <= value - 0.25 * size * decrement)
        {
          theta = candidate;
          accepted = true;
          break;
        }
        size *= 0.5;
      }
      if (!accepted) {
        break;
      }
    }
    if (lineCount / weight < 1e-6) {
      break;
    }
    weight *= 8.0;
  }
  result = RegionEllipse{theta(0), theta(1), theta(2), {theta(3), theta(4)}};
  return true;
}

std::vector<Point2> ClipPolygon(std::vector<Point2> polygon, const std::vector<RegionLine> & lines)
{
  std::vector<Point2> clipped;
  for (const auto & line : lines) {
    clipped.clear();
    for (std::size_t index = 0; index < polygon.size(); ++index) {
      const Point2 & current = polygon[index];
      const Point2 & next = polygon[(index + 1) % polygon.size()];
      const double currentValue = line.Evaluate(current);
      const double nextValue = line.Evaluate(next);
      if (currentValue >= 0.0) {
        clipped.push_back(current);
      }
      if ((currentValue >= 0.0) != (nextValue >= 0.0)) {
        const double fraction = currentValue / (currentValue - nextValue);
        clipped.push_back({current.x + fraction * (next.x - current.x), current.y + fraction * (next.y - current.y)});
      }
    }
    polygon.swap(clipped);
    if (polygon.empty()) {
      break;
    }
  }
  return polygon;
}

// ===== FreeRegion ===================================================================================================

FreeRegion::FreeRegion(FreeRegionParams regionParams)
: params(regionParams)
{
  params.cellSize = std::max(0.01, params.cellSize);
  params.maxLines = std::max(4, params.maxLines);   // the rectangle always fits
  params.leaderSideSteps = std::max(0, params.leaderSideSteps);
  params.maxIterations = std::max(0, params.maxIterations);
  cells = std::max(8, static_cast<int>(std::lround(2.0 * params.windowHalfSize / params.cellSize)));
  halfSize = 0.5 * cells * params.cellSize;
  const auto cellCount = static_cast<std::size_t>(cells) * static_cast<std::size_t>(cells);
  const auto cornerCount = static_cast<std::size_t>(cells + 1) * static_cast<std::size_t>(cells + 1);
  occupied = std::make_unique<std::uint8_t[]>(cellCount);
  summedArea = std::make_unique<std::int32_t[]>(cornerCount);
  cornerMark = std::make_unique<std::uint8_t[]>(cornerCount);
  std::fill_n(occupied.get(), cellCount, 0);
  std::fill_n(summedArea.get(), cornerCount, 0);   // row 0 and column 0 stay 0
  obstaclePoints.reserve(cornerCount);
  order.reserve(cornerCount);
  lineScratch.reserve(static_cast<std::size_t>(params.maxLines));
  bestLines.reserve(static_cast<std::size_t>(params.maxLines));
  fitLines.reserve(static_cast<std::size_t>(params.maxLines) + 4);
  result.lines.reserve(static_cast<std::size_t>(params.maxLines));
  result.polygon.reserve(static_cast<std::size_t>(params.maxLines) + 8);
}

void FreeRegion::Reset()
{
  hasAnchor = false;
  hasRectangle = false;
  result = FreeRegionResult{};
}

Point2 FreeRegion::ToLocal(const Point2 & odomPoint) const
{
  const double offsetX = odomPoint.x - anchor.x;
  const double offsetY = odomPoint.y - anchor.y;
  return {cosine * offsetX + sine * offsetY, -sine * offsetX + cosine * offsetY};
}

Point2 FreeRegion::ToOdom(const Point2 & localPoint) const
{
  return {anchor.x + cosine * localPoint.x - sine * localPoint.y, anchor.y + sine * localPoint.x + cosine * localPoint.y};
}

void FreeRegion::UpdateAnchor(const Pose2 & robot, const std::optional<Point2> & leader)
{
  double desiredAngle = hasAnchor ? angle : robot.yaw;
  if (leader && IsFinite(*leader) && std::hypot(leader->x - robot.x, leader->y - robot.y) > MIN_LEADER_DISTANCE) {
    desiredAngle = std::atan2(leader->y - robot.y, leader->x - robot.x);
  }
  const bool move = !hasAnchor ||
    std::hypot(robot.x - anchor.x, robot.y - anchor.y) > params.reanchorDistance ||
    std::abs(WrapAngle(desiredAngle - angle)) > params.reanchorAngle;
  result.reanchored = move;
  if (!move) {
    return;
  }
  hasAnchor = true;
  anchor = {robot.x, robot.y};
  angle = desiredAngle;
  cosine = std::cos(angle);
  sine = std::sin(angle);
  ++anchorGeneration;
}

void FreeRegion::ClearDisc(const Point2 & centre, double radius)
{
  if (radius <= 0.0 || !IsFinite(centre)) {
    return;
  }
  const double cellSize = params.cellSize;
  const int column0 = std::max(0, static_cast<int>(std::floor((centre.x - radius + halfSize) / cellSize)));
  const int column1 = std::min(cells - 1, static_cast<int>(std::floor((centre.x + radius + halfSize) / cellSize)));
  const int row0 = std::max(0, static_cast<int>(std::floor((centre.y - radius + halfSize) / cellSize)));
  const int row1 = std::min(cells - 1, static_cast<int>(std::floor((centre.y + radius + halfSize) / cellSize)));
  for (int row = row0; row <= row1; ++row) {
    for (int column = column0; column <= column1; ++column) {
      const Point2 corner = GetCellCorner(column, row);
      if (std::hypot(corner.x + 0.5 * cellSize - centre.x, corner.y + 0.5 * cellSize - centre.y) <= radius) {
        occupied[Index(column, row)] = 0;
      }
    }
  }
}

// Copies the alive cells of the hit grid (odom axes) into the turned local grid, then the summed area table.
void FreeRegion::BuildLocalGrid(const RollingBitGrid & grid, const Point2 & robotLocal,
  const std::optional<Point2> & leaderLocal, const std::vector<Point2> & movingObstacles)
{
  const auto cellCount = static_cast<std::size_t>(cells) * static_cast<std::size_t>(cells);
  std::fill_n(occupied.get(), cellCount, 0);
  const double gridCell = grid.GetCellSize();
  const double localCell = params.cellSize;
  const int size = grid.GetSize();
  const std::int64_t originX = grid.GetOriginX();
  const std::int64_t originY = grid.GetOriginY();

  // Window columns / rows of the hit grid that can reach the turned local window.
  const double reach = halfSize * M_SQRT2 + gridCell;
  const auto ToColumn = [&](double x) {return static_cast<std::int64_t>(std::floor(x / gridCell)) - originX;};
  const auto ToRow = [&](double y) {return static_cast<std::int64_t>(std::floor(y / gridCell)) - originY;};
  const int columnMin = static_cast<int>(std::clamp<std::int64_t>(ToColumn(anchor.x - reach), 0, size));
  const int columnMax = static_cast<int>(std::clamp<std::int64_t>(ToColumn(anchor.x + reach), -1, size - 1));
  const int rowMin = static_cast<int>(std::clamp<std::int64_t>(ToRow(anchor.y - reach), 0, size));
  const int rowMax = static_cast<int>(std::clamp<std::int64_t>(ToRow(anchor.y + reach), -1, size - 1));

  // A hit cell marks the local cells under its centre and four points at +-0.25 cell: samples of a wall are then at
  // most ~0.07 m apart, so a turned one-cell wall stays closed, and walls grow by at most ~0.35 cell (at +-0.45 they
  // grew by a cell and took 0.2 m off a 0.85 m door).
  const double corner = 0.25 * gridCell;
  std::array<Point2, 4> cornerOffsets{};
  const double cornerSigns[4][2] = {{-1.0, -1.0}, {1.0, -1.0}, {1.0, 1.0}, {-1.0, 1.0}};
  for (int index = 0; index < 4; ++index) {
    const double offsetX = cornerSigns[index][0] * corner;
    const double offsetY = cornerSigns[index][1] * corner;
    cornerOffsets[index] = {cosine * offsetX + sine * offsetY, -sine * offsetX + cosine * offsetY};
  }
  const auto Mark = [&](double x, double y) {
      const int column = static_cast<int>(std::floor((x + halfSize) / localCell));
      const int row = static_cast<int>(std::floor((y + halfSize) / localCell));
      if (column >= 0 && column < cells && row >= 0 && row < cells) {
        occupied[Index(column, row)] = 1;
      }
    };
  for (int row = rowMin; row <= rowMax; ++row) {
    const std::uint64_t * bits = grid.GetAliveRow(row);
    const double centreY = (static_cast<double>(originY + row) + 0.5) * gridCell;
    for (int wordIndex = columnMin / 64; wordIndex <= columnMax / 64 && columnMin <= columnMax; ++wordIndex) {
      std::uint64_t word = bits[wordIndex];
      const int firstColumn = wordIndex * 64;
      if (columnMin > firstColumn) {
        word &= ~std::uint64_t{0} << (columnMin - firstColumn);
      }
      if (columnMax < firstColumn + 63) {
        word &= ~std::uint64_t{0} >> (63 - (columnMax - firstColumn));
      }
      while (word != 0) {
        const int column = firstColumn + std::countr_zero(word);
        word &= word - 1;
        const Point2 local = ToLocal({(static_cast<double>(originX + column) + 0.5) * gridCell, centreY});
        Mark(local.x, local.y);
        for (const auto & offset : cornerOffsets) {
          Mark(local.x + offset.x, local.y + offset.y);
        }
      }
    }
  }

  // The robot's own body and the leader are not obstacles.
  ClearDisc(robotLocal, params.robotClearRadius);
  if (leaderLocal) {
    ClearDisc(*leaderLocal, params.leaderClearRadius);
  }
  // Moving obstacles are the MPC's (predicted along their velocity), not the region's.
  for (const auto & obstacle : movingObstacles) {
    if (IsFinite(obstacle)) {
      ClearDisc(ToLocal(obstacle), params.movingClearRadius);
    }
  }

  // Summed area table: entry (row, column) = occupied cells in rows < row, columns < column.
  const auto stride = static_cast<std::size_t>(cells + 1);
  std::size_t count = 0;
  for (int row = 0; row < cells; ++row) {
    std::int32_t rowSum = 0;
    for (int column = 0; column < cells; ++column) {
      rowSum += occupied[Index(column, row)];
      summedArea[(row + 1) * stride + column + 1] = summedArea[row * stride + column + 1] + rowSum;
    }
    count += static_cast<std::size_t>(rowSum);
  }
  result.occupiedCells = count;
}

int FreeRegion::CountOccupied(int column0, int column1, int row0, int row1) const
{
  const auto stride = static_cast<std::size_t>(cells + 1);
  const auto At = [&](int row, int column) {return summedArea[row * stride + column];};
  return At(row1 + 1, column1 + 1) - At(row0, column1 + 1) - At(row1 + 1, column0) + At(row0, column0);
}

// Last tick's rectangle in the current local grid (the same cells while the anchor stayed, else the cells around its
// odom corners), widened to hold the robot's cell and clamped to the window and the reach.
FreeRegion::Rectangle FreeRegion::MakeWarmStart(int robotColumn, int robotRow) const
{
  Rectangle rectangle{robotColumn, robotColumn, robotRow, robotRow};
  if (!hasRectangle) {
    return rectangle;
  }
  if (lastRectangleGeneration == anchorGeneration) {
    rectangle = lastRectangle;
  } else {
    double minX = std::numeric_limits<double>::infinity();
    double maxX = -minX;
    double minY = minX;
    double maxY = -minX;
    for (const auto & odomCorner : lastRectangleOdom) {
      const Point2 local = ToLocal(odomCorner);
      minX = std::min(minX, local.x);
      maxX = std::max(maxX, local.x);
      minY = std::min(minY, local.y);
      maxY = std::max(maxY, local.y);
    }
    rectangle.column0 = static_cast<int>(std::lround((minX + halfSize) / params.cellSize));
    rectangle.column1 = static_cast<int>(std::lround((maxX + halfSize) / params.cellSize)) - 1;
    rectangle.row0 = static_cast<int>(std::lround((minY + halfSize) / params.cellSize));
    rectangle.row1 = static_cast<int>(std::lround((maxY + halfSize) / params.cellSize)) - 1;
  }
  const int reach = static_cast<int>(std::floor(params.maxRectangleReach / params.cellSize));
  rectangle.column0 = std::clamp(rectangle.column0, std::max(0, robotColumn - reach), robotColumn);
  rectangle.column1 = std::clamp(rectangle.column1, robotColumn, std::min(cells - 1, robotColumn + reach));
  rectangle.row0 = std::clamp(rectangle.row0, std::max(0, robotRow - reach), robotRow);
  rectangle.row1 = std::clamp(rectangle.row1, robotRow, std::min(cells - 1, robotRow + reach));
  return rectangle;
}

// Moves sides in until no occupied cell is left: each time the side with the most occupied cells in its edge row
// (ties: back, right, left, front, so the leader side is kept longest), never past the robot's cell.
void FreeRegion::ShrinkUntilFree(Rectangle & rectangle, int robotColumn, int robotRow) const
{
  while (CountOccupied(rectangle) > 0) {
    int bestSide = -1;
    int bestCount = -1;
    for (const int side : {SIDE_BACK, SIDE_RIGHT, SIDE_LEFT, SIDE_FRONT}) {
      int count = -1;
      if (side == SIDE_FRONT && rectangle.column1 > robotColumn) {
        count = CountOccupied(rectangle.column1, rectangle.column1, rectangle.row0, rectangle.row1);
      } else if (side == SIDE_BACK && rectangle.column0 < robotColumn) {
        count = CountOccupied(rectangle.column0, rectangle.column0, rectangle.row0, rectangle.row1);
      } else if (side == SIDE_LEFT && rectangle.row1 > robotRow) {
        count = CountOccupied(rectangle.column0, rectangle.column1, rectangle.row1, rectangle.row1);
      } else if (side == SIDE_RIGHT && rectangle.row0 < robotRow) {
        count = CountOccupied(rectangle.column0, rectangle.column1, rectangle.row0, rectangle.row0);
      }
      if (count > bestCount) {
        bestCount = count;
        bestSide = side;
      }
    }
    switch (bestSide) {
      case SIDE_FRONT: --rectangle.column1; break;
      case SIDE_BACK: ++rectangle.column0; break;
      case SIDE_LEFT: --rectangle.row1; break;
      case SIDE_RIGHT: ++rectangle.row0; break;
      default: return;   // only the robot's cell is left (kept free by Update)
    }
  }
}

// Pushes one side out by one cell if the new row is inside the window and the reach and holds no occupied cell.
bool FreeRegion::TryPush(Rectangle & rectangle, int side, int robotColumn, int robotRow) const
{
  const int reach = static_cast<int>(std::floor(params.maxRectangleReach / params.cellSize));
  switch (side) {
    case SIDE_FRONT: {
        const int column = rectangle.column1 + 1;
        if (column >= cells || column - robotColumn > reach ||
          CountOccupied(column, column, rectangle.row0, rectangle.row1) > 0)
        {
          return false;
        }
        rectangle.column1 = column;
        return true;
      }
    case SIDE_BACK: {
        const int column = rectangle.column0 - 1;
        if (column < 0 || robotColumn - column > reach ||
          CountOccupied(column, column, rectangle.row0, rectangle.row1) > 0)
        {
          return false;
        }
        rectangle.column0 = column;
        return true;
      }
    case SIDE_LEFT: {
        const int row = rectangle.row1 + 1;
        if (row >= cells || row - robotRow > reach ||
          CountOccupied(rectangle.column0, rectangle.column1, row, row) > 0)
        {
          return false;
        }
        rectangle.row1 = row;
        return true;
      }
    default: {
        const int row = rectangle.row0 - 1;
        if (row < 0 || robotRow - row > reach ||
          CountOccupied(rectangle.column0, rectangle.column1, row, row) > 0)
        {
          return false;
        }
        rectangle.row0 = row;
        return true;
      }
  }
}

// Corners of the occupied cells that touch a free cell (4-neighbours inside the window), each corner once.
void FreeRegion::CollectObstaclePoints()
{
  const auto stride = static_cast<std::size_t>(cells + 1);
  std::fill_n(cornerMark.get(), stride * stride, 0);
  obstaclePoints.clear();
  for (int row = 0; row < cells; ++row) {
    for (int column = 0; column < cells; ++column) {
      if (!occupied[Index(column, row)]) {
        continue;
      }
      const bool frontier =
        (column > 0 && !occupied[Index(column - 1, row)]) ||
        (column < cells - 1 && !occupied[Index(column + 1, row)]) ||
        (row > 0 && !occupied[Index(column, row - 1)]) ||
        (row < cells - 1 && !occupied[Index(column, row + 1)]);
      if (!frontier) {
        continue;
      }
      for (int cornerRow = row; cornerRow <= row + 1; ++cornerRow) {
        for (int cornerColumn = column; cornerColumn <= column + 1; ++cornerColumn) {
          std::uint8_t & mark = cornerMark[cornerRow * stride + cornerColumn];
          if (!mark) {
            mark = 1;
            obstaclePoints.push_back(GetCellCorner(cornerColumn, cornerRow));
          }
        }
      }
    }
  }
  result.obstaclePoints = obstaclePoints.size();
}

// IRIS separating lines: nearest point first (ellipse metric); a point a line already excludes is skipped.
FreeRegion::Separation FreeRegion::FindSeparatingLines(const RegionEllipse & ellipse, const Point2 & robotLocal,
  std::vector<RegionLine> & lines)
{
  lines.clear();
  const double determinant = ellipse.CalculateDeterminant();
  if (!(determinant > 0.0)) {
    return Separation::CONFLICT;
  }
  // C^-1 (symmetric)
  const double inverse11 = ellipse.c22 / determinant;
  const double inverse12 = -ellipse.c12 / determinant;
  const double inverse22 = ellipse.c11 / determinant;
  order.clear();
  for (std::size_t index = 0; index < obstaclePoints.size(); ++index) {
    const double offsetX = obstaclePoints[index].x - ellipse.centre.x;
    const double offsetY = obstaclePoints[index].y - ellipse.centre.y;
    const double ux = inverse11 * offsetX + inverse12 * offsetY;
    const double uy = inverse12 * offsetX + inverse22 * offsetY;
    order.emplace_back(ux * ux + uy * uy, static_cast<std::uint32_t>(index));
  }
  std::sort(order.begin(), order.end());
  for (const auto & [distanceSquared, index] : order) {
    const Point2 & point = obstaclePoints[index];
    bool excluded = false;
    for (const auto & line : lines) {
      if (line.Evaluate(point) <= 1e-9) {
        excluded = true;
        break;
      }
    }
    if (excluded) {
      continue;
    }
    if (static_cast<int>(lines.size()) >= params.maxLines) {
      return Separation::OUT_OF_LINES;
    }
    // Outward normal of the grown ellipse at the point: C^-2 (point - centre).
    const double offsetX = point.x - ellipse.centre.x;
    const double offsetY = point.y - ellipse.centre.y;
    const double ux = inverse11 * offsetX + inverse12 * offsetY;
    const double uy = inverse12 * offsetX + inverse22 * offsetY;
    double normalX = -(inverse11 * ux + inverse12 * uy);
    double normalY = -(inverse12 * ux + inverse22 * uy);
    double length = std::hypot(normalX, normalY);
    RegionLine line;
    if (length > 1e-12) {
      line.normal = {normalX / length, normalY / length};
      line.offset = line.normal.x * point.x + line.normal.y * point.y;
    }
    // Containment: the robot, the rectangle and (line of sight) the leader must stay inside. If the tangent line cuts
    // them, the line through the point is turned as little as possible: the best normal is the tangent one or an end
    // of the range of normals that keep them all (perpendicular to point -> corner or point -> leader, or point ->
    // robot).
    // While the leader is held, every line must also leave the robot leaderMinRobotSlack: a line of sight that only
    // fits by passing the robot within its own body (an obstacle corner next to the line) counts as blocked.
    const double robotSlack = leaderContainment ? std::max(MIN_ROBOT_SLACK, params.leaderMinRobotSlack) : MIN_ROBOT_SLACK;
    const auto Keeps = [&](const Point2 & normal) {
        if (normal.x * (robotLocal.x - point.x) + normal.y * (robotLocal.y - point.y) < robotSlack) {
          return false;
        }
        if (leaderContainment &&
          normal.x * (leaderContainment->x - point.x) + normal.y * (leaderContainment->y - point.y) < -1e-9)
        {
          return false;
        }
        for (const auto & corner : containmentCorners) {
          if (normal.x * (corner.x - point.x) + normal.y * (corner.y - point.y) < -1e-9) {
            return false;
          }
        }
        return true;
      };
    if (!(length > 1e-12) || !Keeps(line.normal)) {
      const Point2 desired = length > 1e-12 ? line.normal : Point2{0.0, 0.0};
      bool found = false;
      double bestDot = -std::numeric_limits<double>::infinity();
      const auto Try = [&](double x, double y) {
          const double norm = std::hypot(x, y);
          if (norm < 1e-12) {
            return;
          }
          const Point2 candidate{x / norm, y / norm};
          const double dot = candidate.x * desired.x + candidate.y * desired.y;
          if (dot > bestDot && Keeps(candidate)) {
            bestDot = dot;
            line.normal = candidate;
            found = true;
          }
        };
      Try(robotLocal.x - point.x, robotLocal.y - point.y);
      for (const auto & corner : containmentCorners) {
        const double towardX = corner.x - point.x;
        const double towardY = corner.y - point.y;
        Try(-towardY, towardX);
        Try(towardY, -towardX);
      }
      if (leaderContainment) {
        const double towardX = leaderContainment->x - point.x;
        const double towardY = leaderContainment->y - point.y;
        Try(-towardY, towardX);
        Try(towardY, -towardX);
      }
      if (!found) {
        // The point lies among the rectangle, the robot (and the leader): no line separates it. With the leader, the
        // point blocks the line of sight.
        return Separation::CONFLICT;
      }
      line.offset = line.normal.x * point.x + line.normal.y * point.y;
    }
    lines.push_back(line);
  }
  return Separation::SEPARATED;
}

// A start for the ellipse fit strictly inside the lines: the last ellipse, shrunk if needed, else a circle around
// the robot (a zero ellipse when there is no room: the fit then fails).
RegionEllipse FreeRegion::MakeStartEllipse(const RegionEllipse & previous, const std::vector<RegionLine> & lines,
  const Point2 & robotLocal) const
{
  for (const double scale : {0.97, 0.8, 0.5, 0.25, 0.1}) {
    const RegionEllipse candidate = ScaleEllipse(previous, scale);
    if (CalculateEllipseSlack(candidate, lines) > 1e-9) {
      return candidate;
    }
  }
  double slack = std::numeric_limits<double>::infinity();
  for (const auto & line : lines) {
    slack = std::min(slack, line.Evaluate(robotLocal));
  }
  RegionEllipse circle;
  circle.centre = robotLocal;
  if (slack > 2e-4) {
    circle.c11 = circle.c22 = 0.5 * slack;
  }
  return circle;
}

std::vector<RegionLine> FreeRegion::MakeRectangleLines(const Rectangle & rectangle) const
{
  const Point2 low = GetCellCorner(rectangle.column0, rectangle.row0);
  const Point2 high = GetCellCorner(rectangle.column1 + 1, rectangle.row1 + 1);
  return {
    RegionLine{{-1.0, 0.0}, -high.x},   // front: x <= high.x
    RegionLine{{0.0, -1.0}, -high.y},   // left
    RegionLine{{1.0, 0.0}, low.x},      // back: x >= low.x
    RegionLine{{0.0, 1.0}, low.y},      // right
  };
}

std::vector<RegionLine> FreeRegion::MakeWindowLines() const
{
  return {
    RegionLine{{-1.0, 0.0}, -halfSize},
    RegionLine{{0.0, -1.0}, -halfSize},
    RegionLine{{1.0, 0.0}, -halfSize},
    RegionLine{{0.0, 1.0}, -halfSize},
  };
}

const FreeRegionResult & FreeRegion::Update(const RollingBitGrid & grid, const Pose2 & robot,
  const std::optional<Point2> & leader, const std::vector<Point2> & movingObstacles)
{
  const auto startTime = std::chrono::steady_clock::now();
  UpdateAnchor(robot, leader);
  const Point2 robotLocal = ToLocal({robot.x, robot.y});
  std::optional<Point2> leaderLocal;
  if (leader && IsFinite(*leader)) {
    leaderLocal = ToLocal(*leader);
  }

  leaderContainment.reset();

  // 1. Local grid
  BuildLocalGrid(grid, robotLocal, leaderLocal, movingObstacles);
  const int robotColumn = static_cast<int>(std::floor((robotLocal.x + halfSize) / params.cellSize));
  const int robotRow = static_cast<int>(std::floor((robotLocal.y + halfSize) / params.cellSize));
  if (robotColumn < 0 || robotColumn >= cells || robotRow < 0 || robotRow >= cells) {
    result.valid = false;   // cannot happen while reanchorDistance < windowHalfSize
    return result;
  }
  if (occupied[Index(robotColumn, robotRow)]) {
    // The robot's own cell (robotClearRadius 0): it is never an obstacle. Rebuild the table around it.
    occupied[Index(robotColumn, robotRow)] = 0;
    const auto stride = static_cast<std::size_t>(cells + 1);
    for (int row = robotRow + 1; row <= cells; ++row) {
      for (int column = robotColumn + 1; column <= cells; ++column) {
        --summedArea[row * stride + column];
      }
    }
    --result.occupiedCells;
  }

  // 2. Rectangle: warm start, made free, then grown (leader side first). The warm start is kept only while it
  // reaches as far towards the leader as the robot's own row does: a rectangle that grew as wide as a room would
  // otherwise keep its front against the wall next to a door forever.
  Rectangle rectangle = MakeWarmStart(robotColumn, robotRow);
  ShrinkUntilFree(rectangle, robotColumn, robotRow);
  Rectangle strip{robotColumn, robotColumn, robotRow, robotRow};
  while (TryPush(strip, SIDE_FRONT, robotColumn, robotRow)) {}
  if (rectangle.column1 < strip.column1) {
    rectangle = Rectangle{robotColumn, robotColumn, robotRow, robotRow};
  }
  std::array<bool, 4> blocked{};
  while (!(blocked[0] && blocked[1] && blocked[2] && blocked[3])) {
    for (int side = 0; side < 4; ++side) {
      // leaderSideSteps 0: the leader side grows until it is blocked before the others start.
      const int steps = side != SIDE_FRONT ? 1 : (params.leaderSideSteps > 0 ? params.leaderSideSteps : cells);
      for (int step = 0; step < steps && !blocked[side]; ++step) {
        blocked[side] = !TryPush(rectangle, side, robotColumn, robotRow);
      }
    }
  }
  hasRectangle = true;
  lastRectangle = rectangle;
  lastRectangleGeneration = anchorGeneration;
  const Point2 low = GetCellCorner(rectangle.column0, rectangle.row0);
  const Point2 high = GetCellCorner(rectangle.column1 + 1, rectangle.row1 + 1);
  const std::array<Point2, 4> rectangleLocal{Point2{low.x, low.y}, Point2{high.x, low.y}, Point2{high.x, high.y},
    Point2{low.x, high.y}};

  // 3. IRIS from the rectangle's inscribed ellipse. The rectangle (pulled in a little, so the obstacle corners on its
  // edges stay outside) must stay inside every region, so the reach it found towards the leader is kept.
  constexpr double CONTAINMENT_INSET = 0.02;
  containmentCorners = {Point2{low.x + CONTAINMENT_INSET, low.y + CONTAINMENT_INSET},
    Point2{high.x - CONTAINMENT_INSET, low.y + CONTAINMENT_INSET},
    Point2{high.x - CONTAINMENT_INSET, high.y - CONTAINMENT_INSET},
    Point2{low.x + CONTAINMENT_INSET, high.y - CONTAINMENT_INSET}};
  CollectObstaclePoints();
  const std::vector<RegionLine> windowLines = MakeWindowLines();
  RegionEllipse ellipse;
  ellipse.centre = {0.5 * (low.x + high.x), 0.5 * (low.y + high.y)};
  ellipse.c11 = 0.5 * (high.x - low.x);
  ellipse.c22 = 0.5 * (high.y - low.y);
  // Line of sight: the leader is a containment point too, so the region holds the whole segment robot -> leader
  // (convex) and the view stays clear wherever the MPC keeps the robot inside. A leader outside the window is pulled
  // in along that segment. If an obstacle already blocks the segment no region can hold both: IRIS runs again
  // without the leader.
  leaderContainment.reset();
  if (params.keepLeaderInside && leaderLocal) {
    // Largest fraction f of robot -> leader that stays within the window (less a cell).
    const double limit = halfSize - params.cellSize;
    const double deltaX = leaderLocal->x - robotLocal.x;
    const double deltaY = leaderLocal->y - robotLocal.y;
    double fraction = 1.0;
    if (deltaX > 1e-9) {fraction = std::min(fraction, (limit - robotLocal.x) / deltaX);}
    if (deltaX < -1e-9) {fraction = std::min(fraction, (-limit - robotLocal.x) / deltaX);}
    if (deltaY > 1e-9) {fraction = std::min(fraction, (limit - robotLocal.y) / deltaY);}
    if (deltaY < -1e-9) {fraction = std::min(fraction, (-limit - robotLocal.y) / deltaY);}
    fraction = std::clamp(fraction, 0.0, 1.0);
    leaderContainment = Point2{robotLocal.x + fraction * deltaX, robotLocal.y + fraction * deltaY};
  }
  const RegionEllipse startEllipse = ellipse;
  const auto RunIris = [&]() {
      ellipse = startEllipse;
      bestLines = MakeRectangleLines(rectangle);
      result.iterations = 0;
      result.ranOutOfLines = false;
      double area = ellipse.CalculateArea();
      for (int iteration = 1; iteration <= params.maxIterations; ++iteration) {
        const Separation separation = FindSeparatingLines(ellipse, robotLocal, lineScratch);
        if (separation == Separation::CONFLICT && iteration == 1) {
          return false;
        }
        if (separation != Separation::SEPARATED) {
          result.ranOutOfLines = separation == Separation::OUT_OF_LINES;
          break;
        }
        bestLines = lineScratch;
        result.iterations = iteration;
        fitLines = lineScratch;
        fitLines.insert(fitLines.end(), windowLines.begin(), windowLines.end());
        RegionEllipse next;
        if (!FitInscribedEllipse(fitLines, MakeStartEllipse(ellipse, fitLines, robotLocal), next)) {
          break;
        }
        const double nextArea = next.CalculateArea();
        const double gain = area > 0.0 ? (nextArea - area) / area : 1.0;
        ellipse = next;
        area = nextArea;
        if (gain < params.minAreaGain) {
          break;
        }
      }
      return true;
    };
  if (!RunIris() && leaderContainment) {
    leaderContainment.reset();
    RunIris();
  }
  // Whether the published region holds the leader (and with it the line of sight).
  result.leaderInside = false;
  if (leaderLocal) {
    result.leaderInside = true;
    for (const auto & line : bestLines) {
      if (line.Evaluate(*leaderLocal) < -1e-6) {
        result.leaderInside = false;
        break;
      }
    }
  }

  // Back to odom: n_odom = R n, offset_odom = offset + n_odom . anchor.
  result.lines.clear();
  for (const auto & line : bestLines) {
    RegionLine odomLine;
    odomLine.normal = {cosine * line.normal.x - sine * line.normal.y, sine * line.normal.x + cosine * line.normal.y};
    odomLine.offset = line.offset + odomLine.normal.x * anchor.x + odomLine.normal.y * anchor.y;
    result.lines.push_back(odomLine);
  }
  std::vector<Point2> polygon = ClipPolygon({{-halfSize, -halfSize}, {halfSize, -halfSize}, {halfSize, halfSize},
      {-halfSize, halfSize}}, bestLines);
  result.polygon.clear();
  for (const auto & point : polygon) {
    result.polygon.push_back(ToOdom(point));
  }
  for (int index = 0; index < 4; ++index) {
    result.rectangle[index] = ToOdom(rectangleLocal[index]);
  }
  lastRectangleOdom = result.rectangle;
  // C_odom = R C R^T
  const double a = ellipse.c11;
  const double b = ellipse.c12;
  const double d = ellipse.c22;
  result.ellipse.centre = ToOdom(ellipse.centre);
  result.ellipse.c11 = cosine * cosine * a - 2.0 * cosine * sine * b + sine * sine * d;
  result.ellipse.c12 = cosine * sine * (a - d) + (cosine * cosine - sine * sine) * b;
  result.ellipse.c22 = sine * sine * a + 2.0 * cosine * sine * b + cosine * cosine * d;
  result.valid = true;
  result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - startTime).count();
  return result;
}

}  // namespace region_nav
