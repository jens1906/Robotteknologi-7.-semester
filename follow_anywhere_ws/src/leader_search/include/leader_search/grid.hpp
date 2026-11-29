// Window geometry shared by every component: a W x W grid of cells of size r, axis-aligned with
// odom, centred on the robot with whole-cell shifts. With window_radius > 0 only the cells within
// that radius of the centre cell are in the window. Cell index c = y * W + x; heading 0 = +x,
// counter-clockwise in 45 degree steps; state index of (c, h) = c * 8 + h.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "leader_search/arena.hpp"
#include "leader_search/params.hpp"
#include "leader_search/types.hpp"

namespace leader_search {

constexpr float kPi = 3.14159265358979f;
constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kNegInf = -std::numeric_limits<float>::infinity();
constexpr float kDTheta = kPi / 4.0f;  // heading spacing, 45 degrees
// d(h): cell offset of heading h (0 = +x, counter-clockwise).
constexpr int kDX[kHeadings] = {1, 1, 0, -1, -1, -1, 0, 1};
constexpr int kDY[kHeadings] = {0, 1, 1, 1, 0, -1, -1, -1};

inline float wrap(float a) { return std::remainder(a, 2.0f * kPi); }
inline float safe_log(float x) { return x > 0.0f ? std::log(x) : kNegInf; }
inline int hm1(int h) { return (h + kHeadings - 1) % kHeadings; }
inline int hp1(int h) { return (h + 1) % kHeadings; }
inline float dist(Vec2 a, Vec2 b) { return std::hypot(a.x - b.x, a.y - b.y); }
inline Vec2 xy(const Pose2& p) { return {p.x, p.y}; }

// Inclusive rectangle of window cells; x0 > x1 = empty. Used as the support of a buffer: outside
// it the buffer holds its neutral value (0 or -inf), so passes can skip it.
struct CellBox {
  int32_t x0 = 0, y0 = 0, x1 = -1, y1 = -1;
  bool empty() const { return x0 > x1 || y0 > y1; }
};

inline CellBox unite(const CellBox& a, const CellBox& b) {
  if (a.empty()) return b;
  if (b.empty()) return a;
  return {std::min(a.x0, b.x0), std::min(a.y0, b.y0), std::max(a.x1, b.x1), std::max(a.y1, b.y1)};
}

// Grows a CellBox over the cells where a pass wrote something non-neutral (order-independent).
struct BoxAcc {
  int x0 = 1 << 30, y0 = 1 << 30, x1 = -1, y1 = -1;
  void add(int x, int y) {
    x0 = std::min(x0, x);
    y0 = std::min(y0, y);
    x1 = std::max(x1, x);
    y1 = std::max(y1, y);
  }
  CellBox box() const { return x1 < 0 ? CellBox{} : CellBox{x0, y0, x1, y1}; }
};

// Visits the cells of segment (x0,y0) -> (x1,y1), in window cell coordinates (Amanatides-Woo).
// Stops when f(cell) returns false or the segment leaves the W x W window.
template <class F>
void traverse(float x0, float y0, float x1, float y1, int W, F&& f) {
  int ix = static_cast<int>(std::floor(x0)), iy = static_cast<int>(std::floor(y0));
  const int ex = static_cast<int>(std::floor(x1)), ey = static_cast<int>(std::floor(y1));
  const float dx = x1 - x0, dy = y1 - y0;
  const int sx = dx > 0.0f ? 1 : -1, sy = dy > 0.0f ? 1 : -1;
  const float tdx = dx != 0.0f ? std::fabs(1.0f / dx) : kInf;
  const float tdy = dy != 0.0f ? std::fabs(1.0f / dy) : kInf;
  float tmx = dx != 0.0f ? (dx > 0.0f ? (ix + 1 - x0) : (x0 - ix)) * tdx : kInf;
  float tmy = dy != 0.0f ? (dy > 0.0f ? (iy + 1 - y0) : (y0 - iy)) * tdy : kInf;
  const int n = std::abs(ex - ix) + std::abs(ey - iy);
  for (int i = 0;; ++i) {
    if (ix < 0 || iy < 0 || ix >= W || iy >= W) return;
    if (!f(iy * W + ix)) return;
    if (i >= n) return;
    if (tmx < tmy) {
      tmx += tdx;
      ix += sx;
    } else {
      tmy += tdy;
      iy += sy;
    }
  }
}

class Grid {
 public:
  void carve(const Params& p, Arena& a);  // the search window, sizes from p
  // A grid of cells `factor` times larger that covers the fine window (one cell of margin).
  void carve_coarse(const Grid& fine, int factor, Arena& a);
  void carve(int32_t w, float res, float window_radius, Arena& a);
  void setup();  // fills the fixed masks (after the real carve)

  int32_t W = 0, N = 0, NS = 0;  // side, cells, heading states (N * 8)
  float r = 0.0f;
  float radius = 0.0f;           // window_radius (0 = square)
  int32_t ox = 0, oy = 0;        // window origin in whole cells of the odom grid
  Span<uint8_t> inside;          // 1 = cell inside the round window
  Span<uint8_t> leave;           // bit h = c + d(h) is off the window (fixed in window cells)
  Span<int32_t> row_lo, row_hi;  // inside cells of row y: x in [row_lo[y], row_hi[y]] (one run)

  // Debug / test switches shared by every pass.
  const int32_t* order = nullptr;  // iterate cells in this permutation (nullptr = natural)
  bool skips = true;               // false: passes run over the whole window

  // Geometry.
  Vec2 origin() const { return {ox * r, oy * r}; }  // outer corner of cell (0, 0)
  Vec2 to_grid(Vec2 q) const { return {q.x / r - ox, q.y / r - oy}; }  // window cell units
  Vec2 centre(int32_t c) const { return {(ox + c % W + 0.5f) * r, (oy + c / W + 0.5f) * r}; }
  int32_t centre_cell() const { return (W / 2) * W + W / 2; }
  bool in_square(int x, int y) const { return x >= 0 && y >= 0 && x < W && y < W; }
  bool in_window(int x, int y) const { return in_square(x, y) && inside[y * W + x]; }
  int32_t cell_of(Vec2 q) const;     // -1 outside (also outside the round window)
  Vec2 clamp_into_window(Vec2 q) const;
  // Window origin that puts the robot in the centre cell.
  int32_t origin_x_for(const Pose2& robot) const {
    return static_cast<int32_t>(std::floor(robot.x / r)) - W / 2;
  }
  int32_t origin_y_for(const Pose2& robot) const {
    return static_cast<int32_t>(std::floor(robot.y / r)) - W / 2;
  }
  void centre_on(const Pose2& robot) {
    ox = origin_x_for(robot);
    oy = origin_y_for(robot);
  }

  // f(y, xa, xb): the inside run of every row of b (row loops that vectorise across cells).
  template <class F>
  void for_rows(const CellBox& b, F&& f) const {
    if (b.empty()) return;
    for (int y = b.y0; y <= b.y1; ++y) {
      const int xa = std::max(b.x0, row_lo[y]), xb = std::min(b.x1, row_hi[y]);
      if (xa <= xb) f(y, xa, xb);
    }
  }

  // Boxes.
  CellBox full() const { return CellBox{0, 0, W - 1, W - 1}; }
  CellBox expand(const CellBox& b, int k) const {
    if (b.empty()) return b;
    return {std::max(0, b.x0 - k), std::max(0, b.y0 - k), std::min(W - 1, b.x1 + k),
            std::min(W - 1, b.y1 + k)};
  }
  CellBox region(const CellBox& b) const { return skips ? b : full(); }

  // f(c, x, y) over the window cells in r: row by row, or in the test permutation (order).
  template <class F>
  void for_cells(const CellBox& b, F&& f) const {
    if (b.empty()) return;
    if (order) {
      for (int i = 0; i < N; ++i) {
        const int c = order[i], x = c % W, y = c / W;
        if (x < b.x0 || x > b.x1 || y < b.y0 || y > b.y1 || !inside[c]) continue;
        f(c, x, y);
      }
      return;
    }
    for (int y = b.y0; y <= b.y1; ++y)
      for (int x = b.x0; x <= b.x1; ++x)
        if (inside[y * W + x]) f(y * W + x, x, y);
  }
  // f(c, x, y) for every cell of b, row by row (reductions: fixed order, outside cells neutral).
  template <class F>
  void for_box(const CellBox& b, F&& f) const {
    for (int y = b.y0; y <= b.y1; ++y)
      for (int x = b.x0; x <= b.x1; ++x) f(y * W + x, x, y);
  }
};

}  // namespace leader_search
