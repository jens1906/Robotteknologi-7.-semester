#include "leader_search/grid.hpp"

namespace leader_search {

void Grid::carve(const Params& p, Arena& a) {
  // Round window of radius R: W = 2 ceil(R / r) cells across; 0 = square window_cells.
  const int32_t w = p.window_radius > 0.0f
                        ? 2 * static_cast<int32_t>(std::ceil(p.window_radius / p.resolution))
                        : p.window_cells;
  carve(w, p.resolution, p.window_radius, a);
}

void Grid::carve_coarse(const Grid& fine, int factor, Arena& a) {
  const float rc = fine.r * factor;
  if (fine.radius > 0.0f) {
    const float rad = fine.radius + rc;
    carve(2 * static_cast<int32_t>(std::ceil(rad / rc)), rc, rad, a);
  } else {
    carve(2 * ((fine.W + 2 * factor - 1) / (2 * factor)) + 2, rc, 0.0f, a);
  }
}

void Grid::carve(int32_t w, float res, float window_radius, Arena& a) {
  W = w;
  N = W * W;
  NS = N * kHeadings;
  r = res;
  radius = window_radius;
  inside = a.alloc<uint8_t>(N);
  leave = a.alloc<uint8_t>(N);
  row_lo = a.alloc<int32_t>(W);
  row_hi = a.alloc<int32_t>(W);
}

void Grid::setup() {
  // Round window mask, fixed in window cells (the robot is always in cell (W/2, W/2)).
  for (int c = 0; c < N; ++c) {
    const float dx = (c % W - W / 2) * r, dy = (c / W - W / 2) * r;
    inside[c] = radius <= 0.0f || std::hypot(dx, dy) <= radius;
  }
  // The inside cells of a row are one run (a disc, or the whole square row).
  for (int y = 0; y < W; ++y) {
    row_lo[y] = W;
    row_hi[y] = -1;
    for (int x = 0; x < W; ++x)
      if (inside[y * W + x]) row_lo[y] = std::min(row_lo[y], x), row_hi[y] = std::max(row_hi[y], x);
  }
  // Headings that leave the window from each cell (fixed in window cells).
  for (int c = 0; c < N; ++c) {
    const int x = c % W, y = c / W;
    uint8_t l = 0;
    for (int h = 0; h < kHeadings; ++h)
      if (!in_window(x + kDX[h], y + kDY[h])) l |= 1u << h;
    leave[c] = l;
  }
}

int32_t Grid::cell_of(Vec2 q) const {
  const int x = static_cast<int>(std::floor(q.x / r)) - ox;
  const int y = static_cast<int>(std::floor(q.y / r)) - oy;
  if (!in_window(x, y)) return -1;
  return y * W + x;
}

// Nearest point inside the window (square, then round), for points that fall outside it.
Vec2 Grid::clamp_into_window(Vec2 q) const {
  const Vec2 o = origin();
  q.x = std::min(std::max(q.x, o.x + 0.5f * r), o.x + (W - 0.5f) * r);
  q.y = std::min(std::max(q.y, o.y + 0.5f * r), o.y + (W - 0.5f) * r);
  if (radius > 0.0f) {
    const Vec2 cc = centre(centre_cell());
    const float d = dist(q, cc), rmax = radius - r;
    if (d > rmax) q = Vec2{cc.x + (q.x - cc.x) * rmax / d, cc.y + (q.y - cc.y) * rmax / d};
  }
  return q;
}

}  // namespace leader_search
