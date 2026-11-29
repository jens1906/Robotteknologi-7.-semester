#include "leader_search/occupancy.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace leader_search {

void OccupancyMap::carve(const Grid& g, Arena& a) {
  g_ = &g;
  lodds_ = a.alloc<float>(g.N);
  occ_ = a.alloc<uint8_t>(g.N);
  scratch_ = a.alloc<uint8_t>(g.N);
  pad_ = g.W + 1;
  open32_ = a.alloc<int32_t>(g.N + 2 * pad_);
  leave32_ = a.alloc<int32_t>(g.N + 2 * pad_);
  inv_open_ = a.alloc<float>(g.N);
  has_open_ = a.alloc<float>(g.N);
}

void OccupancyMap::configure(const Params& p) {
  l_hit_ = p.occ_l_hit;
  l_miss_ = p.occ_l_miss;
  l_min_ = p.occ_l_min;
  l_max_ = p.occ_l_max;
  l_occ_ = p.occ_l_occ;
  l_free_ = p.occ_l_free;
  decay_ = p.occ_decay;
  free_inf_ = p.occ_free_inf;
  stride_ = p.occ_ray_stride;
}

void OccupancyMap::reset() {
  lodds_.fill(0.0f);
  occ_.fill(kUnknown);
  close_edges();
  last_seq_ = 0;
  ++version_;
}

void OccupancyMap::close_edges() {
  open32_.fill(0);
  leave32_.fill(0);
  inv_open_.fill(0.0f);
  has_open_.fill(0.0f);
}

namespace {
// 1 / (number of set bits) of every 8-bit mask (0 for none): no popcount or division per cell.
struct InvOpenTable {
  float v[256];
  InvOpenTable() {
    for (int m = 0; m < 256; ++m) {
      int n = 0;
      for (int h = 0; h < kHeadings; ++h) n += (m >> h) & 1;
      v[m] = n > 0 ? 1.0f / n : 0.0f;
    }
  }
};
const InvOpenTable kInvOpen;
}  // namespace

void OccupancyMap::set_edges(int32_t c, uint8_t open) {
  open32_[pad_ + c] = open;
  leave32_[pad_ + c] = leaves(c);
  inv_open_[c] = kInvOpen.v[open];
  has_open_[c] = open ? 1.0f : 0.0f;
}

void OccupancyMap::shift(int dx, int dy) {
  ++version_;
  const int W = g_->W;
  // In place: iterate so every source is read before it is overwritten.
  const int ys = dy >= 0 ? 0 : W - 1, ye = dy >= 0 ? W : -1, yi = dy >= 0 ? 1 : -1;
  const int xs = dx >= 0 ? 0 : W - 1, xe = dx >= 0 ? W : -1, xi = dx >= 0 ? 1 : -1;
  for (int y = ys; y != ye; y += yi) {
    for (int x = xs; x != xe; x += xi) {
      const int sx = x + dx, sy = y + dy, c = y * W + x;
      const bool in = g_->in_square(sx, sy);
      lodds_[c] = in ? lodds_[sy * W + sx] : 0.0f;
      occ_[c] = in ? occ_[sy * W + sx] : static_cast<uint8_t>(kUnknown);
    }
  }
}

// Inverse sensor model with one update per cell and scan: the cell a beam ends in is a hit, cells
// a beam passes through are misses; a hit wins over misses from other beams, so the result does not
// depend on beam order and many beams near the robot do not count as many observations. Cells the
// scan does not reach decay toward unknown: the lidar has blind sectors, and a wall that drops out
// of a few scans must not open and let the belief leak through.
void OccupancyMap::rasterize(const Pose2& robot, const ScanView* scan, bool force) {
  if (!scan || !scan->ranges) return;
  if (!force && scan->seq != 0 && scan->seq == last_seq_) return;  // same scan again
  last_seq_ = scan->seq;
  ++version_;
  const int W = g_->W;
  const float r = g_->r;
  enum : uint8_t { kNone = 0, kMiss = 1, kHit = 2 };
  uint8_t* cur = scratch_.data();
  std::fill(cur, cur + g_->N, kNone);
  const Pose2& sb = scan->sensor_in_base;
  const float cy = std::cos(robot.yaw), sy = std::sin(robot.yaw);
  const Vec2 s0{robot.x + cy * sb.x - sy * sb.y, robot.y + sy * sb.x + cy * sb.y};  // odom
  const Vec2 g0 = g_->to_grid(s0);
  // Beam directions by rotating a unit vector by angle_increment (double: no drift over a scan),
  // instead of a cos and a sin per beam.
  const double a0 = double(robot.yaw) + sb.yaw + scan->angle_min, inc = scan->angle_increment;
  double ux = std::cos(a0), uy = std::sin(a0);
  const double ci = std::cos(inc), si = std::sin(inc);
  for (int i = 0; i < scan->count; ++i) {
    const float dx = float(ux), dy = float(uy);
    {
      const double nx = ux * ci - uy * si;
      uy = ux * si + uy * ci;
      ux = nx;
    }
    const float range = scan->ranges[i];
    if (std::isnan(range) || range < scan->range_min) continue;
    bool hit = std::isfinite(range) && range < scan->range_max;
    float free_len = range;
    if (hit && excl_r2_ > 0.0f) {  // a return off the excluded object: free up to it, no hit
      const float ex = s0.x + range * dx - excl_.x, ey = s0.y + range * dy - excl_.y;
      if (ex * ex + ey * ey < excl_r2_) {
        hit = false;
        free_len = std::max(0.0f, range - std::sqrt(excl_r2_));
      }
    }
    // No return: free only out to free_inf_ (the scan may be built from obstacle points, where
    // inf means nothing was reported there, e.g. the lidar's blind sector behind the robot).
    const float len = hit ? range
                          : (std::isfinite(range) && range < scan->range_max
                                 ? free_len
                                 : std::min(scan->range_max, free_inf_));
    if (!hit && !(len > 0.0f)) continue;
    const float gx1 = g0.x + len * dx / r, gy1 = g0.y + len * dy / r;
    if (i % stride_ == 0)  // free space: every stride-th beam (they overlap near the robot)
      traverse(g0.x, g0.y, gx1, gy1, W, [&](int c) {
        if (cur[c] == kNone) cur[c] = kMiss;
        return true;
      });
    if (hit) {
      const int hx = static_cast<int>(std::floor(gx1)), hy = static_cast<int>(std::floor(gy1));
      if (g_->in_square(hx, hy)) cur[hy * W + hx] = kHit;
    }
  }
  for (int c = 0; c < g_->N; ++c) {
    const float l0 = lodds_[c];
    const uint8_t k = cur[c];
    float l = k == kHit ? l0 + l_hit_ : (k == kMiss ? l0 + l_miss_ : l0 * decay_);
    l = std::min(l_max_, std::max(l_min_, l));
    lodds_[c] = l;
    occ_[c] = classify(l);
  }
}

void OccupancyMap::clear_disc(Vec2 p, float radius) {
  if (!(radius > 0.0f)) return;
  ++version_;
  const float r2 = radius * radius;
  for (int c = 0; c < g_->N; ++c) {
    const Vec2 q = g_->centre(c);
    if ((q.x - p.x) * (q.x - p.x) + (q.y - p.y) * (q.y - p.y) > r2) continue;
    lodds_[c] = 0.0f;
    occ_[c] = kUnknown;
  }
}

void OccupancyMap::downsample(const OccupancyMap& fine) {
  ++version_;
  const Grid& F = *fine.g_;
  uint8_t* count = scratch_.data();
  std::fill(count, count + g_->N, 0);
  for (int c = 0; c < F.N; ++c) {
    if (!fine.occupied(c)) continue;
    const int d = g_->cell_of(F.centre(c));
    if (d >= 0 && count[d] < 255) ++count[d];
  }
  for (int c = 0; c < g_->N; ++c) {
    occ_[c] = count[c] >= 2 ? kOccupied : kFree;
    lodds_[c] = count[c] >= 2 ? l_max_ : l_min_;
  }
}

// Edge (c, h) is open when c + d(h) is inside, not occupied and, for diagonals, both orthogonal
// neighbours are not occupied. Unknown counts as free. Edges out of an occupied cell are closed
// too (deviation: otherwise mass inside a wall cell leaks through it).
void OccupancyMap::build_edges(const CellBox& region) {
  const int W = g_->W;
  g_->for_cells(region, [&](int c, int x, int y) {
    if (occ_[c] == kOccupied) {
      set_edges(c, 0);  // the leader cannot be inside a wall: its mass drains away
      return;
    }
    unsigned nb = 0;  // occupied neighbours (square window)
    for (int h = 0; h < kHeadings; ++h) {
      const int tx = x + kDX[h], ty = y + kDY[h];
      if (g_->in_square(tx, ty) && occ_[ty * W + tx] == kOccupied) nb |= 1u << h;
    }
    const unsigned rot_l = ((nb << 1) | (nb >> 7)) & 0xFFu;  // bit h = nb bit h-1
    const unsigned rot_r = ((nb >> 1) | (nb << 7)) & 0xFFu;  // bit h = nb bit h+1
    // Orthogonal: target occupied. Diagonal: target or either orthogonal neighbour occupied.
    const unsigned blocked = (nb & 0x55u) | ((nb | rot_l | rot_r) & 0xAAu);
    set_edges(c, static_cast<uint8_t>(~(blocked | g_->leave[c]) & 0xFFu));
  });
}

void OccupancyMap::expand_edges(uint8_t* out) const {
  for (int c = 0; c < g_->N; ++c) {
    for (int h = 0; h < kHeadings; ++h) {
      uint8_t e = kEdgeBlocked;
      if ((open(c) >> h) & 1u)
        e = kEdgeOpen;
      else if ((leaves(c) >> h) & 1u)
        e = kEdgeLeaves;
      out[c * kHeadings + h] = e;
    }
  }
}

void OccupancyMap::set(const uint8_t* occ) {
  ++version_;
  for (int c = 0; c < g_->N; ++c) {
    occ_[c] = occ[c];
    lodds_[c] = occ[c] == kOccupied ? l_max_ : (occ[c] == kFree ? l_min_ : 0.0f);
  }
  build_edges();
}

}  // namespace leader_search
