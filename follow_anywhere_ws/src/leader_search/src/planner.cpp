#include "leader_search/planner.hpp"

#include <algorithm>
#include <cstring>

namespace leader_search {

bool MinHeap::push(float k, int32_t c) {
  if (size_ >= key_.size()) return false;
  int i = size_++;
  while (i > 0) {
    const int parent = (i - 1) / 2;
    if (key_[parent] <= k) break;
    key_[i] = key_[parent];
    cell_[i] = cell_[parent];
    i = parent;
  }
  key_[i] = k;
  cell_[i] = c;
  return true;
}

void MinHeap::pop(float* k, int32_t* c) {
  *k = key_[0];
  *c = cell_[0];
  const float lk = key_[--size_];
  const int32_t lc = cell_[size_];
  int i = 0;
  for (;;) {
    int child = 2 * i + 1;
    if (child >= size_) break;
    if (child + 1 < size_ && key_[child + 1] < key_[child]) ++child;
    if (key_[child] >= lk) break;
    key_[i] = key_[child];
    cell_[i] = cell_[child];
    i = child;
  }
  key_[i] = lk;
  cell_[i] = lc;
}

void GridPlanner::carve(const Grid& g, const Params& p, Arena& a) {
  g_ = &g;
  const int32_t N = g.N;
  blocked_ = a.alloc<uint8_t>(N);
  wall_ = a.alloc<uint8_t>(N);
  near_ = a.alloc<uint8_t>(N);
  goal_ = a.alloc<uint8_t>(N);
  goals_ = a.alloc<int32_t>(N);
  dist_ = a.alloc<float>(N);
  clr_ = a.alloc<float>(N);
  parent_ = a.alloc<int32_t>(N);
  heap_.carve(g.NS + 1, a);
  chain_ = a.alloc<int32_t>(N);
  corners_ = a.alloc<Vec2>(N + 2);
  const float max_len = 4.0f * g.W * g.r;  // generous path length bound
  const int32_t cap = std::max(N, static_cast<int32_t>(std::ceil(max_len / p.path_spacing))) + 2;
  path_ = a.alloc<Pose2>(cap);
}

void GridPlanner::configure(const Params& p) {
  inflate_ = p.inflate_cells;
  wall_cost_ = p.wall_cost;
  clear_want_ = p.clearance;
  spacing_ = p.path_spacing;
  look_lim_ = std::max(0.0f, 0.5f * p.cam_fov - 0.1f);
}

// Entering a cell next to a blocked one costs wall_cost more (deviation: soft clearance; hard
// inflation by a whole 0.5 m cell would close doors).
void GridPlanner::plan(const OccupancyMap& occ, int32_t start, const int32_t* goals,
                       int32_t n_goals, float max_dist) {
  const int W = g_->W, N = g_->N, k = inflate_;
  const float r = g_->r;
  const uint8_t* oc = occ.values();
  const Span<uint8_t>& inside = g_->inside;
  // wall_[c] = blocked and inside the window (the window rim is no wall); near_ = next to a wall.
  // Only when the occupancy changed since the last plan (or the occupancy is another map).
  const bool fresh = prep_occ_ != &occ || prep_version_ != occ.version();
  if (!fresh && unblocked_ >= 0) blocked_[unblocked_] = unblocked_was_;
  unblocked_ = -1;
  if (!fresh) {
    // the tables are current
  } else if (k == 0) {
    for (int c = 0; c < N; ++c) {  // branch-free, vectorises
      const uint8_t occd = oc[c] == kOccupied;
      blocked_[c] = occd | (inside[c] ^ 1u);
      wall_[c] = occd & inside[c];
    }
  } else {
    for (int c = 0; c < N; ++c) {
      const int x = c % W, y = c / W;
      uint8_t bl = 0;
      for (int yy = std::max(0, y - k); yy <= std::min(W - 1, y + k) && !bl; ++yy)
        for (int xx = std::max(0, x - k); xx <= std::min(W - 1, x + k) && !bl; ++xx)
          bl = oc[yy * W + xx] == kOccupied;
      blocked_[c] = bl || !inside[c];  // plan inside the round window only
      wall_[c] = bl && inside[c];
    }
  }
  if (fresh) {
    // near = a wall in the 3 x 3 neighbourhood, as two separable passes of row ORs (vectorises):
    // goal_ is free scratch here (all zero between plans): it holds the horizontal OR.
    uint8_t* hor = near_.data();
    for (int y = 0; y < W; ++y) {
      const uint8_t* w = wall_.data() + y * W;
      uint8_t* h = hor + y * W;
      h[0] = w[0] | (W > 1 ? w[1] : 0);
      for (int x = 1; x < W - 1; ++x) h[x] = w[x - 1] | w[x] | w[x + 1];
      if (W > 1) h[W - 1] = w[W - 2] | w[W - 1];
    }
    uint8_t* ver = goal_.data();
    for (int y = 0; y < W; ++y) {
      const uint8_t* a = hor + std::max(0, y - 1) * W;
      const uint8_t* b = hor + y * W;
      const uint8_t* c = hor + std::min(W - 1, y + 1) * W;
      const uint8_t* bl = blocked_.data() + y * W;
      uint8_t* v = ver + y * W;
      for (int x = 0; x < W; ++x) v[x] = (a[x] | b[x] | c[x]) & (bl[x] ^ 1u);
    }
    std::memcpy(near_.data(), ver, static_cast<size_t>(N));
    std::memset(ver, 0, static_cast<size_t>(N));
    // Clearance: chamfer distance (r, r sqrt 2) between cell centres to the nearest wall cell, in
    // two passes, minus half a cell (the wall surface lies somewhere in its cell).
    float* d = clr_.data();
    for (int c = 0; c < N; ++c) d[c] = wall_[c] ? 0.0f : kInf;
    const float dg = r * std::sqrt(2.0f);
    auto relax = [&](int c, int x, int y, int dx, int dy, float w) {
      const int nx = x + dx, ny = y + dy;
      if (nx < 0 || ny < 0 || nx >= W || ny >= W) return;
      d[c] = std::min(d[c], d[ny * W + nx] + w);
    };
    for (int y = 0; y < W; ++y)
      for (int x = 0; x < W; ++x) {
        const int c = y * W + x;
        relax(c, x, y, -1, 0, r);
        relax(c, x, y, -1, -1, dg);
        relax(c, x, y, 0, -1, r);
        relax(c, x, y, 1, -1, dg);
      }
    for (int y = W - 1; y >= 0; --y)
      for (int x = W - 1; x >= 0; --x) {
        const int c = y * W + x;
        relax(c, x, y, 1, 0, r);
        relax(c, x, y, 1, 1, dg);
        relax(c, x, y, 0, 1, r);
        relax(c, x, y, -1, 1, dg);
      }
    for (int c = 0; c < N; ++c) d[c] = wall_[c] ? 0.0f : std::max(0.0f, d[c] - 0.5f * r);
  }
  prep_occ_ = &occ;
  prep_version_ = occ.version();
  dist_.fill(kInf);
  parent_.fill(-1);
  if (start < 0) return;
  // Early exit once every goal is settled (only the goals' distances and chains are read then).
  int remaining = 0;
  if (g_->skips) {
    for (int i = 0; i < n_goals; ++i) {
      if (!goal_[goals[i]]) ++remaining;
      goal_[goals[i]] = 1;
    }
  }
  const bool early = remaining > 0;
  // A* towards the goals: h = distance from the cell centre to the goals' bounding box. Distance to
  // a convex set is 1-Lipschitz and every step costs at least its straight length, so h is
  // consistent and the goals' distances are exact (also for all cells if the search runs to the end).
  // (Octile distance was measured: no fewer cells reached with the optimiser's scattered goals.)
  const bool astar = n_goals > 0;
  Vec2 lo{kInf, kInf}, hi{-kInf, -kInf};
  for (int i = 0; i < n_goals; ++i) {
    const Vec2 q = g_->centre(goals[i]);
    lo = Vec2{std::min(lo.x, q.x), std::min(lo.y, q.y)};
    hi = Vec2{std::max(hi.x, q.x), std::max(hi.y, q.y)};
  }
  auto heur = [&](int c) {
    if (!astar) return 0.0f;
    const Vec2 q = g_->centre(c);
    const float ex = std::max(0.0f, std::max(lo.x - q.x, q.x - hi.x));
    const float ey = std::max(0.0f, std::max(lo.y - q.y, q.y - hi.y));
    return std::hypot(ex, ey);
  };
  unblocked_ = start;
  unblocked_was_ = blocked_[start];
  blocked_[start] = 0;
  heap_.clear();
  dist_[start] = 0.0f;
  heap_.push(heur(start), start);
  const float diag = r * std::sqrt(2.0f);
  while (!heap_.empty()) {
    float key;
    int32_t c;
    heap_.pop(&key, &c);
    if (key > dist_[c] + heur(c)) continue;  // stale entry
    const float d = dist_[c];
    if (d > max_dist) break;
    if (early && goal_[c] && --remaining == 0) break;
    const int x = c % W, y = c / W;
    for (int h = 0; h < kHeadings; ++h) {
      const int nx = x + kDX[h], ny = y + kDY[h];
      if (!g_->in_square(nx, ny)) continue;
      const int n = ny * W + nx;
      if (blocked_[n]) continue;
      if (h % 2 == 1 && (blocked_[y * W + nx] || blocked_[ny * W + x])) continue;
      const float tight = std::max(0.0f, 1.0f - clr_[n] / clear_want_);
      const float nd = d + (h % 2 == 0 ? r : diag) + wall_cost_ * tight;
      if (nd < dist_[n]) {
        dist_[n] = nd;
        parent_[n] = c;
        heap_.push(nd + heur(n), n);
      }
    }
  }
  for (int i = 0; i < n_goals && g_->skips; ++i) goal_[goals[i]] = 0;
  // Beyond max_dist: unreachable for the caller.
  if (std::isfinite(max_dist))
    for (int c = 0; c < N; ++c)
      if (dist_[c] > max_dist) dist_[c] = kInf, parent_[c] = -1;
}

int32_t GridPlanner::nearest_reachable(Vec2 q) const {
  int32_t best_c = -1;
  float best = kInf;
  for (int c = 0; c < g_->N; ++c) {
    if (!std::isfinite(dist_[c])) continue;
    const float e = leader_search::dist(g_->centre(c), q);
    if (e < best) best = e, best_c = c;
  }
  return best_c;
}

bool GridPlanner::line_of_sight(Vec2 a, Vec2 b, bool avoid_near) const {
  bool ok = true;
  int last = -1;
  const Vec2 ga = g_->to_grid(a), gb = g_->to_grid(b);
  const int end = g_->cell_of(b), start = g_->cell_of(a);
  traverse(ga.x, ga.y, gb.x, gb.y, g_->W, [&](int c) {
    last = c;
    if (c == start || c == end) return true;
    if (blocked_[c] || (avoid_near && near_[c])) return ok = false;
    return true;
  });
  return ok && last == end;
}

bool GridPlanner::line_clear(Vec2 a, Vec2 b, float min_clear) const {
  bool ok = true;
  int last = -1;
  const Vec2 ga = g_->to_grid(a), gb = g_->to_grid(b);
  const int end = g_->cell_of(b), start = g_->cell_of(a);
  traverse(ga.x, ga.y, gb.x, gb.y, g_->W, [&](int c) {
    last = c;
    if (c == start) return true;
    if (blocked_[c] || clr_[c] < min_clear - 1e-4f) return ok = false;
    return true;
  });
  return ok && last == end;
}

PathView GridPlanner::turn_in_place(const Pose2& robot, float dyaw) {
  path_[0] = Pose2{robot.x, robot.y, robot.yaw + dyaw};
  return PathView{path_.data(), 1};
}

int32_t GridPlanner::corners(const Pose2& robot, int32_t goal_cell, Vec2 goal, Vec2* out,
                             int32_t cap) const {
  if (goal_cell < 0 || !std::isfinite(dist_[goal_cell]) || cap < 2) return 0;
  const int N = g_->N;
  int32_t* chain = chain_.data();
  int n = 0;
  for (int c = goal_cell; c >= 0 && n < N; c = parent_[c]) chain[n++] = c;
  std::reverse(chain, chain + n);
  const Vec2 rp = xy(robot);
  int nc = 0;
  out[nc++] = rp;
  Vec2 anchor = rp;
  // A shortcut keeps the clearance of the grid path it replaces (up to clear_want_): it does not
  // cut a pillar's corner closer than the MPC drives. The robot's own cell does not count.
  float worst = clear_want_;
  for (int j = 1; j < n; ++j) {
    const float with_j = std::min(worst, clr_[chain[j]]);
    if (!line_clear(anchor, g_->centre(chain[j]), with_j)) {
      if (nc >= cap - 1) return nc;  // out of room: end at the last corner (still collision-free)
      anchor = g_->centre(chain[j - 1]);
      out[nc++] = anchor;
      worst = std::min(clear_want_, std::min(clr_[chain[j - 1]], clr_[chain[j]]));
    } else {
      worst = with_j;
    }
  }
  out[nc++] = goal;
  return nc;
}

int32_t GridPlanner::cut_end(Vec2* poly, int32_t nc, float standoff) {
  float total = 0.0f;
  for (int i = 1; i < nc; ++i) total += leader_search::dist(poly[i], poly[i - 1]);
  float keep = std::max(0.0f, total - standoff);
  for (int i = 1; i < nc; ++i) {
    const Vec2 a = poly[i - 1], b = poly[i];
    const float len = leader_search::dist(b, a);
    if (len >= keep) {
      const float f = len > 1e-6f ? keep / len : 0.0f;
      poly[i] = Vec2{a.x + f * (b.x - a.x), a.y + f * (b.y - a.y)};
      return i + 1;
    }
    keep -= len;
  }
  return nc;
}

PathView GridPlanner::build_path(const Pose2& robot, int32_t goal_cell, Vec2 goal, Vec2 look_at,
                                 float standoff) {
  Vec2* poly = corners_.data();
  int nc = corners(robot, goal_cell, goal, poly, corners_.size());
  if (nc == 0) return PathView{path_.data(), 0};
  nc = cut_end(poly, nc, standoff);
  const Vec2 end = poly[nc - 1];
  return resample(robot, poly, nc, [&](int, Vec2 q, float seg_yaw) {
    const float lx = look_at.x - q.x, ly = look_at.y - q.y;
    if (!(std::hypot(lx, ly) > 0.2f)) return seg_yaw;
    const float want = std::atan2(ly, lx);
    if (nc <= 1 || leader_search::dist(q, end) < 1e-3f) return want;  // turning / arrived: free
    return seg_yaw + std::min(look_lim_, std::max(-look_lim_, wrap(want - seg_yaw)));
  });
}

}  // namespace leader_search
