// Shared helpers of the search core tests.
#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "leader_search/search_filter.hpp"

namespace leader_search {
namespace test {

extern std::atomic<bool>& counting;
extern std::atomic<long>& allocs;

inline float wrap_angle(float a) { return std::remainder(a, 2.0f * kPi); }

struct Seg {
  float x0, y0, x1, y1;
};

// Synthetic 360 degree LaserScan in base_link from wall segments (odom frame).
struct FakeScan {
  std::vector<float> ranges;
  ScanView view;
  void make(const Pose2& robot, const std::vector<Seg>& walls, int beams = 720, float rmax = 12) {
    ranges.assign(beams, std::numeric_limits<float>::infinity());
    const float inc = 2.0f * kPi / beams;
    for (int i = 0; i < beams; ++i) {
      const float a = robot.yaw - kPi + i * inc;
      const float dx = std::cos(a), dy = std::sin(a);
      for (const Seg& s : walls) {
        const float ex = s.x1 - s.x0, ey = s.y1 - s.y0;
        const float den = dx * ey - dy * ex;
        if (std::fabs(den) < 1e-9f) continue;
        const float wx = s.x0 - robot.x, wy = s.y0 - robot.y;
        const float t = (wx * ey - wy * ex) / den;
        const float u = (wx * dy - wy * dx) / den;
        if (t > 0 && u >= 0 && u <= 1 && t < ranges[i] && t < rmax) ranges[i] = t;
      }
    }
    view = ScanView{ranges.data(), beams, -kPi, inc, 0.05f, rmax, Pose2{}};
  }
};

// The spec's 20 x 20 square window (cell maths in the tests relies on it); exact model.
inline Params test_params() {
  Params p;
  p.window_radius = 0.0f;
  p.tail_cut = 0.0f;  // exact model: conservation and drop accounting are checked to 1e-5
  return p;
}

inline Params quiet_params() {
  Params p = test_params();
  p.stopped_enabled = false;
  return p;
}

// The search path without the optimiser: shortest path to the intercept, facing it.
inline Params baseline_params() {
  Params p = test_params();
  p.coverage_enabled = false;
  return p;
}

inline TrackInit track_at(float x, float y, float vx, float vy) {
  TrackInit t;
  t.p = {x, y};
  t.v = {vx, vy};
  return t;
}

inline Observation seen_at(float x, float y, float vx, float vy) {
  Observation o;
  o.matched = o.has_track = true;
  o.track = track_at(x, y, vx, vy);
  return o;
}

inline double total_mass(const SearchFilter& f) {
  double s = f.out_of_window();
  const int N = f.num_cells();
  for (int c = 0; c < N; ++c)
    for (int h = 0; h < kHeadings; ++h) s += f.belief(c, h);
  for (int c = 0; c < N; ++c) s += f.stopped()[c];
  return s;
}

// The moving belief, cell-major (c * 8 + h).
inline std::vector<float> belief_copy(const SearchFilter& f) {
  std::vector<float> b(f.num_cells() * kHeadings);
  for (int c = 0; c < f.num_cells(); ++c)
    for (int h = 0; h < kHeadings; ++h) b[c * kHeadings + h] = f.belief(c, h);
  return b;
}

// Mean position (odom) of the in-window belief.
inline Vec2 mean_pos(const SearchFilter& f) {
  std::vector<float> marg(f.num_cells());
  f.belief_marginal(marg.data());
  double sx = 0, sy = 0, sw = 0;
  for (int c = 0; c < f.num_cells(); ++c) {
    const Vec2 q = f.cell_centre(c);
    sx += marg[c] * q.x;
    sy += marg[c] * q.y;
    sw += marg[c];
  }
  return {float(sx / sw), float(sy / sw)};
}

// Occupancy window with the given window cells occupied, rest free.
inline std::vector<uint8_t> occ_with(int W, const std::vector<std::pair<int, int>>& cells) {
  std::vector<uint8_t> occ(W * W, kFree);
  for (auto [x, y] : cells) occ[y * W + x] = kOccupied;
  return occ;
}
inline std::vector<uint8_t> occ_with(const SearchFilter& f,
                                     const std::vector<std::pair<int, int>>& cells) {
  return occ_with(f.window_cells(), cells);
}

// Corridor along x between window rows 8 and 12 (odom y = -1 and y = 1), robot at the origin.
inline std::vector<std::pair<int, int>> corridor_cells(int W) {
  std::vector<std::pair<int, int>> walls;
  for (int x = 0; x < W; ++x) walls.push_back({x, 8}), walls.push_back({x, 12});
  return walls;
}

// T-junction: corridor along x (rows 8 and 12) up to window x = 12, a wall across at x = 16, open
// branches up and down between them.
inline std::vector<std::pair<int, int>> t_junction_cells(int W) {
  std::vector<std::pair<int, int>> walls;
  for (int x = 0; x < 13; ++x) walls.push_back({x, 8}), walls.push_back({x, 12});
  for (int y = 0; y < W; ++y) walls.push_back({16, y});
  return walls;
}

// The components wired by hand on one arena, for tests below SearchFilter.
struct Rig {
  Params p;
  Arena arena;
  Grid g;
  OccupancyMap occ;
  CameraModel cam;
  BeliefFilter bel;
  Forecast fc;
  GridPlanner pl;
  CoverageOptimizer cov;

  explicit Rig(const Params& params) : p(params) {
    Arena count;
    carve(count);
    EXPECT_TRUE(arena.reserve(count.used()));
    carve(arena);
    g.setup();
    g.centre_on(Pose2{});
    occ.configure(p);
    cam.configure(p);
    bel.configure(p);
    fc.setup(p);
    pl.configure(p);
    cov.configure(p);
    occ.reset();
    bel.reset();
    cov.set_view_map(&occ);
  }
  void carve(Arena& a) {
    g.carve(p, a);
    occ.carve(g, a);
    cam.carve(g, a);
    bel.carve(g, a);
    fc.carve(g, p, a);
    pl.carve(g, p, a);
    cov.carve(g, fc, p, a);
  }
  void set_occ(const std::vector<std::pair<int, int>>& cells) {
    occ.set(occ_with(g.W, cells).data());
  }
  void seed(const TrackInit& t) {
    pl.plan(occ, g.cell_of(t.p), nullptr, 0, seed_reach(t, g.r));
    bel.seed(t, t.p, occ, pl.dists());
  }
  void forecast(const Pose2& robot, float t) {
    fc.begin(bel, occ, robot, t);
    fc.advance(-1);
  }
  CoverageOptimizer::Result plan(const Pose2& robot, float t, PathView* path) {
    return cov.plan(robot, occ, pl, fc, t, path);
  }
  // Plan with every cell settled (for tests that score their own plans).
  void plan_all(const Pose2& robot) { pl.plan(occ, g.cell_of(xy(robot))); }
};

}  // namespace test
}  // namespace leader_search
