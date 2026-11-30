// Belief filter: prediction, walls, observation, normalisation, order independence, skips.
#include <numeric>
#include <random>

#include "test_util.hpp"

namespace leader_search {
namespace test {
namespace {

TEST(Predict, ConservesMassWithoutWallsOrObservations) {
  SearchFilter f;
  ASSERT_TRUE(f.init(quiet_params()));
  f.on_loss(track_at(1.0f, 0.5f, 1.2f, 0.4f), Pose2{}, nullptr);
  auto occ = occ_with(f, {});
  f.debug_set_occ(occ.data());
  for (int i = 0; i < 200; ++i) {
    f.debug_filter_tick(Pose2{}, nullptr, nullptr, 0.1f);
    ASSERT_NEAR(f.last_total(), 1.0, 1e-5) << "tick " << i;
    ASSERT_EQ(f.dropped_mass(), 0.0f);
  }
  EXPECT_GT(f.out_of_window(), 0.5f);  // after 20 s most of it has left the 10 m window
  EXPECT_NEAR(total_mass(f), 1.0, 1e-5);
}

TEST(Predict, MeanMovesAtSpeedAlongHeading) {
  for (float theta : {0.0f, kPi / 2, kPi / 4, -3 * kPi / 4}) {
    Params p = quiet_params();
    p.sigma_h = 0.0f;
    SearchFilter f;
    ASSERT_TRUE(f.init(p));
    const float s = 1.0f;
    f.on_loss(track_at(0.25f, 0.25f, s * std::cos(theta), s * std::sin(theta)), Pose2{}, nullptr);
    auto occ = occ_with(f, {});
    f.debug_set_occ(occ.data());
    const Vec2 m0 = mean_pos(f);
    for (int i = 0; i < 20; ++i) f.debug_filter_tick(Pose2{}, nullptr, nullptr, 0.1f);
    const Vec2 m1 = mean_pos(f);
    const float ex = m0.x + 2.0f * s * std::cos(theta), ey = m0.y + 2.0f * s * std::sin(theta);
    EXPECT_LT(std::hypot(m1.x - ex, m1.y - ey), p.resolution) << "theta " << theta;
  }
}

TEST(Predict, HeadingVarianceGrowsLinearly) {
  Params p = quiet_params();
  p.sigma_theta0 = 0.05f;  // all mass on h = 0
  SearchFilter f;
  ASSERT_TRUE(f.init(p));
  f.on_loss(track_at(0.25f, 0.25f, 0.3f, 0), Pose2{}, nullptr);
  auto occ = occ_with(f, {});
  f.debug_set_occ(occ.data());
  const float dt = 0.1f, dtheta = kPi / 4;
  const float q = p.sigma_h * p.sigma_h * dt / (2 * dtheta * dtheta);
  for (int k = 1; k <= 15; ++k) {
    f.debug_filter_tick(Pose2{}, nullptr, nullptr, dt);
    double w[kHeadings] = {0}, sw = 0;
    for (int c = 0; c < f.num_cells(); ++c)
      for (int h = 0; h < kHeadings; ++h) w[h] += f.belief(c, h);
    double var = 0;
    for (int h = 0; h < kHeadings; ++h) {
      const int off = h < 4 ? h : h - 8;  // wrapped heading offset from h = 0
      var += w[h] * off * off;
      sw += w[h];
    }
    var /= sw;
    // Discrete random walk: var = 2 q k (heading-index units), i.e. sigma_h^2 t / dtheta^2.
    EXPECT_NEAR(var, 2 * q * k, 0.05 * 2 * q * k + 1e-3) << "tick " << k;
  }
}

TEST(Predict, WindowShiftMovesBeliefAndCountsLostMass) {
  SearchFilter f;
  ASSERT_TRUE(f.init(quiet_params()));
  f.on_loss(track_at(-4.0f, 0.25f, 0.5f, 0), Pose2{}, nullptr);
  std::vector<float> before(f.num_cells());
  f.belief_marginal(before.data());
  const Vec2 o0 = f.window_origin();
  Params p = quiet_params();
  // Robot moves 2 cells (+1 m) in x with no time passing: shift only.
  SearchFilter g;
  ASSERT_TRUE(g.init(p));
  g.on_loss(track_at(-4.0f, 0.25f, 0.5f, 0), Pose2{}, nullptr);
  g.debug_filter_tick(Pose2{1.0f, 0, 0}, nullptr, nullptr, 0.0f);
  EXPECT_FLOAT_EQ(g.window_origin().x, o0.x + 1.0f);
  std::vector<float> after(g.num_cells());
  g.belief_marginal(after.data());
  const int W = g.window_cells();
  double lost = 0;
  for (int y = 0; y < W; ++y) {
    for (int x = 0; x < 2; ++x) lost += before[y * W + x];
    for (int x = 0; x + 2 < W; ++x) EXPECT_NEAR(after[y * W + x], before[y * W + x + 2], 1e-6);
  }
  EXPECT_NEAR(g.out_of_window(), lost, 1e-5);
  EXPECT_GT(lost, 0.05);
}

TEST(Walls, DropAtWall) {
  Params p = quiet_params();
  p.sigma_h = 0.0f;
  SearchFilter f;
  ASSERT_TRUE(f.init(p));
  f.on_loss(track_at(1.25f, 0.25f, 1.5f, 0.0f), Pose2{}, nullptr);
  const int W = f.window_cells(), wall_x = 14;  // window x = 14 is odom x in [2, 2.5)
  std::vector<std::pair<int, int>> wall;
  for (int y = 0; y < W; ++y) wall.push_back({wall_x, y});
  auto occ = occ_with(f, wall);
  f.debug_set_occ(occ.data());
  const float pm_o = 1.5f * 0.1f / p.resolution, pm_d = pm_o / std::sqrt(2.0f);
  auto behind = [&] {  // mass on the far side of the wall (the on_loss Gaussian has a tail there)
    double sum = 0;
    for (int y = 0; y < W; ++y)
      for (int x = wall_x + 1; x < W; ++x)
        for (int h = 0; h < kHeadings; ++h) sum += f.belief(y * W + x, h);
    return sum;
  };
  float total_dropped = 0;
  for (int i = 0; i < 40; ++i) {
    // Expected drop: p_m(h) * b(c, h) over closed edges (no diffusion, no stopping).
    double expect = 0;
    for (int c = 0; c < f.num_cells(); ++c)
      for (int h = 0; h < kHeadings; ++h)
        if (f.edge_open()[c * kHeadings + h] == kEdgeBlocked)
          expect += (h % 2 ? pm_d : pm_o) * f.belief(c, h);
    const double before = behind();
    f.debug_filter_tick(Pose2{}, nullptr, nullptr, 0.1f);
    EXPECT_NEAR(f.dropped_mass(), expect, 1e-6) << "tick " << i;
    total_dropped += f.dropped_mass();
    // Undo the normalisation: nothing crosses the wall, so the far side can only lose mass.
    EXPECT_LE(behind() * f.last_total(), before * (1 + 1e-6) + 1e-12) << "tick " << i;
  }
  EXPECT_GT(total_dropped, 0.3f);
}

TEST(Walls, RedirectAtWall) {
  // Obstacle at window cell (12, 11); mass heads diagonally (h = 1) at it from around (11, 10).
  // Every closed heading-1 edge here has an open h+-1 neighbour, so REDIRECT loses nothing.
  auto run = [](BlockedMode mode, SearchFilter& f) {
    Params p = quiet_params();
    p.sigma_h = 0.0f;
    p.sigma_theta0 = 0.05f;
    p.blocked_mode = mode;
    ASSERT_TRUE(f.init(p));
    // Window origin is (-5, -5): cell (11, 10) centre = (0.75, 0.25).
    f.on_loss(track_at(0.75f, 0.25f, 1.0f, 1.0f), Pose2{}, nullptr);
    auto occ = occ_with(f, {{12, 11}});
    f.debug_set_occ(occ.data());
    f.on_loss(track_at(0.75f, 0.25f, 1.0f, 1.0f), Pose2{}, nullptr);  // no mass in the obstacle
    f.debug_filter_tick(Pose2{}, nullptr, nullptr, 0.1f);
  };
  SearchFilter drop, redir;
  run(BlockedMode::DROP, drop);
  run(BlockedMode::REDIRECT, redir);
  EXPECT_GT(drop.dropped_mass(), 0.01f);
  EXPECT_EQ(redir.dropped_mass(), 0.0f);
  EXPECT_NEAR(redir.last_total(), 1.0, 1e-6);  // nothing lost

  // Pre-normalisation difference REDIRECT - DROP: only on open h+-1 of cells with a closed edge.
  const int W = redir.window_cells(), N = redir.num_cells();
  double diff_sum = 0;
  for (int c = 0; c < N; ++c) {
    for (int h = 0; h < kHeadings; ++h) {
      const double a = redir.belief(c, h) * redir.last_total();
      const double b = drop.belief(c, h) * drop.last_total();
      const double d = a - b;
      diff_sum += d;
      if (std::fabs(d) < 1e-7) continue;  // float rounding of undoing the normalisation
      const int g1 = (h + 1) % 8, g2 = (h + 7) % 8;
      const bool from_closed = redir.edge_open()[c * kHeadings + g1] == kEdgeBlocked ||
                               redir.edge_open()[c * kHeadings + g2] == kEdgeBlocked;
      EXPECT_TRUE(from_closed) << "cell " << c % W << "," << c / W << " h " << h;
      EXPECT_EQ(redir.edge_open()[c * kHeadings + h], kEdgeOpen);
      EXPECT_GT(d, 0.0);
    }
  }
  EXPECT_NEAR(diff_sum, drop.dropped_mass(), 1e-6);
}

TEST(Walls, InitialBeliefDoesNotSpillThroughWalls) {
  // Corridor wall at window row 7 (odom y in [-1.5, -1)); leader 1 m from it.
  SearchFilter f;
  ASSERT_TRUE(f.init(test_params()));
  std::vector<std::pair<int, int>> wall;
  for (int x = 0; x < f.window_cells(); ++x) wall.push_back({x, 7});
  auto occ = occ_with(f, wall);
  f.debug_set_occ(occ.data());
  TrackInit t = track_at(1.25f, 0.0f, 1.0f, 0.0f);
  t.cov[0] = t.cov[3] = 0.5f;  // wide enough to reach across the wall
  f.on_loss(t, Pose2{}, nullptr);
  std::vector<float> marg(f.num_cells());
  f.belief_marginal(marg.data());
  const int W = f.window_cells();
  double behind = 0, front = 0;
  for (int y = 0; y < W; ++y)
    for (int x = 0; x < W; ++x) (y <= 7 ? behind : front) += marg[y * W + x];
  EXPECT_EQ(behind, 0.0);
  EXPECT_NEAR(front, 1.0, 1e-5);
}

TEST(Observe, SeenScaledOccludedUntouched) {
  Params p = test_params();  // stopped on, so stopped is checked too
  SearchFilter f;
  ASSERT_TRUE(f.init(p));
  TrackInit t = track_at(2.0f, 0.0f, 0.2f, 0.0f);
  t.cov[0] = t.cov[3] = 4.0f;  // wide: mass everywhere
  f.on_loss(t, Pose2{}, nullptr);
  // A short wall at window x = 14 (odom x 2..2.5) across y in [-1, 1).
  std::vector<std::pair<int, int>> wall;
  for (int y = 8; y < 12; ++y) wall.push_back({14, y});
  auto occ = occ_with(f, wall);
  f.debug_set_occ(occ.data());
  const int N = f.num_cells();
  std::vector<float> b = belief_copy(f), st(f.stopped(), f.stopped() + N);
  const Pose2 robot{0, 0, 0};
  f.debug_observe(robot);
  int n_seen = 0;
  for (int c = 0; c < N; ++c) {
    const Vec2 q = f.cell_centre(c);
    const float d = std::hypot(q.x, q.y);
    if (f.seen()[c]) {
      ++n_seen;
      const float fac = 1.0f - p.p_d[std::min(9, int(d))];
      for (int h = 0; h < kHeadings; ++h)
        EXPECT_EQ(f.belief(c, h), b[c * kHeadings + h] * fac);
      EXPECT_EQ(f.stopped()[c], st[c] * fac);
      EXPECT_LE(d, p.cam_range);
      EXPECT_LE(std::fabs(std::atan2(q.y, q.x)), p.cam_fov / 2 + 0.3f);
    } else {
      for (int h = 0; h < kHeadings; ++h) EXPECT_EQ(f.belief(c, h), b[c * kHeadings + h]);
      EXPECT_EQ(std::memcmp(&f.stopped()[c], &st[c], sizeof(float)), 0);
    }
  }
  EXPECT_GT(n_seen, 40);
  // Behind the wall, in the FOV and in range: occluded.
  EXPECT_FALSE(f.seen()[f.cell_of({3.25f, 0.25f})]);
  // The wall cell itself is seen (a leader against the wall stands in it), nothing behind it.
  EXPECT_TRUE(f.seen()[f.cell_of({2.25f, 0.25f})]);
  EXPECT_TRUE(f.seen()[f.cell_of({1.25f, 0.25f})]);
  EXPECT_TRUE(f.seen()[f.cell_of({3.25f, 2.75f})]);  // in the FOV, beside the wall
  EXPECT_FALSE(f.seen()[f.cell_of({-1.25f, 0.25f})]);  // behind the robot
}

TEST(Observe, NormalisesToOne) {
  SearchFilter f;
  ASSERT_TRUE(f.init(test_params()));
  f.on_loss(track_at(2.0f, 0.0f, 0.5f, 0.0f), Pose2{}, nullptr);
  Observation miss;
  for (int i = 0; i < 10; ++i) f.debug_filter_tick(Pose2{}, nullptr, &miss, 0.1f);
  EXPECT_LT(f.last_total(), 0.999f);  // the observations removed mass before normalising
  EXPECT_NEAR(total_mass(f), 1.0, 1e-5);
}

TEST(Order, ShuffledCellOrderIsBitIdentical) {
  for (BlockedMode mode : {BlockedMode::DROP, BlockedMode::REDIRECT}) {
    Params p = test_params();
    p.blocked_mode = mode;
    SearchFilter a, b;
    ASSERT_TRUE(a.init(p));
    ASSERT_TRUE(b.init(p));
    std::vector<int32_t> order(a.num_cells());
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), std::mt19937(42));
    b.debug_set_cell_order(order.data());
    std::vector<Seg> walls = {{-3, -1.5f, 8, -1.5f}, {-3, 1.5f, 4, 1.5f}, {3, 0.2f, 3.2f, 1.5f}};
    TrackInit t = track_at(1.0f, 0.0f, 1.2f, 0.3f);
    FakeScan scan;
    scan.make(Pose2{}, walls);
    a.on_loss(t, Pose2{}, &scan.view);
    b.on_loss(t, Pose2{}, &scan.view);
    Pose2 robot;
    Observation miss;
    for (int i = 0; i < 60; ++i) {
      robot.x += 0.04f;
      robot.yaw = 0.3f * std::sin(0.1f * i);
      miss.robot = robot;
      scan.make(robot, walls);
      const SearchOutput oa = a.step(robot, &scan.view, &miss, i % 3 ? 1 : 0, 0.1f);
      const SearchOutput ob = b.step(robot, &scan.view, &miss, i % 3 ? 1 : 0, 0.1f);
      const size_t N = a.num_cells();
      ASSERT_EQ(belief_copy(a), belief_copy(b)) << "tick " << i;
      ASSERT_EQ(std::memcmp(a.stopped(), b.stopped(), N * sizeof(float)), 0) << "tick " << i;
      ASSERT_EQ(std::memcmp(a.edge_open(), b.edge_open(), N * kHeadings), 0);
      ASSERT_EQ(a.out_of_window(), b.out_of_window());
      ASSERT_EQ(oa.path.size, ob.path.size) << "tick " << i;
      for (int k = 0; k < oa.path.size; ++k) {
        ASSERT_EQ(oa.path.poses[k].x, ob.path.poses[k].x) << "tick " << i;
        ASSERT_EQ(oa.path.poses[k].yaw, ob.path.poses[k].yaw) << "tick " << i;
      }
    }
  }
}

// Smart skips: support boxes and Dijkstra early exit must not change any result.

void run_scenario(SearchFilter& f, std::vector<SearchOutput>* outs, BlockedMode mode,
                  bool skips_off, bool check_boxes) {
  Params p;  // 15 m round window, default tail cut
  p.blocked_mode = mode;
  ASSERT_TRUE(f.init(p));
  f.debug_disable_skips(skips_off);
  std::vector<Seg> walls = {{-8, -1.5f, 12, -1.5f}, {-8, 1.5f, 4, 1.5f}, {5.2f, 1.5f, 12, 1.5f},
                            {4, 1.5f, 4, 6}, {5.2f, 1.5f, 5.2f, 6}};
  FakeScan scan;
  Pose2 robot;
  scan.make(robot, walls);
  f.on_loss(track_at(2.5f, 0.0f, 1.2f, 0.1f), robot, &scan.view);
  Observation miss;
  for (int i = 0; i < 120; ++i) {
    robot.x += 0.04f;
    robot.yaw = 0.4f * std::sin(0.07f * i);
    miss.robot = robot;
    scan.make(robot, walls);
    outs->push_back(f.step(robot, &scan.view, &miss, i % 4 ? 1 : 0, 0.1f));
    if (!check_boxes) continue;
    // Every nonzero state lies inside its support box.
    const int W = f.window_cells();
    const CellBox bb = f.debug_box_belief(), sb = f.debug_box_stopped();
    for (int c = 0; c < f.num_cells(); ++c) {
      const int x = c % W, y = c / W;
      bool any = false;
      for (int h = 0; h < kHeadings; ++h)
        any |= f.belief(c, h) != 0.0f;
      if (any) {
        ASSERT_TRUE(x >= bb.x0 && x <= bb.x1 && y >= bb.y0 && y <= bb.y1) << "tick " << i;
      }
      if (f.stopped()[c] != 0.0f) {
        ASSERT_TRUE(x >= sb.x0 && x <= sb.x1 && y >= sb.y0 && y <= sb.y1) << "tick " << i;
      }
    }
  }
}

TEST(Skips, SameResultAsFullPasses) {
  for (BlockedMode mode : {BlockedMode::DROP, BlockedMode::REDIRECT}) {
    SearchFilter a, b;
    std::vector<SearchOutput> oa, ob;
    run_scenario(a, &oa, mode, false, false);
    run_scenario(b, &ob, mode, true, false);
    ASSERT_EQ(oa.size(), ob.size());
    for (size_t i = 0; i < oa.size(); ++i) {
      ASSERT_EQ(oa[i].mode, ob[i].mode) << "tick " << i;
      ASSERT_EQ(oa[i].target.x, ob[i].target.x) << "tick " << i;
      ASSERT_EQ(oa[i].target.y, ob[i].target.y) << "tick " << i;
      ASSERT_EQ(oa[i].intercept.x, ob[i].intercept.x) << "tick " << i;
      ASSERT_EQ(oa[i].intercept.y, ob[i].intercept.y) << "tick " << i;
      ASSERT_EQ(oa[i].path.size, ob[i].path.size) << "tick " << i;
      ASSERT_EQ(oa[i].p_detect, ob[i].p_detect) << "tick " << i;
    }
    const size_t N = a.num_cells() * sizeof(float);
    EXPECT_EQ(belief_copy(a), belief_copy(b));
    EXPECT_EQ(std::memcmp(a.stopped(), b.stopped(), N), 0);
    EXPECT_EQ(a.out_of_window(), b.out_of_window());
  }
}

TEST(Skips, BoxCoversSupport) {
  SearchFilter f;
  std::vector<SearchOutput> outs;
  run_scenario(f, &outs, BlockedMode::DROP, false, true);
  // Early in the search the support is much smaller than the window.
  EXPECT_LT(outs.size(), 200u);
}

// The coarse copy for the forecast keeps the mass and puts it in the right place.
TEST(Belief, LoadFromCoarserGridConservesMass) {
  Rig r(quiet_params());
  r.set_occ({});
  TrackInit t = track_at(1.3f, -0.7f, 0.8f, 0.2f);
  t.cov[0] = t.cov[3] = 0.3f;
  r.seed(t);
  r.fc.begin(r.bel, r.occ, Pose2{}, 0.0f);  // slot 0 = the resampled belief
  r.fc.advance(-1);
  const Grid& cg = r.fc.grid();
  double sum = 0, sx = 0, sy = 0;
  for (int c = 0; c < cg.N; ++c) {
    const double b = r.fc.slot(0)[c];
    sum += b;
    sx += b * cg.centre(c).x;
    sy += b * cg.centre(c).y;
  }
  EXPECT_NEAR(sum, 1.0, 1e-5);
  EXPECT_NEAR(sx / sum, 1.3, 0.5);  // within half a coarse cell of the loss point
  EXPECT_NEAR(sy / sum, -0.7, 0.5);
}

}  // namespace
}  // namespace test
}  // namespace leader_search
