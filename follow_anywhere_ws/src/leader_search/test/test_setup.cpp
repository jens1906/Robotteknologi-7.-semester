// Params, init, arena and the zero-allocation guarantee.
#include "test_util.hpp"

namespace leader_search {
namespace test {
namespace {

TEST(Params, YamlMatchesDefaults) {
  Params p;
  std::string err;
  ASSERT_TRUE(load_params(LEADER_SEARCH_CONFIG, &p, &err)) << err;
  const Params d;
  EXPECT_EQ(p.window_cells, d.window_cells);
  EXPECT_FLOAT_EQ(p.window_radius, 15.0f);
  EXPECT_FLOAT_EQ(p.resolution, d.resolution);
  EXPECT_FLOAT_EQ(p.sigma_h, d.sigma_h);
  EXPECT_FLOAT_EQ(p.cam_fov, d.cam_fov);
  EXPECT_EQ(p.blocked_mode, BlockedMode::DROP);
  EXPECT_FLOAT_EQ(p.occ_l_hit, d.occ_l_hit);
  EXPECT_FLOAT_EQ(p.occ_decay, d.occ_decay);
  EXPECT_EQ(p.forecast_steps, d.forecast_steps);
  EXPECT_FLOAT_EQ(p.forecast_dt, d.forecast_dt);
  EXPECT_EQ(p.coverage_enabled, d.coverage_enabled);
  EXPECT_EQ(p.opt_iters, d.opt_iters);
  EXPECT_FLOAT_EQ(p.switch_margin, d.switch_margin);
  EXPECT_FLOAT_EQ(p.switch_rel, d.switch_rel);
  EXPECT_FLOAT_EQ(p.switch_hold, d.switch_hold);
  EXPECT_FLOAT_EQ(p.occ_free_inf, d.occ_free_inf);
  for (int k = 0; k < kPdBins; ++k) EXPECT_FLOAT_EQ(p.p_d[k], d.p_d[k]);
}

TEST(Params, RejectsInvalid) {
  std::string err;
  Params p;
  p.window_cells = 2;
  EXPECT_FALSE(validate(p, &err));
  p = Params{};
  p.p_d[3] = 1.0f;
  EXPECT_FALSE(validate(p, &err));
  p = Params{};
  p.occ_l_occ = 1.0f;  // above l_hit: one hit could never make a wall
  EXPECT_FALSE(validate(p, &err));
  p = Params{};
  p.forecast_steps = 0;
  EXPECT_FALSE(validate(p, &err));
  SearchFilter f;
  EXPECT_FALSE(f.init(p, &err));
  EXPECT_TRUE(validate(Params{}, &err)) << err;
}

TEST(Arena, CountingPassMatchesAndAligns) {
  Arena count;
  auto a = count.alloc<float>(3);
  auto b = count.alloc<uint8_t>(5);
  EXPECT_TRUE(count.counting());
  EXPECT_EQ(a.data(), nullptr);
  EXPECT_EQ(b.size(), 5);
  EXPECT_EQ(count.used(), 2 * Arena::kAlign);
  Arena real;
  ASSERT_TRUE(real.reserve(count.used()));
  auto c = real.alloc<float>(3);
  auto d = real.alloc<uint8_t>(5);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(c.data()) % Arena::kAlign, 0u);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(d.data()) % Arena::kAlign, 0u);
  EXPECT_EQ(real.used(), count.used());
  EXPECT_GE(real.bytes(), real.used());
}

TEST(Init, ArenaNearSpecBudget) {
  SearchFilter f;
  ASSERT_TRUE(f.init(test_params()));
  // About 210 KB at the spec's 20 x 20 window: belief (planes padded by a row), planner scratch,
  // 32-bit edge tables, forecast, and the optimiser's visibility cache (~85 KB).
  EXPECT_LT(f.arena_bytes(), 240u * 1024u);
  EXPECT_EQ(f.mode(), Mode::TRACKING);
}

TEST(Init, RoundWindowAtDefaults) {
  SearchFilter f;
  ASSERT_TRUE(f.init(Params{}));  // 15 m radius at 0.5 m: 60 x 60 cells
  EXPECT_EQ(f.window_cells(), 60);
  EXPECT_LT(f.arena_bytes(), 1500u * 1024u);
  EXPECT_GE(f.cell_of({14.0f, 0.25f}), 0);
  EXPECT_EQ(f.cell_of({11.0f, 11.0f}), -1);  // in the square, outside the circle
  EXPECT_GE(f.cell_of({10.0f, 10.0f}), 0);
  // Mass never enters the corners: it leaves to out_of_window at the circle.
  Params p;
  p.stopped_enabled = false;
  p.tail_cut = 0.0f;  // exact conservation below
  SearchFilter g;
  ASSERT_TRUE(g.init(p));
  std::vector<uint8_t> occ(g.num_cells(), kFree);
  g.debug_set_occ(occ.data());
  g.on_loss(track_at(9.0f, 9.0f, 1.5f, 1.5f), Pose2{}, nullptr);
  const int W = g.window_cells();
  for (int i = 0; i < 80; ++i) {
    g.debug_filter_tick(Pose2{}, nullptr, nullptr, 0.1f);
    ASSERT_NEAR(g.last_total(), 1.0, 1e-5);
  }
  for (int c = 0; c < g.num_cells(); ++c) {
    const float dx = (c % W - W / 2) * 0.5f, dy = (c / W - W / 2) * 0.5f;
    if (std::hypot(dx, dy) > 15.0f) {
      ASSERT_EQ(g.belief(c, 1), 0.0f);
    }
  }
  EXPECT_GT(g.out_of_window(), 0.3f);
  // A loss point beyond the circle is clamped onto it.
  g.on_loss(track_at(20.0f, 0.0f, 1.0f, 0.0f), Pose2{}, nullptr);
  SearchOutput out = g.step(Pose2{}, nullptr, nullptr, 0, 0.1f);
  EXPECT_TRUE(out.mode == Mode::SEARCH || out.mode == Mode::GIVE_UP);
}

// Every path through step(): TRACKING with occupancy upkeep, loss, SEARCH with forecast and
// coverage optimisation, GIVE_UP, reacquisition.
TEST(Alloc, ZeroAllocationsAcross1000Steps) {
  for (bool coverage : {true, false}) {
    Params p = test_params();
    p.coverage_enabled = coverage;
    p.t_max = 15.0f;  // reach GIVE_UP within the run
    SearchFilter f;
    ASSERT_TRUE(f.init(p));
    std::vector<Seg> walls = {{-3, -2, 6, -2}, {-3, 2, 6, 2}, {2, 0.5f, 2, 2}};
    FakeScan scan;
    scan.make(Pose2{}, walls);
    Observation match = seen_at(1.5f, 0, 1.0f, 0), miss;
    f.step(Pose2{}, &scan.view, &match, 1, 0.1f);  // TRACKING with a track
    counting = true;
    allocs = 0;
    Pose2 robot;
    for (int i = 0; i < 1000; ++i) {
      robot.x += 0.03f;  // drives window shifts
      robot.yaw = 0.2f * std::sin(i * 0.05f);
      miss.robot = robot;
      scan.view.seq = static_cast<uint32_t>(i / 2 + 1);  // a new scan every other tick
      const bool reacquire = i % 400 == 399;
      f.step(robot, &scan.view, reacquire ? &match : &miss, 1, 0.1f);
    }
    counting = false;
    EXPECT_EQ(allocs.load(), 0) << "coverage " << coverage;
  }
}

}  // namespace
}  // namespace test
}  // namespace leader_search
