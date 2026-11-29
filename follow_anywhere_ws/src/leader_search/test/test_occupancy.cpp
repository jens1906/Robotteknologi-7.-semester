// Occupancy (log-odds), the edge mask, and the camera model.
#include "test_util.hpp"

namespace leader_search {
namespace test {
namespace {

TEST(Walls, EdgeMaskNoCornerCutting) {
  SearchFilter f;
  ASSERT_TRUE(f.init(quiet_params()));
  f.on_loss(track_at(0, 0, 1, 0), Pose2{}, nullptr);
  const int W = f.window_cells();
  auto occ = occ_with(f, {{11, 11}});
  f.debug_set_occ(occ.data());
  auto e = [&](int x, int y, int h) { return f.edge_open()[(y * W + x) * kHeadings + h]; };
  EXPECT_EQ(e(10, 11, 0), kEdgeBlocked);  // into the obstacle
  EXPECT_EQ(e(10, 11, 1), kEdgeBlocked);  // diagonal past it
  EXPECT_EQ(e(10, 11, 7), kEdgeBlocked);
  EXPECT_EQ(e(10, 10, 1), kEdgeBlocked);  // diagonal into it
  EXPECT_EQ(e(10, 10, 0), kEdgeOpen);
  EXPECT_EQ(e(11, 11, 4), kEdgeBlocked);  // out of the obstacle
  EXPECT_EQ(e(W - 1, 5, 0), kEdgeLeaves);
  EXPECT_EQ(e(0, 0, 5), kEdgeLeaves);
}

TEST(Occupancy, ScanRasterizesFreeAndOccupied) {
  SearchFilter f;
  ASSERT_TRUE(f.init(quiet_params()));
  FakeScan scan;
  scan.make(Pose2{}, {{2.1f, -3, 2.1f, 3}});
  // Lost away from the probed cells (the occupancy around the loss point is cleared).
  f.on_loss(track_at(-1.5f, 1.5f, 1, 0), Pose2{}, &scan.view);
  EXPECT_EQ(f.occ()[f.cell_of({1.0f, 0.1f})], kFree);
  EXPECT_EQ(f.occ()[f.cell_of({2.2f, 0.1f})], kOccupied);  // one hit is enough for a wall
  EXPECT_EQ(f.occ()[f.cell_of({3.5f, 0.1f})], kUnknown);   // behind the wall
  // Next scan misses the wall (blind sector): the wall decays but stays.
  FakeScan empty;
  empty.make(Pose2{}, {});
  for (float& r : empty.ranges) r = std::numeric_limits<float>::quiet_NaN();
  f.step(Pose2{}, &empty.view, nullptr, 0, 0.1f);
  EXPECT_EQ(f.occ()[f.cell_of({2.2f, 0.1f})], kOccupied);
}

// A beam without a return (inf) is no evidence of free space by default: the scan is built from
// obstacle points, and inf covers the blind sector behind the robot. A wall seen before survives
// any number of such scans; with occ_free_inf the beams clear out to that range.
TEST(Occupancy, InfBeamsDoNotClearWalls) {
  for (const float free_inf : {0.0f, 4.0f}) {
    Params p = quiet_params();
    p.occ_free_inf = free_inf;
    Rig r(p);
    const int c = r.g.cell_of({2.2f, 0.1f});
    const int near = r.g.cell_of({1.0f, 0.1f});
    FakeScan wall, none;
    wall.make(Pose2{}, {{2.1f, -3, 2.1f, 3}});
    none.make(Pose2{}, {});  // all inf
    for (int i = 0; i < 10; ++i) r.occ.rasterize(Pose2{}, &wall.view);
    for (int i = 0; i < 30; ++i) r.occ.rasterize(Pose2{}, &none.view);
    if (free_inf == 0.0f) {
      EXPECT_TRUE(r.occ.occupied(c));
    } else {
      EXPECT_FALSE(r.occ.occupied(c));
      EXPECT_EQ(r.occ.values()[near], kFree);
      EXPECT_NE(r.occ.values()[r.g.cell_of({4.6f, 0.1f})], kFree);  // beyond occ_free_inf
    }
  }
}

// The leader is in the scan: while tracking its returns are not walls, and at the loss the seed
// is not put into a footprint it left earlier.
TEST(Occupancy, LeaderReturnsAreNoWalls) {
  Params p = quiet_params();
  Rig r(p);
  FakeScan person;
  person.make(Pose2{}, {{2.1f, -0.2f, 2.1f, 0.2f}});  // a short "wall": the leader at (2.2, 0)
  r.occ.set_exclusion({2.2f, 0.0f}, p.leader_clear);
  for (int i = 0; i < 5; ++i) {
    person.view.seq = 0;
    r.occ.rasterize(Pose2{}, &person.view);
  }
  EXPECT_FALSE(r.occ.occupied(r.g.cell_of({2.2f, 0.1f})));
  EXPECT_EQ(r.occ.values()[r.g.cell_of({1.0f, 0.1f})], kFree);  // the beam is free up to it
  r.occ.set_exclusion({}, 0.0f);
  r.occ.rasterize(Pose2{}, &person.view, true);
  EXPECT_TRUE(r.occ.occupied(r.g.cell_of({2.2f, 0.1f})));  // without: a hit
  r.occ.clear_disc({2.2f, 0.0f}, p.leader_clear);
  EXPECT_EQ(r.occ.values()[r.g.cell_of({2.2f, 0.1f})], kUnknown);
}

TEST(Occupancy, SeedAvoidsTheLeadersFootprint) {
  SearchFilter f;
  ASSERT_TRUE(f.init(quiet_params()));
  FakeScan person;
  person.make(Pose2{}, {{2.1f, -0.3f, 2.1f, 0.3f}});
  // Tracking with the leader at (2.3, 0): its returns never become walls; at the loss the seed
  // has mass where the leader was.
  Observation seen;
  seen.matched = seen.has_track = true;
  seen.track = track_at(2.3f, 0.0f, 0.5f, 0.0f);
  f.step(Pose2{}, &person.view, &seen, 1, 0.1f);
  EXPECT_FALSE(f.occupancy().occupied(f.cell_of({2.25f, 0.1f})));
  float near = 0.0f;
  f.on_loss(seen.track, Pose2{}, nullptr);
  std::vector<float> m(f.num_cells());
  f.belief_marginal(m.data());
  for (int c = 0; c < f.num_cells(); ++c)
    if (dist(f.cell_centre(c), {2.3f, 0.0f}) < 0.8f) near += m[c];
  EXPECT_GT(near, 0.3f);
}

// Bayesian evidence: a wall seen many times survives blind scans and a few misses (sensor noise,
// a beam slipping past), but clears once the free evidence outweighs it.
TEST(Occupancy, WallPersistsThenClearsOnFreeEvidence) {
  Params p = quiet_params();
  Rig r(p);
  const Vec2 wall_pt{2.2f, 0.1f};
  const int c = r.g.cell_of(wall_pt);
  FakeScan wall, open, blind;
  wall.make(Pose2{}, {{2.1f, -3, 2.1f, 3}});
  open.make(Pose2{}, {{5.1f, -6, 5.1f, 6}});  // the wall is gone: beams pass through c
  blind.make(Pose2{}, {});
  for (float& x : blind.ranges) x = std::numeric_limits<float>::quiet_NaN();
  for (int i = 0; i < 10; ++i) r.occ.rasterize(Pose2{}, &wall.view);
  EXPECT_FLOAT_EQ(r.occ.log_odds()[c], p.occ_l_max);  // saturated
  for (int i = 0; i < 20; ++i) r.occ.rasterize(Pose2{}, &blind.view);  // 2 s blind
  EXPECT_TRUE(r.occ.occupied(c));
  int misses = 0;
  while (r.occ.occupied(c) && misses < 100) {
    r.occ.rasterize(Pose2{}, &open.view);
    ++misses;
  }
  EXPECT_GE(misses, 4);  // a few contrary scans do not open a known wall
  EXPECT_LE(misses, 12);
  for (int i = 0; i < 5; ++i) r.occ.rasterize(Pose2{}, &open.view);
  EXPECT_EQ(r.occ.values()[c], kFree);
}

TEST(Occupancy, SameScanSequenceCountsOnce) {
  Rig r(quiet_params());
  FakeScan wall;
  wall.make(Pose2{}, {{2.1f, -3, 2.1f, 3}});
  wall.view.seq = 7;
  const int c = r.g.cell_of({2.2f, 0.1f});
  r.occ.rasterize(Pose2{}, &wall.view);
  const float l1 = r.occ.log_odds()[c];
  for (int i = 0; i < 5; ++i) r.occ.rasterize(Pose2{}, &wall.view);  // the node resends it
  EXPECT_EQ(r.occ.log_odds()[c], l1);
  wall.view.seq = 8;
  r.occ.rasterize(Pose2{}, &wall.view);
  EXPECT_GT(r.occ.log_odds()[c], l1);
}

TEST(Occupancy, ShiftMovesEvidenceWithTheWindow) {
  Rig r(quiet_params());
  r.set_occ({{14, 10}});
  const float l = r.occ.log_odds()[10 * r.g.W + 14];
  r.occ.shift(2, 0);  // window moves +2 cells: the wall is now at x = 12
  EXPECT_TRUE(r.occ.occupied(10 * r.g.W + 12));
  EXPECT_EQ(r.occ.log_odds()[10 * r.g.W + 12], l);
  EXPECT_EQ(r.occ.values()[10 * r.g.W + r.g.W - 1], kUnknown);  // new column
}

// Tracking keeps the map: a wall the lidar saw while following is there when the search starts,
// although the last scan does not show it.
TEST(Occupancy, SearchStartsWithTheMapFromTracking) {
  SearchFilter f;
  ASSERT_TRUE(f.init(test_params()));
  FakeScan wall, blind;
  wall.make(Pose2{}, {{2.1f, -3, 2.1f, 3}});
  blind.make(Pose2{}, {});
  for (float& x : blind.ranges) x = std::numeric_limits<float>::quiet_NaN();
  Observation hit = seen_at(1.0f, 0, 0.5f, 0), miss;
  for (int i = 0; i < 5; ++i) f.step(Pose2{}, &wall.view, &hit, 1, 0.1f);
  SearchOutput out;
  for (int i = 0; i < 4 && out.mode == Mode::TRACKING; ++i)
    out = f.step(Pose2{}, &blind.view, &miss, 1, 0.1f);
  ASSERT_EQ(out.mode, Mode::SEARCH);
  EXPECT_TRUE(f.occupancy().occupied(f.cell_of({2.2f, 0.1f})));
}

TEST(Occupancy, DownsampleKeepsWallsAndDoors) {
  Rig r(quiet_params());
  // A wall one fine cell thick along window x = 14 with a door of 2 fine cells (1 m).
  std::vector<std::pair<int, int>> wall;
  for (int y = 0; y < r.g.W; ++y)
    if (y != 10 && y != 11) wall.push_back({14, y});
  r.set_occ(wall);
  r.fc.begin(r.bel, r.occ, Pose2{}, 0.0f);
  r.fc.advance(-1);
  const Grid& cg = r.fc.grid();
  const OccupancyMap& co = r.fc.occupancy();
  EXPECT_TRUE(co.occupied(cg.cell_of({2.25f, -2.5f})));  // wall
  EXPECT_TRUE(co.occupied(cg.cell_of({2.25f, 2.5f})));
  EXPECT_FALSE(co.occupied(cg.cell_of({2.25f, 0.25f})));  // the door
  EXPECT_FALSE(co.occupied(cg.cell_of({0.5f, 0.5f})));
}

TEST(Observe, CastListMatchesTheMask) {
  Rig r(test_params());
  std::vector<std::pair<int, int>> wall;
  for (int y = 8; y < 12; ++y) wall.push_back({14, y});
  r.set_occ(wall);
  for (float yaw : {0.0f, 0.7f, -2.0f, 3.0f}) {
    const Pose2 pose{0.3f, -0.2f, yaw};
    r.cam.cast(pose, r.occ);
    std::vector<uint8_t> mask(r.cam.seen(), r.cam.seen() + r.g.N);
    r.cam.clear();
    std::vector<int32_t> cells(r.g.N);
    std::vector<uint8_t> bins(r.g.N);
    const int n = r.cam.cast_list(pose, r.occ, cells.data(), bins.data(), r.g.N);
    int n_mask = 0;
    for (uint8_t v : mask) n_mask += v != 0;
    EXPECT_EQ(n, n_mask) << "yaw " << yaw;
    for (int i = 0; i < n; ++i) EXPECT_EQ(bins[i], mask[cells[i]]);
    for (int c = 0; c < r.g.N; ++c) ASSERT_EQ(r.cam.seen()[c], 0) << "cast_list left marks";
  }
}

}  // namespace
}  // namespace test
}  // namespace leader_search
