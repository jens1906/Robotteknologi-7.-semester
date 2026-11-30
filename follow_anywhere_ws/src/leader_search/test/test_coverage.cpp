// Search path: intercept, planner output, and the coverage optimiser.
#include "test_util.hpp"

namespace leader_search {
namespace test {
namespace {

// A plan that turns in place and looks at q.
SearchPlan stare_at(const Pose2& robot, Vec2 q) {
  SearchPlan s;
  s.n = 1;
  s.wp[0] = xy(robot);
  s.goal = q;
  for (int i = 0; i < SearchPlan::kMaxWp; ++i) s.look[i] = q, s.motion[i] = 0;
  return s;
}

SearchOutput first_search_tick(SearchFilter& f, const std::vector<std::pair<int, int>>& walls,
                               const TrackInit& t, const Pose2& robot = Pose2{}) {
  auto occ = occ_with(f, walls);
  f.debug_set_occ(occ.data());
  f.on_loss(t, robot, nullptr);
  return f.step(robot, nullptr, nullptr, 0, 0.1f);
}

// ------------------------------------------------------------------------------------------------
// Objective

TEST(Coverage, DetectionProbabilityIsAProbability) {
  Params p = test_params();
  Rig r(p);
  r.set_occ(t_junction_cells(r.g.W));
  r.seed(track_at(0.75f, 0.25f, 1.0f, 0));
  r.forecast(Pose2{}, 0.0f);
  r.plan_all(Pose2{});
  for (float yaw : {0.0f, 1.0f, -1.5f, 3.0f}) {
    const Pose2 robot{0, 0, yaw};
    for (Vec2 q : {Vec2{3, 0}, Vec2{2, 3}, Vec2{-2, 0}}) {
      SearchPlan s = stare_at(robot, q);
      r.cov.score(&s, robot, r.fc, 0.0f);
      EXPECT_GE(s.P, 0.0f);
      EXPECT_LE(s.P, 1.0f);
      EXPECT_FLOAT_EQ(s.J, s.P - p.time_weight * s.T);
    }
  }
}

// A leader that does not move, looked at K times: exactly b (1 - (1 - p_d)^K) for the mass b in
// view. The miss memory makes repeated looks at the same cell worth less and less.
TEST(Coverage, StaticLeaderGivesExactRepeatedLookProbability) {
  Params p = test_params();
  for (float& pd : p.p_d) pd = 0.2f;
  p.p_stop0 = 1.0f;  // all mass stopped and staying
  p.lambda_go = 0.0f;
  p.cam_fov = 2.0f * kPi;  // sees everything in range: b = 1
  Rig r(p);
  r.set_occ({});
  TrackInit t = track_at(1.75f, 0.25f, 0.2f, 0.0f);
  r.seed(t);
  r.forecast(Pose2{}, 0.0f);
  SearchPlan s = stare_at(Pose2{}, t.p);
  r.cov.score(&s, Pose2{}, r.fc, 0.0f);
  const int K = r.fc.steps();  // one look per slot after now
  EXPECT_NEAR(s.P, 1.0 - std::pow(0.8, K), 1e-3);
}

// The objective rewards looking where the forecast mass is.
TEST(Coverage, LookingAtTheMassScoresHigherThanAway) {
  Rig r(test_params());
  r.set_occ({});
  r.seed(track_at(2.25f, 0.25f, 0.3f, 0));
  r.forecast(Pose2{}, 0.0f);
  const Pose2 facing{0, 0, 0}, back{0, 0, kPi};  // already turned: no time spent turning
  SearchPlan at = stare_at(facing, {3, 0.25f}), away = stare_at(back, {-3, 0.25f});
  r.cov.score(&at, facing, r.fc, 0.0f);
  r.cov.score(&away, back, r.fc, 0.0f);
  EXPECT_GT(at.P, 0.5f);
  EXPECT_LT(away.P, 0.1f);
}

// ------------------------------------------------------------------------------------------------
// Intercept and planner output (baseline: the shortest path, facing the intercept)

TEST(Planner, PathGoesAroundWallAndFacesIntercept) {
  SearchFilter f;
  const Params p = baseline_params();
  ASSERT_TRUE(f.init(p));
  // Wall at odom x = 1.5 from y = -3 to y = 1.5; leader lost behind it, walking +y.
  std::vector<std::pair<int, int>> wall;
  for (int y = 4; y < 13; ++y) wall.push_back({13, y});
  SearchOutput out = first_search_tick(f, wall, track_at(2.75f, -1.25f, 0.0f, 0.5f));
  ASSERT_TRUE(out.path_valid);
  const PathView& path = out.path;
  ASSERT_GT(path.size, 10);
  EXPECT_FLOAT_EQ(path.poses[0].x, 0.0f);
  EXPECT_FLOAT_EQ(path.poses[0].y, 0.0f);
  // The path stops `standoff` before the intercept and faces it.
  const Pose2& end = path.poses[path.size - 1];
  EXPECT_GT(std::hypot(end.x - out.intercept.x, end.y - out.intercept.y), 0.3f);
  EXPECT_LE(std::hypot(end.x - out.intercept.x, end.y - out.intercept.y), p.standoff + 1e-3f);
  for (int i = 0; i < path.size; ++i) {
    const Pose2& q = path.poses[i];
    const int c = f.cell_of({q.x, q.y});
    ASSERT_GE(c, 0);
    EXPECT_NE(f.occ()[c], kOccupied) << "pose " << i;
    if (i > 0) {
      const float step = std::hypot(q.x - path.poses[i - 1].x, q.y - path.poses[i - 1].y);
      EXPECT_LE(step, p.path_spacing + 1e-4f);
    }
    // Faces the intercept, or, while driving, turns towards it as far as the full-vision sector
    // off the travel direction allows (further round the MPC cannot drive).
    if (std::hypot(out.intercept.x - q.x, out.intercept.y - q.y) > 0.3f && i > 0 &&
        i + 1 < path.size) {
      const Pose2& nx = path.poses[i + 1];
      const Pose2& pv = path.poses[i - 1];
      const float travel = std::atan2(nx.y - q.y, nx.x - q.x);
      if (std::fabs(wrap_angle(travel - std::atan2(q.y - pv.y, q.x - pv.x))) > 1e-3f) continue;  // corner
      const float face = std::atan2(out.intercept.y - q.y, out.intercept.x - q.x);
      const float lim = p.sector_full - 0.1f;
      const float off = wrap_angle(face - travel);
      const float want = travel + std::min(lim, std::max(-lim, off));
      EXPECT_NEAR(wrap_angle(q.yaw - want), 0, 2e-3) << "pose " << i;
    }
  }
  float ymax = -1e9;  // around the end of the wall (y > 1.5)
  for (int i = 0; i < path.size; ++i) ymax = std::max(ymax, path.poses[i].y);
  EXPECT_GT(ymax, 1.5f);
}

TEST(Planner, WithinStandoffTurnsInPlaceTowardsIntercept) {
  SearchFilter f;
  ASSERT_TRUE(f.init(baseline_params()));
  // Leader stopped 0.75 m to the robot's left; the robot faces +x.
  SearchOutput out = first_search_tick(f, {}, track_at(0.25f, 0.75f, 0.0f, 0.0f));
  ASSERT_TRUE(out.path_valid);
  ASSERT_EQ(out.path.size, 1);
  EXPECT_FLOAT_EQ(out.path.poses[0].x, 0.0f);
  EXPECT_NEAR(out.path.poses[0].yaw, std::atan2(out.intercept.y, out.intercept.x), 1e-4);
}

TEST(Planner, VisionSectorTravelTimeTurnsBeforeGoingBackwards) {
  // Leader behind the robot walking towards it. Facing away, the robot first turns for
  // (pi - 1.4) / 0.5 = 3.5 s, so its intercept lies further along the leader's way.
  auto run = [](float yaw) {
    Params p = baseline_params();
    p.stopped_enabled = false;  // the intercept of a leader that keeps walking
    p.sigma_h = 0.1f;
    SearchFilter f;
    EXPECT_TRUE(f.init(p));
    auto occ = occ_with(f, corridor_cells(f.window_cells()));
    f.debug_set_occ(occ.data());
    f.on_loss(track_at(-3.75f, 0.25f, 0.6f, 0), Pose2{0, 0, yaw}, nullptr);
    return f.step(Pose2{0, 0, yaw}, nullptr, nullptr, 0, 0.1f);
  };
  const SearchOutput facing = run(kPi), away = run(0.0f);
  EXPECT_LT(facing.intercept.x, -1.0f);
  EXPECT_GT(away.intercept.x, facing.intercept.x + 0.5f);
}

// The intercept is the earliest forecast peak the robot reaches in time.
TEST(Planner, InterceptIsEarliestReachablePeak) {
  Params p = baseline_params();
  p.stopped_enabled = false;
  Rig r(p);
  r.set_occ(corridor_cells(r.g.W));
  r.seed(track_at(3.75f, 0.25f, -0.6f, 0));  // walking towards the robot
  r.forecast(Pose2{}, 0.0f);
  PathView path;
  const auto res = r.plan(Pose2{}, 0.0f, &path);
  ASSERT_TRUE(res.valid);
  // Robot at 0.5 m/s facing the leader, which closes at 0.6 m/s: they meet near x = 1.6 m.
  EXPECT_GT(res.goal.x, 0.5f);
  EXPECT_LT(res.goal.x, 3.0f);
}

// ------------------------------------------------------------------------------------------------
// Coverage optimiser

// The optimiser only accepts improvements of J over the shortest-path plan it starts from.
TEST(Coverage, NeverWorseThanTheShortestPath) {
  struct Scene {
    std::vector<std::pair<int, int>> walls;
    TrackInit t;
    Pose2 robot;
  };
  const int W = 20;
  std::vector<std::pair<int, int>> room;  // a wall with a door at odom y in [0, 1)
  for (int y = 0; y < W; ++y)
    if (y != 10 && y != 11) room.push_back({14, y});
  const std::vector<Scene> scenes = {
      {t_junction_cells(W), track_at(0.75f, 0.25f, 1.0f, 0), Pose2{}},
      {room, track_at(2.75f, 0.25f, 0.8f, 0.3f), Pose2{0, -2, 0.5f}},
      {corridor_cells(W), track_at(-1.75f, 0.25f, -0.8f, 0), Pose2{}},
      {{}, track_at(2.0f, 2.0f, 0.5f, 0.5f), Pose2{0, 0, -1.0f}},
  };
  for (size_t i = 0; i < scenes.size(); ++i) {
    Params pc = test_params(), pb = baseline_params();
    pc.time_weight = pb.time_weight = 0.0f;  // compare detection probability alone
    SearchFilter fc, fb;
    ASSERT_TRUE(fc.init(pc));
    ASSERT_TRUE(fb.init(pb));
    const SearchOutput oc = first_search_tick(fc, scenes[i].walls, scenes[i].t, scenes[i].robot);
    const SearchOutput ob = first_search_tick(fb, scenes[i].walls, scenes[i].t, scenes[i].robot);
    ASSERT_TRUE(oc.path_valid) << "scene " << i;
    ASSERT_TRUE(ob.path_valid) << "scene " << i;
    EXPECT_GE(oc.p_detect, ob.p_detect - 1e-6f) << "scene " << i;
  }
}

// The leader went through a door into a side room. The shortest path drives at the door facing
// the room's forecast peak; the optimiser re-times where the camera points on the way (first the
// way ahead, then through the door) and sees more of the mass.
TEST(Coverage, LooksThroughTheDoorway) {
  const int W = 20;
  // Wall along odom y = 1 (window row 12), door x in [0.5, 2): its middle is clear enough for the MPC
  // (a 1 m door is not: the planner treats it as a last resort).
  std::vector<std::pair<int, int>> walls;
  for (int x = 0; x < W; ++x)
    if (x < 11 || x > 13) walls.push_back({x, 12});
  Params pc = test_params(), pb = baseline_params();
  SearchFilter fc, fb;
  ASSERT_TRUE(fc.init(pc));
  ASSERT_TRUE(fb.init(pb));
  const TrackInit t = track_at(1.25f, 1.75f, 0.0f, 0.8f);  // just through the door, walking away
  const Pose2 robot{-2.0f, -1.0f, 0.0f};
  const SearchOutput oc = first_search_tick(fc, walls, t, robot);
  const SearchOutput ob = first_search_tick(fb, walls, t, robot);
  ASSERT_TRUE(oc.path_valid);
  EXPECT_GT(oc.p_detect, ob.p_detect + 0.03f);
  // Every pose is collision-free.
  for (int i = 0; i < oc.path.size; ++i) {
    const int c = fc.cell_of({oc.path.poses[i].x, oc.path.poses[i].y});
    ASSERT_GE(c, 0);
    EXPECT_NE(fc.occ()[c], kOccupied) << "pose " << i;
  }
}

TEST(Coverage, DeterministicForTheSameInput) {
  SearchFilter a, b;
  ASSERT_TRUE(a.init(test_params()));
  ASSERT_TRUE(b.init(test_params()));
  std::vector<Seg> walls = {{-3, -1.5f, 8, -1.5f}, {-3, 1.5f, 4, 1.5f}, {3, 0.2f, 3.2f, 1.5f}};
  FakeScan scan;
  scan.make(Pose2{}, walls);
  a.on_loss(track_at(1.0f, 0.0f, 1.2f, 0.3f), Pose2{}, &scan.view);
  b.on_loss(track_at(1.0f, 0.0f, 1.2f, 0.3f), Pose2{}, &scan.view);
  Pose2 robot;
  Observation miss;
  for (int i = 0; i < 40; ++i) {
    robot.x += 0.04f;
    miss.robot = robot;
    scan.make(robot, walls);
    const SearchOutput oa = a.step(robot, &scan.view, &miss, i % 2, 0.1f);
    const SearchOutput ob = b.step(robot, &scan.view, &miss, i % 2, 0.1f);
    ASSERT_EQ(oa.path.size, ob.path.size) << "tick " << i;
    ASSERT_EQ(std::memcmp(oa.path.poses, ob.path.poses, oa.path.size * sizeof(Pose2)), 0);
    ASSERT_EQ(oa.p_detect, ob.p_detect);
  }
}

// Two nearly equal branches: the plan may not flip between them every tick.
TEST(Coverage, HysteresisKeepsThePlanBetweenNearlyEqualBranches) {
  SearchFilter f;
  ASSERT_TRUE(f.init(test_params()));
  auto occ = occ_with(f, t_junction_cells(f.window_cells()));
  f.debug_set_occ(occ.data());
  f.on_loss(track_at(0.75f, 0.25f, 1.0f, 0), Pose2{}, nullptr);
  int switches = 0, ticks = 0;
  for (int k = 0; k < 60; ++k) {
    SearchOutput out = f.step(Pose2{}, nullptr, nullptr, 0, 0.1f);
    if (out.mode != Mode::SEARCH) break;
    switches += out.target_switched;
    ++ticks;
  }
  EXPECT_GT(ticks, 30);
  EXPECT_LE(switches, 2);
}

// The robot drives the plan through the T-junction: no two branch switches within switch_hold
// (driving changes the view every tick, which used to flip the plan between the arms), and the
// target follows the forecast instead of staying where the first plan put it.
TEST(Coverage, DrivingDoesNotFlipBetweenBranches) {
  Params p = test_params();
  SearchFilter f;
  ASSERT_TRUE(f.init(p));
  auto occ = occ_with(f, t_junction_cells(f.window_cells()));
  f.debug_set_occ(occ.data());
  f.on_loss(track_at(0.75f, 0.25f, 1.0f, 0), Pose2{}, nullptr);
  Pose2 robot{};
  const float dt = 0.1f;
  float t = 0.0f, last_switch = -1e9f, min_gap = 1e9f;
  Vec2 first_target{}, last_target{};
  int ticks = 0;
  for (int k = 0; k < 80; ++k, t += dt) {
    SearchOutput out = f.step(robot, nullptr, nullptr, 0, dt);
    if (out.mode != Mode::SEARCH) break;
    if (!out.path_valid) continue;
    if (ticks++ == 0) first_target = out.target;
    last_target = out.target;
    if (out.target_switched) {
      min_gap = std::min(min_gap, t - last_switch);
      last_switch = t;
    }
    // Drive 0.04 m along the path (0.4 m/s), facing its pose.
    const PathView& path = out.path;
    const int i = std::min(path.size - 1, 1);
    const Vec2 d{path.poses[i].x - robot.x, path.poses[i].y - robot.y};
    const float len = std::hypot(d.x, d.y);
    if (len > 1e-3f) {
      const float s = std::min(len, 0.4f * dt) / len;
      robot = Pose2{robot.x + d.x * s, robot.y + d.y * s, path.poses[i].yaw};
    } else {
      robot.yaw = path.poses[i].yaw;
    }
  }
  EXPECT_GT(ticks, 30);
  EXPECT_GE(min_gap, p.switch_hold - 1e-3f);
  EXPECT_GT(dist(first_target, last_target), 0.1f);
}

TEST(Coverage, PathIsCollisionFreeAndEvenlySpaced) {
  SearchFilter f;
  const Params p = test_params();
  ASSERT_TRUE(f.init(p));
  std::vector<std::pair<int, int>> wall;
  for (int y = 4; y < 13; ++y) wall.push_back({13, y});
  const Pose2 robot{0, 0, 0.3f};
  const SearchOutput out = first_search_tick(f, wall, track_at(2.75f, -1.25f, 0.0f, 0.5f), robot);
  ASSERT_TRUE(out.path_valid);
  EXPECT_FLOAT_EQ(out.path.poses[0].x, 0.0f);
  EXPECT_FLOAT_EQ(out.path.poses[0].y, 0.0f);
  for (int i = 0; i < out.path.size; ++i) {
    const Pose2& q = out.path.poses[i];
    const int c = f.cell_of({q.x, q.y});
    ASSERT_GE(c, 0);
    EXPECT_NE(f.occ()[c], kOccupied) << "pose " << i;
    EXPECT_TRUE(std::isfinite(q.yaw));
    if (i > 0) {
      EXPECT_LE(std::hypot(q.x - out.path.poses[i - 1].x, q.y - out.path.poses[i - 1].y),
                p.path_spacing + 1e-4f);
    }
  }
  EXPECT_GT(out.p_detect, 0.0f);
  EXPECT_TRUE(std::isfinite(out.target.x) && std::isfinite(out.target.y));
}

}  // namespace
}  // namespace test
}  // namespace leader_search
