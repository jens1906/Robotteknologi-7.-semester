// Closed-loop evaluation of the search: a leader walks a ground-truth path, the robot follows it,
// loses it at a corner and searches with SearchFilter's path. Reports how often and how fast the
// leader is found again, per configuration, over many randomised trials.
//
//   ros2 run leader_search scenario_eval [trials] [scenes]
//
//   trials  per scene route and config (default 40)
//   scenes  all (default), easy, hard, or one scene by name (corridor+room, T-junction, pillars,
//           offices, S-bend, hide-and-seek)
//
// Easy scenes: the leader keeps walking around a corner. Hard scenes: it hides where the camera
// cannot see it from the obvious path and waits there (for a while or for good), or the loss
// happens far ahead around several corners.
//
// World: wall segments. Camera: frames at the tick rate; the leader is detected with p_d(range)
// when inside the FOV and range and not occluded by a wall (the filter's own camera model, so
// configurations are compared on equal terms). Robot: during TRACKING it pursues the leader;
// during SEARCH / GIVE_UP it follows /search/path like the MPC: a lookahead point for travel, the
// path pose's yaw for the camera, turn rate omega_max and the vision-sector speed limits.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "leader_search/search_filter.hpp"

using namespace leader_search;

namespace {

struct Seg {
  float x0, y0, x1, y1;
};

// Ray-segment intersection distance along (dx, dy) from p, or inf.
float ray_hit(Vec2 p, float dx, float dy, const Seg& s) {
  const float ex = s.x1 - s.x0, ey = s.y1 - s.y0, den = dx * ey - dy * ex;
  if (std::fabs(den) < 1e-9f) return kInf;
  const float wx = s.x0 - p.x, wy = s.y0 - p.y;
  const float t = (wx * ey - wy * ex) / den, u = (wx * dy - wy * dx) / den;
  return (t > 0 && u >= 0 && u <= 1) ? t : kInf;
}

bool blocked(Vec2 a, Vec2 b, const std::vector<Seg>& walls) {
  const float d = dist(a, b);
  if (d < 1e-4f) return false;
  const float dx = (b.x - a.x) / d, dy = (b.y - a.y) / d;
  for (const Seg& s : walls)
    if (ray_hit(a, dx, dy, s) < d) return true;
  return false;
}

// Distance from p to segment s.
float seg_dist(Vec2 p, const Seg& s) {
  const float ex = s.x1 - s.x0, ey = s.y1 - s.y0, l2 = ex * ex + ey * ey;
  float u = l2 > 0 ? ((p.x - s.x0) * ex + (p.y - s.y0) * ey) / l2 : 0.0f;
  u = std::min(1.0f, std::max(0.0f, u));
  return std::hypot(p.x - (s.x0 + u * ex), p.y - (s.y0 + u * ey));
}

struct Scan {
  std::vector<float> ranges;
  ScanView view;
  void make(const Pose2& robot, const std::vector<Seg>& walls, int beams = 720, float rmax = 12) {
    ranges.assign(beams, std::numeric_limits<float>::infinity());
    const float inc = 2.0f * kPi / beams;
    for (int i = 0; i < beams; ++i) {
      const float a = robot.yaw - kPi + i * inc;
      for (const Seg& s : walls) ranges[i] = std::min(ranges[i], ray_hit(xy(robot), std::cos(a), std::sin(a), s));
      if (ranges[i] >= rmax) ranges[i] = std::numeric_limits<float>::infinity();
    }
    const uint32_t seq = view.seq + 1;
    view = ScanView{ranges.data(), beams, -kPi, inc, 0.05f, rmax, Pose2{}};
    view.seq = seq;
  }
};

// A leader route: waypoints, and how long the leader waits on arriving at each (s).
struct Route {
  std::vector<Vec2> pts;
  std::vector<float> wait;  // per waypoint; missing = 0
};

// The leader walks a route at speed v, waiting at waypoints, then stands at its end.
struct Leader {
  Route route;
  float v = 1.0f;
  Vec2 at(float t) const {
    const auto& p = route.pts;
    for (size_t i = 0; i < p.size(); ++i) {
      const float w = i < route.wait.size() ? route.wait[i] : 0.0f;
      if (t <= w) return p[i];
      t -= w;
      if (i + 1 == p.size()) break;
      const float l = dist(p[i], p[i + 1]), tl = l / v;
      if (t <= tl) {
        const float f = tl > 0 ? t / tl : 0;
        return {p[i].x + f * (p[i + 1].x - p[i].x), p[i].y + f * (p[i + 1].y - p[i].y)};
      }
      t -= tl;
    }
    return p.back();
  }
  Vec2 vel(float t, float dt) const {  // over the last dt
    const Vec2 a = at(std::max(0.0f, t - dt)), b = at(t);
    return {(b.x - a.x) / dt, (b.y - a.y) / dt};
  }
};

struct Scenario {
  std::string name;
  std::vector<Seg> walls;
  std::vector<Route> routes;  // every route is run (the leader's choice, unknown to the search)
  Pose2 robot0;
  bool hard = false;
};

// Axis-aligned box of four wall segments (centre, half size).
void add_box(std::vector<Seg>* w, float x, float y, float h) {
  w->push_back({x - h, y - h, x + h, y - h});
  w->push_back({x + h, y - h, x + h, y + h});
  w->push_back({x + h, y + h, x - h, y + h});
  w->push_back({x - h, y + h, x - h, y - h});
}

std::vector<Scenario> scenarios() {
  std::vector<Scenario> out;
  {  // Corridor along x (y = +-1.5) with a side room through a door at x in [3, 4.2] (y = 1.5).
    Scenario s;
    s.name = "corridor+room";
    s.walls = {{-8, -1.5f, 20, -1.5f}, {-8, 1.5f, 3, 1.5f}, {4.2f, 1.5f, 20, 1.5f},
               {3, 1.5f, 3, 7}, {4.2f, 1.5f, 4.2f, 2.5f}, {4.2f, 2.5f, 9, 2.5f}, {3, 7, 9, 7},
               {9, 2.5f, 9, 7}};
    s.routes = {{{{0, 0}, {3.6f, 0}, {3.6f, 3.5f}, {7.5f, 5.5f}}, {}},  // into the room, far corner
                {{{0, 0}, {14, 0}}, {}},                                // straight on
                {{{0, 0}, {3.6f, 0}, {3.6f, 4}, {3.6f, 6.5f}}, {}}};    // into the room, to the back
    s.robot0 = {-2.0f, 0, 0};
    out.push_back(s);
  }
  {  // T-junction: corridor along x to a wall at x = 6, branches up and down (x in [4, 6]).
    Scenario s;
    s.name = "T-junction";
    s.walls = {{-8, -1, 4, -1}, {-8, 1, 4, 1}, {6, -10, 6, 10}, {4, 1, 4, 10}, {4, -1, 4, -10}};
    s.routes = {{{{0, 0}, {5, 0}, {5, 8}}, {}}, {{{0, 0}, {5, 0}, {5, -8}}, {}}};
    s.robot0 = {-2.0f, 0, 0};
    out.push_back(s);
  }
  {  // Open hall with pillars; the leader slips behind one and turns.
    Scenario s;
    s.name = "pillars";
    auto box = [&](float x, float y, float h) { add_box(&s.walls, x, y, h); };
    box(3, 0, 0.6f);
    box(3, 3.5f, 0.6f);
    box(3, -3.5f, 0.6f);
    box(7, 1.7f, 0.6f);
    box(7, -1.7f, 0.6f);
    s.routes = {{{{0, 0}, {2, 0.2f}, {4.2f, 0.2f}, {4.5f, 2.2f}, {9, 3}}, {}},
                {{{0, 0}, {2, -0.2f}, {4.2f, -0.2f}, {4.5f, -2.2f}, {9, -3}}, {}},
                {{{0, 0}, {2, 0.1f}, {4.2f, 0}, {8.5f, 0}, {8.5f, 4}}, {}}};
    s.robot0 = {-1.5f, 0, 0};
    out.push_back(s);
  }

  // ---- Hard scenes ----
  {  // Offices: corridor along x (y = +-1.3, x in [-4, 16]) with four 4 x 4 m rooms behind 1 m
     // doors, two on each side. The leader slips into a room and waits in the corner that cannot be
     // seen from the corridor; in one route it comes out again after 6 s and walks on.
    Scenario s;
    s.name = "offices";
    s.hard = true;
    struct Room {
      float x0, x1, d0, d1;  // room span and door span along x
      bool top;
    };
    const Room rooms[] = {{2, 6, 2.3f, 3.3f, true}, {5, 9, 7.8f, 8.8f, false},
                          {9, 13, 11.6f, 12.6f, true}, {11, 15, 11.2f, 12.2f, false}};
    const float cy = 1.3f, ry = 5.3f;  // corridor half width, room far wall
    for (int side = 0; side < 2; ++side) {  // corridor walls with door gaps, top then bottom
      const float y = side == 0 ? cy : -cy;
      float x = -4;
      for (const Room& r : rooms) {
        if (r.top != (side == 0)) continue;
        s.walls.push_back({x, y, r.d0, y});
        x = r.d1;
      }
      s.walls.push_back({x, y, 16, y});
    }
    s.walls.push_back({-4, -cy, -4, cy});
    s.walls.push_back({16, -cy, 16, cy});
    for (const Room& r : rooms) {
      const float y0 = r.top ? cy : -cy, y1 = r.top ? ry : -ry;
      s.walls.push_back({r.x0, y0, r.x0, y1});
      s.walls.push_back({r.x1, y0, r.x1, y1});
      s.walls.push_back({r.x0, y1, r.x1, y1});
    }
    s.routes = {{{{0, 0}, {2.8f, 0}, {2.8f, 2.6f}, {5.4f, 4.7f}}, {}},       // room A, far corner
                {{{0, 0}, {8.3f, 0}, {8.3f, -2.6f}, {5.6f, -4.7f}}, {}},     // room B, far corner
                {{{0, 0}, {12.1f, 0}, {12.1f, 2.6f}, {9.6f, 4.7f}}, {}},     // room C, far corner
                {{{0, 0}, {11.7f, 0}, {11.7f, -2.6f}, {14.4f, -4.7f}}, {}},  // room D, far corner
                {{{0, 0}, {2.8f, 0}, {2.8f, 2.6f}, {5.4f, 4.7f}, {2.8f, 2.6f}, {2.8f, 0}, {15, 0}},
                 {0, 0, 0, 6}}};  // room A, waits 6 s, then out and down the corridor
    s.robot0 = {-2.5f, 0, 0};
    out.push_back(s);
  }
  {  // S-bend: corridor along x, up a second corridor (x in [4.7, 7.3]) with a 1.5 m niche in its
     // right wall, then right again along y in [6.7, 9.3]. The leader rounds both bends far ahead,
     // or ducks into the niche and waits (8 s, or for good).
    Scenario s;
    s.name = "S-bend";
    s.hard = true;
    s.walls = {{-4, -1.3f, 7.3f, -1.3f}, {-4, 1.3f, 4.7f, 1.3f}, {-4, -1.3f, -4, 1.3f},
               {4.7f, 1.3f, 4.7f, 9.3f}, {7.3f, -1.3f, 7.3f, 2.0f}, {7.3f, 3.3f, 7.3f, 6.7f},
               {7.3f, 2.0f, 8.8f, 2.0f}, {8.8f, 2.0f, 8.8f, 3.3f}, {7.3f, 3.3f, 8.8f, 3.3f},
               {4.7f, 9.3f, 16, 9.3f}, {7.3f, 6.7f, 16, 6.7f}, {16, 6.7f, 16, 9.3f}};
    s.routes = {{{{0, 0}, {6, 0}, {6, 8}, {15, 8}}, {}},                                  // through
                {{{0, 0}, {6, 0}, {6, 2.65f}, {8.3f, 2.65f}, {6, 2.65f}, {6, 8}, {15, 8}},
                 {0, 0, 0, 8}},                                                   // niche, 8 s
                {{{0, 0}, {6, 0}, {6, 2.65f}, {8.3f, 2.65f}}, {}}};               // niche, stays
    s.robot0 = {-2.5f, 0, 0};
    out.push_back(s);
  }
  {  // Hide-and-seek: a hall (x in [-3, 15], y in [-7, 7]) with a 4 x 3 grid of 1.2 m pillars.
     // The leader waits behind one pillar (6-8 s), then moves on and waits behind another.
    Scenario s;
    s.name = "hide-and-seek";
    s.hard = true;
    s.walls = {{-3, -7, 15, -7}, {15, -7, 15, 7}, {15, 7, -3, 7}, {-3, 7, -3, -7}};
    for (float x : {3.0f, 6.0f, 9.0f, 12.0f})
      for (float y : {-3.0f, 0.0f, 3.0f}) add_box(&s.walls, x, y, 0.6f);
    s.routes = {{{{0, 0.8f}, {3, 1.6f}, {3.95f, 0.1f}, {6, -1.5f}, {9.95f, -3.0f}}, {0, 0, 6}},
                {{{0, -0.8f}, {4.5f, -1.5f}, {6.95f, 0.1f}, {9, 1.5f}, {12.95f, 3.0f}}, {0, 0, 8}},
                {{{0, 0}, {4.5f, 1.5f}, {7.5f, 4.6f}, {9.95f, 3.05f}}, {}}};
    s.robot0 = {-2.0f, 0, 0};
    out.push_back(s);
  }
  return out;
}

struct Result {
  bool lost = false, found = false;
  float t_found = 0;  // since the loss
  float max_step_us = 0;
};

// One trial: the robot follows until the leader is really lost (out of sight), then searches for up
// to 30 s.
Result run_trial(const Params& p, const Scenario& sc, const Route& route, float speed,
                 uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> uni(0, 1);
  std::normal_distribution<float> noise(0, 0.08f);
  SearchFilter f;
  if (!f.init(p)) std::abort();
  Leader L;
  L.route = route;
  L.v = speed;
  Pose2 robot = sc.robot0;
  Scan scan;
  const float dt = 1.0f / p.rate_hz;
  float since_match = 0;
  Vec2 last_seen = L.at(0);  // TRACKING: where the robot last saw the leader
  const float t_search = 30.0f;  // search time allowed after the loss
  Result res;
  float t_loss = -1;
  for (int tick = 0; tick < 900; ++tick) {
    const float t = tick * dt;
    const Vec2 lp = L.at(t);
    // Camera frame.
    const float d = dist(lp, xy(robot));
    const float bearing = std::fabs(wrap(std::atan2(lp.y - robot.y, lp.x - robot.x) - robot.yaw - p.cam_yaw));
    const bool in_view = d <= p.cam_range && bearing <= 0.5f * p.cam_fov && !blocked(xy(robot), lp, sc.walls);
    const bool detected = in_view && uni(rng) < p.p_d[std::min(kPdBins - 1, int(d))];
    Observation o;
    o.robot = robot;
    if (detected) {
      o.matched = o.has_track = true;
      o.track.p = {lp.x + noise(rng), lp.y + noise(rng)};
      o.track.v = L.vel(t, 0.5f);
      o.track.cov[0] = o.track.cov[3] = 0.08f * 0.08f;
      since_match = 0;
    } else {
      since_match += dt;
      o.lost_duration = since_match;
    }
    scan.make(robot, sc.walls);
    const SearchOutput out = f.step(robot, &scan.view, &o, 1, dt);
    // A real loss: the leader is out of sight when the filter declares it lost. (With p_d < 1,
    // misses in plain view also trigger a loss now and then; those resolve on the next frame and
    // are not what is evaluated.)
    if (out.lost != LossCause::kNone && t_loss < 0 && !in_view) t_loss = tick * dt, res.lost = true;
    if (out.reacquired && t_loss >= 0) {
      res.found = true;
      res.t_found = tick * dt - t_loss;
      return res;
    }
    if (t_loss >= 0 && tick * dt - t_loss > t_search) return res;
    // Robot motion.
    Vec2 goal = xy(robot);
    float want_yaw = robot.yaw;
    if (out.mode == Mode::TRACKING) {
      // Pursue the last detection, 2 m behind it, facing it.
      if (detected) last_seen = lp;
      const float dl = dist(last_seen, xy(robot));
      want_yaw = std::atan2(last_seen.y - robot.y, last_seen.x - robot.x);
      if (dl > 2.0f) goal = {robot.x + (last_seen.x - robot.x) * (dl - 2.0f) / dl,
                             robot.y + (last_seen.y - robot.y) * (dl - 2.0f) / dl};
    } else if (out.path_valid && out.path.size > 0) {
      // Lookahead along the path; camera yaw from the nearest path pose.
      int near = 0;
      float best = kInf;
      for (int i = 0; i < out.path.size; ++i) {
        const float e = dist(xy(out.path.poses[i]), xy(robot));
        if (e < best) best = e, near = i;
      }
      const int ahead = std::min(out.path.size - 1, near + 6);  // 0.6 m at path_spacing 0.1
      goal = xy(out.path.poses[ahead]);
      want_yaw = out.path.poses[near].yaw;
    }
    const float turn = p.omega_max * dt;
    robot.yaw += std::min(turn, std::max(-turn, wrap(want_yaw - robot.yaw)));
    const float gd = dist(goal, xy(robot));
    if (gd > 0.02f) {
      const float phi = std::atan2(goal.y - robot.y, goal.x - robot.x);
      const float beta = std::fabs(wrap(phi - robot.yaw));
      const float vmax = out.mode == Mode::TRACKING ? 0.9f  // following, slower than most leaders
                         : beta < p.sector_full    ? p.v_full
                         : beta < p.sector_part    ? p.v_part
                                                   : 0.0f;
      const float step = std::min(gd, vmax * dt);
      const Vec2 next{robot.x + step * std::cos(phi), robot.y + step * std::sin(phi)};
      bool hits = false;
      for (const Seg& s : sc.walls) hits |= seg_dist(next, s) < 0.25f;
      if (!hits) robot.x = next.x, robot.y = next.y;
    }
  }
  return res;
}

struct Config {
  std::string name;
  Params p;
};

}  // namespace

int main(int argc, char** argv) {
  const int trials = argc > 1 ? std::atoi(argv[1]) : 40;  // per scene route and config
  const std::string which = argc > 2 ? argv[2] : "all";
  std::vector<Config> configs;
  {
    Config c{"coverage, DROP, coarse 2 (default)", Params{}};
    configs.push_back(c);
    c = {"coverage, REDIRECT, coarse 2", Params{}};
    c.p.blocked_mode = BlockedMode::REDIRECT;
    configs.push_back(c);
    c = {"coverage, DROP, coarse 1", Params{}};
    c.p.coverage_coarse = 1;
    configs.push_back(c);
    c = {"baseline (no coverage), DROP", Params{}};
    c.p.coverage_enabled = false;
    configs.push_back(c);
  }
  std::vector<Scenario> scs;
  for (const Scenario& sc : scenarios())
    if (which == "all" || (which == "hard" && sc.hard) || (which == "easy" && !sc.hard) ||
        which == sc.name)
      scs.push_back(sc);
  if (scs.empty()) {
    std::fprintf(stderr, "no scene '%s' (all, easy, hard, or a scene name)\n", which.c_str());
    return 1;
  }
  std::printf("%d trials per scene route (leader 0.8-1.4 m/s, random camera draws), scenes: %s\n\n",
              trials, which.c_str());
  // Every config sees the same trials (seed, route, speed): results are compared pairwise with the
  // first config, which separates small effects from the trial-to-trial spread.
  std::vector<std::vector<Result>> all(configs.size());
  std::vector<size_t> scene_of;  // trial index -> scene
  for (size_t ci = 0; ci < configs.size(); ++ci)
    for (size_t si = 0; si < scs.size(); ++si)
      for (size_t r = 0; r < scs[si].routes.size(); ++r)
        for (int i = 0; i < trials; ++i) {
          const uint32_t seed = 1000u * r + i;
          const float speed = 0.8f + 0.6f * ((i * 7919) % 100) / 100.0f;
          all[ci].push_back(run_trial(configs[ci].p, scs[si], scs[si].routes[r], speed, seed));
          if (ci == 0) scene_of.push_back(si);
        }

  // Per scene: found / lost and median time to find, per config.
  std::printf("%-36s", "found/lost, median s");
  for (const auto& sc : scs) std::printf(" | %-17s", sc.name.c_str());
  std::printf("\n");
  for (size_t ci = 0; ci < configs.size(); ++ci) {
    std::printf("%-36s", configs[ci].name.c_str());
    for (size_t si = 0; si < scs.size(); ++si) {
      int n = 0, found = 0;
      std::vector<float> ts;
      for (size_t k = 0; k < all[ci].size(); ++k) {
        if (scene_of[k] != si || !all[ci][k].lost) continue;
        ++n;
        if (all[ci][k].found) ++found, ts.push_back(all[ci][k].t_found);
      }
      std::sort(ts.begin(), ts.end());
      std::printf(" | %3d/%-3d %5.1fs   ", found, n, ts.empty() ? NAN : ts[ts.size() / 2]);
    }
    std::printf("\n");
  }

  // Totals and the paired comparison with the first config.
  std::printf("\n%-36s %-12s %-10s %-10s   vs %s\n", "all scenes", "found/lost", "median s",
              "mean s", configs[0].name.c_str());
  for (size_t ci = 0; ci < configs.size(); ++ci) {
    int n = 0, found = 0, better = 0, worse = 0;
    std::vector<float> ts;
    double tsum = 0;
    for (size_t k = 0; k < all[ci].size(); ++k) {
      const Result& a = all[ci][k];
      const Result& b = all[0][k];
      if (a.lost) {
        ++n;
        if (a.found) ++found, ts.push_back(a.t_found), tsum += a.t_found;
      }
      if (ci == 0 || !a.lost || !b.lost) continue;
      // Better: found where the default was not, or found more than 0.5 s sooner.
      if (a.found && (!b.found || a.t_found < b.t_found - 0.5f)) ++better;
      if (b.found && (!a.found || b.t_found < a.t_found - 0.5f)) ++worse;
    }
    std::sort(ts.begin(), ts.end());
    std::printf("%-36s %3d/%-8d %-10.2f %-10.2f", configs[ci].name.c_str(), found, n,
                ts.empty() ? NAN : ts[ts.size() / 2], ts.empty() ? NAN : tsum / ts.size());
    if (ci > 0) std::printf("   better %3d, worse %3d", better, worse);
    std::printf("\n");
  }
  std::printf("\nbetter/worse: trials where that config found the leader and the default did not, or "
              "found it > 0.5 s sooner (and the reverse). With b better and w worse, the difference "
              "is significant at about 5%% when |b - w| > 2 sqrt(b + w).\n");
  return 0;
}
