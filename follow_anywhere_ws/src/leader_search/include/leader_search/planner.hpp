// Robot-side planning on the window: 8-connected Dijkstra/A* with soft wall clearance, line of
// sight, and the output path (string pulling + resampling).
#pragma once

#include "leader_search/arena.hpp"
#include "leader_search/grid.hpp"
#include "leader_search/occupancy.hpp"

namespace leader_search {

// Fixed-capacity binary min-heap over (key, cell), storage owned by the planner.
class MinHeap {
 public:
  void carve(int32_t cap, Arena& a) {
    key_ = a.alloc<float>(cap);
    cell_ = a.alloc<int32_t>(cap);
  }
  void clear() { size_ = 0; }
  bool empty() const { return size_ == 0; }
  bool push(float k, int32_t c);
  void pop(float* k, int32_t* c);

 private:
  Span<float> key_;
  Span<int32_t> cell_;
  int32_t size_ = 0;
};

class GridPlanner {
 public:
  void carve(const Grid& g, const Params& p, Arena& a);
  void configure(const Params& p);
  void reset() {
    goal_.fill(0);
    prep_occ_ = nullptr;  // rebuild the obstacle tables on the next plan()
  }

  // Shortest paths from start over the occupancy (inflated by inflate_cells). With goals, A*
  // towards them that stops once all are settled (then only the goals' distances and parent chains
  // are final); stops beyond max_dist (cells further away read as unreachable).
  void plan(const OccupancyMap& occ, int32_t start, const int32_t* goals = nullptr,
            int32_t n_goals = 0, float max_dist = kInf);

  float dist(int32_t c) const { return dist_[c]; }
  const float* dists() const { return dist_.data(); }
  int32_t parent(int32_t c) const { return parent_[c]; }
  bool reachable(int32_t c) const { return c >= 0 && std::isfinite(dist_[c]); }
  bool blocked(int32_t c) const { return blocked_[c] != 0; }
  bool near_wall(int32_t c) const { return near_[c] != 0; }  // free, next to a blocked cell
  // [m] approximate distance from the cell centre to the nearest wall surface (0 in a wall).
  float clearance(int32_t c) const { return clr_[c]; }
  int32_t nearest_reachable(Vec2 q) const;  // reachable cell closest to q, -1 if none

  // Straight segment over cells that are not blocked; with avoid_near also not next to a wall
  // (the end cells excepted). Uses the obstacles of the last plan().
  bool line_of_sight(Vec2 a, Vec2 b, bool avoid_near = false) const;
  // Straight segment over cells that are not blocked and have clearance >= min_clear (a's cell
  // excepted: the robot may stand closer).
  bool line_clear(Vec2 a, Vec2 b, float min_clear) const;

  // Corner polyline robot -> goal along the last plan's parent chain to goal_cell, string-pulled
  // (segments keep clear of wall-adjacent cells). out[0] = robot, out[n-1] = goal (or, when cap is
  // too small, the last corner that fits). Returns n, 0 if goal_cell is unreachable.
  int32_t corners(const Pose2& robot, int32_t goal_cell, Vec2 goal, Vec2* out, int32_t cap) const;
  // Cuts a polyline standoff short of its end (deviation: the robot only has to see the predicted
  // leader; driving onto it runs into the leader as an obstacle). Returns the new count (>= 1).
  static int32_t cut_end(Vec2* poly, int32_t n, float standoff);
  // Resamples a polyline (poly[0] = robot position) every path_spacing into the output path.
  // yaw(segment index, point, segment yaw) gives each pose's heading; a polyline of one point (or
  // ending on the robot) is a turn in place.
  template <class YawFn>
  PathView resample(const Pose2& robot, const Vec2* poly, int32_t n, YawFn&& yaw);
  // corners + cut_end + resample with every pose facing look_at (the segment when closer than
  // 0.2 m), while driving at most just inside the MPC's full-vision sector off the travel
  // direction (beyond it the robot cannot drive). Returns an empty view when goal_cell is
  // unreachable.
  PathView build_path(const Pose2& robot, int32_t goal_cell, Vec2 goal, Vec2 look_at,
                      float standoff);
  // Single pose: rotate in place.
  PathView turn_in_place(const Pose2& robot, float dyaw);

  Span<int32_t> scratch_cells() const { return goals_; }  // N ints for callers' goal lists

 private:
  const Grid* g_ = nullptr;
  int32_t inflate_ = 0;
  float wall_cost_ = 0.0f, spacing_ = 0.1f;
  float look_lim_ = kPi;
  float clear_want_ = 1.0f;  // build_path: camera at most this far off the travel direction
  Span<uint8_t> blocked_, wall_, near_, goal_;
  // blocked_ / wall_ / near_ are derived from this occupancy version (rebuilt only when it
  // changes); plan() unblocks its start cell, which the next plan() restores.
  const OccupancyMap* prep_occ_ = nullptr;
  uint64_t prep_version_ = 0;
  int32_t unblocked_ = -1;
  uint8_t unblocked_was_ = 0;
  Span<int32_t> goals_, parent_, chain_;
  Span<float> dist_, clr_;
  Span<Vec2> corners_;
  Span<Pose2> path_;
  MinHeap heap_;
};

template <class YawFn>
PathView GridPlanner::resample(const Pose2& robot, const Vec2* poly, int32_t nc, YawFn&& yaw) {
  int np = 0;
  const int cap = path_.size();
  auto emit = [&](int seg, Vec2 q, float seg_yaw) {
    if (np < cap) path_[np++] = Pose2{q.x, q.y, yaw(seg, q, seg_yaw)};
  };
  const Vec2 rp = xy(robot);
  const Vec2 goal = poly[nc - 1];
  if (nc == 2 && leader_search::dist(goal, rp) < 1e-3f) nc = 1;  // turn in place
  // The first pose takes the first segment's heading (the robot's own when turning in place), so a
  // "face the way ahead" rule does not tell the robot to keep its current yaw at the start.
  float seg_yaw = robot.yaw;
  for (int i = 1; i < nc; ++i) {
    const Vec2 a = poly[i - 1], b = poly[i];
    if (leader_search::dist(b, a) >= 1e-6f) {
      seg_yaw = std::atan2(b.y - a.y, b.x - a.x);
      break;
    }
  }
  float carry = 0.0f;  // distance already travelled past the last emitted pose
  int last_seg = 0;
  emit(0, rp, seg_yaw);
  for (int i = 1; i < nc; ++i) {
    const Vec2 a = poly[i - 1], b = poly[i];
    const float len = leader_search::dist(b, a);
    if (len < 1e-6f) continue;
    seg_yaw = std::atan2(b.y - a.y, b.x - a.x);
    last_seg = i - 1;
    float t = spacing_ - carry;
    for (; t <= len; t += spacing_)
      emit(i - 1, Vec2{a.x + (b.x - a.x) * t / len, a.y + (b.y - a.y) * t / len}, seg_yaw);
    carry = len - (t - spacing_);
  }
  if (np > 0 && leader_search::dist(xy(path_[np - 1]), goal) > 1e-3f) emit(last_seg, goal, seg_yaw);
  return PathView{path_.data(), np};
}

}  // namespace leader_search
