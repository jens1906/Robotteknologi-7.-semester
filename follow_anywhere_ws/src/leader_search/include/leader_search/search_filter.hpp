// Lost-leader search: a fixed-size, double-buffered Bayes filter on a directed grid graph, and a
// search path that maximises the probability of seeing the leader again. Spec:
// docs/leader_search_spec.md.
//
// Pure C++17, no ROS. All memory is allocated in init(); step() never allocates or throws.
// SearchFilter wires the components together:
//   Grid               window geometry (grid.hpp)
//   OccupancyMap       lidar log-odds occupancy + motion-graph edge mask (occupancy.hpp)
//   CameraModel        what the camera sees from a pose, p_d (sensor.hpp)
//   BeliefFilter       predict / observe / normalise of the leader's state (belief.hpp)
//   Forecast           the belief predicted ahead on a coarse grid (forecast.hpp)
//   GridPlanner        shortest paths, line of sight, output path (planner.hpp)
//   CoverageOptimizer  search path and camera headings around the shortest path (coverage.hpp)
//   ModeMachine        TRACKING / SEARCH / GIVE_UP (mode.hpp)
#pragma once

#include <string>

#include "leader_search/arena.hpp"
#include "leader_search/belief.hpp"
#include "leader_search/coverage.hpp"
#include "leader_search/forecast.hpp"
#include "leader_search/grid.hpp"
#include "leader_search/mode.hpp"
#include "leader_search/occupancy.hpp"
#include "leader_search/params.hpp"
#include "leader_search/planner.hpp"
#include "leader_search/sensor.hpp"
#include "leader_search/timing.hpp"
#include "leader_search/types.hpp"

namespace leader_search {

class SearchFilter {
 public:
  SearchFilter() = default;
  SearchFilter(const SearchFilter&) = delete;
  SearchFilter& operator=(const SearchFilter&) = delete;

  // Allocates every buffer from p (the only allocating call). False if p is invalid.
  bool init(const Params& p, std::string* err = nullptr);

  // TRACKING -> SEARCH (spec "On loss"): centres the window on robot (the occupancy moves with
  // it), adds scan to the occupancy, seeds the belief. Also called by step() after t_grace.
  void on_loss(const TrackInit& t, const Pose2& robot, const ScanView* scan);

  // One tick (spec passes 1-9 plus the state machine). obs: camera frames since the last tick.
  // In TRACKING only the occupancy is kept current, so a search starts with the walls seen so far.
  SearchOutput step(const Pose2& robot, const ScanView* scan, const Observation* obs,
                    int32_t obs_count, float dt);

  void reset();  // -> TRACKING, buffers zeroed, no reallocation

  // Read-only access for debug output and tests. Buffers are the current read buffers.
  const Params& params() const { return p_; }
  const Grid& grid() const { return grid_; }
  const BeliefFilter& belief_filter() const { return belief_; }
  const OccupancyMap& occupancy() const { return occ_; }
  const CameraModel& camera() const { return cam_; }
  const Forecast& forecast() const { return forecast_; }
  const CoverageOptimizer& coverage() const { return coverage_; }
  int32_t window_cells() const { return grid_.W; }
  int32_t num_cells() const { return grid_.N; }
  float resolution() const { return grid_.r; }
  Vec2 window_origin() const { return grid_.origin(); }
  int32_t cell_of(Vec2 odom) const { return grid_.cell_of(odom); }
  Vec2 clamp_into_window(Vec2 odom) const { return grid_.clamp_into_window(odom); }
  Vec2 cell_centre(int32_t c) const { return grid_.centre(c); }
  void belief_marginal(float* out_n) const { belief_.marginal(out_n); }
  float belief(int32_t c, int h) const { return belief_.moving().at(c, h); }  // moving, cell c
  const float* stopped() const { return belief_.stopped().plane(0); }       // N
  const uint8_t* edge_open() const;  // N*8 kEdge* values, expanded from the bit masks
  const uint8_t* occ() const { return occ_.values(); }
  const uint8_t* seen() const { return cam_.seen(); }
  float out_of_window() const { return belief_.out_of_window(); }
  float dropped_mass() const { return belief_.dropped(); }
  Mode mode() const { return mode_.mode(); }
  size_t arena_bytes() const { return arena_.bytes(); }

  // Tests: iterate cells in this order inside every pass (nullptr = natural order). The array
  // must hold a permutation of [0, N) and outlive the calls. Reductions stay in natural order.
  void debug_set_cell_order(const int32_t* order) { grid_.order = order; }
  // Tests: replace the occupancy window (N values) and rebuild the edge mask.
  void debug_set_occ(const uint8_t* occ) { occ_.set(occ); }
  // Tests: run only the belief part of a tick (shift, predict, observe, normalise).
  void debug_filter_tick(const Pose2& robot, const ScanView* scan, const Observation* looked,
                         float dt) {
    filter_tick(robot, scan, looked, dt);
  }
  // Profiling: time each stage of step() (steady_clock; no allocation).
  void enable_stage_timing(bool on) { timer_.enabled = on; }
  const double* stage_us() const { return timer_.us(); }
  static const char* stage_name(int s);
  // Tests: run every pass over the whole window and Dijkstra to the end (results must not change).
  void debug_disable_skips(bool off) { grid_.skips = !off; }
  // Tests: support boxes of the moving and of the stopped belief.
  CellBox debug_box_belief() const { return belief_.moving().box; }
  CellBox debug_box_stopped() const { return belief_.stopped().box; }
  // Tests: only the observation update from this robot pose (no normalisation).
  void debug_observe(const Pose2& robot) {
    cam_.cast(robot, occ_);
    belief_.observe_normalise(&cam_, false);
  }
  // Total of b + stopped + out_of_window just before the last normalisation (should be ~1).
  float last_total() const { return belief_.last_total(); }

 private:
  void carve(Arena& a);
  void reset_state(bool keep_occ);
  void shift_window(const Pose2& robot);
  void filter_tick(const Pose2& robot, const ScanView* scan, const Observation* looked, float dt);
  void search_path(const Pose2& robot, SearchOutput* out);
  void give_up_path(const Pose2& robot, SearchOutput* out);
  int8_t heading_at(Vec2 q) const;

  Params p_;
  Arena arena_;
  Grid grid_;
  OccupancyMap occ_;
  CameraModel cam_;
  BeliefFilter belief_;
  Forecast forecast_;
  GridPlanner planner_;
  CoverageOptimizer coverage_;
  ModeMachine mode_;
  StageTimer timer_;
  Span<uint8_t> edge_;  // N*8, debug expansion of the edge mask (edge_open())

  bool has_track_ = false;
  TrackInit last_track_;
  Vec2 last_seen_;
  bool clamped_ = false;
};

}  // namespace leader_search
