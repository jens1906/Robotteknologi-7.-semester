// Coverage-optimised search path. Starting from the shortest path to the earliest reachable
// forecast peak (the intercept), searches nearby paths and camera headings for the one most likely
// to see the leader over the forecast horizon:
//
//   P_det = sum_k g_k,   g_k = sum_{c in V_k} b_k(c) m_k(c) p_d(c, k)
//   J     = P_det - time_weight * T
//
// b_k: forecast marginal at look time t_k (Forecast). V_k: cells the camera sees from the pose the
// plan reaches at t_k (CameraModel on the coarse grid, occluded by walls). m_k(c): the fraction of
// the mass now at c that the plan's earlier looks have not ruled out. A look multiplies it by
// 1 - p_d; between looks it moves with the mass: undetected mass is conserved by motion, so the
// fraction is transported, not reset. Transport is approximated by mixing with the neighbours'
// mean at rate alpha = s P(moving) dt / r_c (a mean-field, diffusive stand-in for the motion
// model; walls do not pass it). g_k is then the probability that the first detection happens at
// look k; those events are disjoint, so P_det is their sum. This is the undetected-mass
// recursion of optimal search (Koopman, Stone) with two approximations usual for receding-horizon
// search: the forecast ignores the plan's own future observations, and the fraction field mixes
// diffusively. For a leader that does not move it is exact: P_det = b (1 - (1 - p_d)^K) for K
// looks at mass b. T: time to the plan's end with the vision-sector speed model of the MPC.
#pragma once

#include "leader_search/arena.hpp"
#include "leader_search/forecast.hpp"
#include "leader_search/grid.hpp"
#include "leader_search/planner.hpp"
#include "leader_search/sensor.hpp"
#include "leader_search/timing.hpp"

namespace leader_search {

// A candidate: polyline from the robot with a camera heading rule per segment.
struct SearchPlan {
  static constexpr int kMaxWp = 16;
  Vec2 wp[kMaxWp];            // wp[0] = robot position at planning time; wp[n-1] = end
  Vec2 look[kMaxWp];          // segment i (wp[i] -> wp[i+1]; i = 0 also for n = 1): camera faces
  uint8_t motion[kMaxWp];     // 1: camera faces the direction of travel instead
  int32_t n = 0;
  Vec2 goal;                  // the forecast point the plan heads for
  float J = kNegInf, P = 0.0f, T = 0.0f;
  Vec2 expect;                // where it expects to detect the leader (gain-weighted mean)
};

class CoverageOptimizer {
 public:
  void carve(const Grid& fine, const Forecast& fc, const Params& p, Arena& a);
  void configure(const Params& p);
  void reset() {
    has_prev_ = false;
    last_switch_t_ = kNegInf;
    target_ = Vec2{};
  }

  // The fine occupancy the camera's view is cast on (plan() sets it; set it before calling score()
  // directly).
  void set_view_map(const OccupancyMap* fine) {
    view_ = fine;
    for (auto& k : keys_) k.valid = false;
  }

  // Debug: visibility cache hits / lookups since configure().
  int64_t cache_hits() const { return hits_; }
  int64_t cache_lookups() const { return lookups_; }

  struct Result {
    bool valid = false;
    Vec2 goal;              // intercept / chosen forecast point
    Vec2 target;            // expected detection point (for the MPC's line-of-sight rows)
    bool switched = false;  // the plan changed goal this tick
    float p_detect = 0.0f;  // P_det of the chosen plan
  };
  // Plans with the planner from the robot cell (towards the forecast's candidate goals) and picks
  // the search path. timer (may be null) gets the kStDijkstra share.
  Result plan(const Pose2& robot, const OccupancyMap& occ, GridPlanner& planner,
              const Forecast& fc, float t_now, PathView* path, StageTimer* timer = nullptr);

  // Scores a plan in place (sets P, T, J, expect).
  void score(SearchPlan* plan, const Pose2& robot, const Forecast& fc, float t_now);
  // Vision-sector travel time robot -> cell (Dijkstra distance), then on to point pk.
  float travel_time(const Pose2& robot, const GridPlanner& planner, int32_t cell, Vec2 pk) const;

  // Debug: the candidates of the last plan() (index 0 = chosen).
  int32_t n_candidates() const { return n_cand_; }
  const SearchPlan& candidate(int32_t i) const { return cand_[i]; }

 private:
  static constexpr int kMaxGoals = 9;
  static constexpr int kMaxCand = 2 * kMaxGoals + 2;
  static constexpr int kTop = kMaxGoals + 4;
  static constexpr int kMaxSlots = 65;
  // Forecast peak per slot and the largest local maxima of the horizon sum (coarse cells).
  void forecast_maxima(const Forecast& fc, float t_now);
  // Fine cells the goals can be on: the free fine cells of every coarse candidate. Returns count.
  int32_t goal_cells(const OccupancyMap& occ, const Forecast& fc, int32_t* cells, int32_t cap) const;
  // Fine planner cell for a coarse forecast cell: its centre's cell, or the nearest reachable fine
  // cell inside it. -1 if none.
  int32_t fine_goal(const GridPlanner& planner, const Forecast& fc, Vec2 q, Vec2* pt) const;
  // Mean position of the mass of b in the 3 x 3 coarse cells around c (sub-cell goal point).
  Vec2 local_mean(const Forecast& fc, const float* b, int32_t c) const;
  int32_t find_goals(const Pose2& robot, const GridPlanner& planner, const Forecast& fc,
                     float t_now, Vec2* goals, int32_t* cells) const;
  bool from_goal(const Pose2& robot, const GridPlanner& planner, int32_t cell, Vec2 goal,
                 SearchPlan* out) const;
  bool retime(const SearchPlan& prev, const Pose2& robot, const GridPlanner& planner,
              SearchPlan* out) const;
  // b on a free cell and a -> b over free cells; with clear also not next to a wall.
  bool segment_free(const GridPlanner& planner, Vec2 a, Vec2 b, bool clear = true) const;
  bool waypoint_ok(const GridPlanner& planner, Vec2 q) const;
  void local_search(SearchPlan* best, const Pose2& robot, const GridPlanner& planner,
                    const Forecast& fc, float t_now, const Vec2* looks, int32_t n_looks);
  // Points worth pointing the camera at: the goals, then the forecast maxima.
  int32_t look_points(const Forecast& fc, const Vec2* goals, int32_t n_goals, Vec2* out,
                      int32_t cap) const;
  PathView emit(const SearchPlan& plan, const Pose2& robot, GridPlanner& planner) const;

  const Grid* g_ = nullptr;
  const Params* p_ = nullptr;
  // The camera is cast on the fine map (the coarse one blurs door frames and corners into
  // openings); a coarse forecast cell is credited with p_d / f^2 per visible fine cell in it,
  // i.e. the detection probability of a leader uniform within the cell.
  CameraModel cam_;            // on the fine grid
  const OccupancyMap* view_ = nullptr;
  int32_t coarse_ = 1;         // f: fine cells per coarse cell across
  Span<int32_t> fine_cells_;   // fine N: one cast's visible fine cells
  Span<uint8_t> fine_bins_;
  Span<float> pd_acc_;         // coarse N: per-cell p_d sum of one cast (0 outside it)
  // Moves the miss fractions of the touched cells (and their neighbours) one forecast step.
  void transport(const OccupancyMap& co, float alpha, int32_t* n_touched);
  Span<float> miss_, miss2_, agg_;  // coarse N: miss fraction (1 = untouched), scratch, horizon sum
  Span<int32_t> touched_, front_, vis_cells_;
  Span<float> vis_pd_;
  Span<uint8_t> mark_;
  Span<uint8_t> nb_;           // coarse N: bit h = neighbour c + d(h) in the window and free
  Span<float> inv_nb_;         // 1 / number of such neighbours (0: none)
  float nb_t0_ = -1.0f;        // forecast the neighbour tables were built for
  // Visibility cache: candidates that share a prefix reach bit-identical poses, so their casts
  // repeat. Direct-mapped on the exact pose; cleared with every new forecast.
  static constexpr int kCacheSlots = 128;
  struct CastKey {
    uint32_t x = 0, y = 0, yaw = 0;
    bool valid = false;
  };
  // Coarse cells the camera sees from pose and their detection probability, through the cache.
  int32_t visible(const Pose2& pose, const Grid& cg, const int32_t** cells, const float** pd);
  CastKey keys_[kCacheSlots];
  int32_t cache_n_[kCacheSlots] = {};
  int32_t cache_cap_ = 0;          // cells per slot
  Span<int32_t> cache_cells_;      // kCacheSlots x cache_cap_
  Span<float> cache_pd_;
  int64_t hits_ = 0, lookups_ = 0;
  static constexpr int kMaxLooks = kMaxGoals + kTop;
  int32_t j0_ = 0, peak_[kMaxSlots] = {}, top_[kTop] = {}, n_top_ = 0;
  Vec2 peak_pt_[kMaxSlots], top_pt_[kTop];
  float amax_ = 0.0f;
  SearchPlan cand_[kMaxCand];
  int32_t n_cand_ = 0;
  // Where the plan expects the leader when nothing with mass is in view: the forecast mass around
  // the plan's goal at its arrival time, else that slot's peak (follows the forecast, not the
  // goal the plan was made for).
  Vec2 fallback_expect(const SearchPlan& plan, const Forecast& fc, float t_now) const;
  SearchPlan prev_;
  bool has_prev_ = false;
  float last_switch_t_ = kNegInf;  // t_now of the last change of branch (switch_hold)
  // Published target: the chosen plan's expected detection point, low-passed within a branch
  // (it jumps between modes of the view from tick to tick), reset on a switch.
  Vec2 target_;
};

}  // namespace leader_search
