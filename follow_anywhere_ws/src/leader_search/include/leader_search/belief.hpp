// Bayes filter of the lost leader's state on the directed grid graph: a moving leader (cell x 8
// headings, speed s) and a stopped one (cell). The posterior is exact for this discrete model
// (up to the tail cut); planning works on its marginals.
//
// Every pass is a loop over the inside run of each row of the support box, per heading plane
// (field.hpp): elementwise, branch-free, vectorised across cells. Each output cell is a pure
// function of the input buffers, so the result does not depend on the order cells are visited.
#pragma once

#include "leader_search/arena.hpp"
#include "leader_search/field.hpp"
#include "leader_search/grid.hpp"
#include "leader_search/occupancy.hpp"
#include "leader_search/sensor.hpp"
#include "leader_search/timing.hpp"

namespace leader_search {

class BeliefFilter {
 public:
  void carve(const Grid& g, Arena& a);
  void configure(const Params& p) { p_ = &p; }
  void reset();

  // Initial belief from the tracker estimate at loss (p already clamped into the window).
  // geodesic: distances from p's cell over non-occupied cells (planner), for the wall cut.
  void seed(const TrackInit& t, Vec2 p, const OccupancyMap& occ, const float* geodesic);
  // Resamples another filter's belief (another grid, e.g. coarser) into this one, mass-conserving:
  // every source cell goes to the cell containing its centre; off this window -> out_of_window.
  void load_from(const BeliefFilter& src);
  // Window moved by (dx, dy) cells: mass that falls off goes to out_of_window.
  void shift(int dx, int dy);
  // Prediction over dt: n_sub substeps of heading diffusion + move (+ stop/go).
  void predict(float dt, const OccupancyMap& occ, StageTimer* timer = nullptr);
  // Observation: cells the camera saw without a re-ID match are scaled by 1 - p_d (cam = null: no
  // frame). Then normalisation unless normalise is false (tests).
  void observe_normalise(const CameraModel* cam, bool normalise = true);

  // Substeps predict(dt) uses; a move covers at most one cell per substep.
  int substeps(float dt) const;
  // Union of the moving and stopped supports.
  CellBox support() const { return unite(mv_.front().box, st_.front().box); }
  const Grid& grid() const { return *g_; }

  const HeadingField& moving() const { return mv_.front(); }
  const CellField& stopped() const { return st_.front(); }
  float cell_mass(int32_t c) const;
  void marginal(float* out) const;  // N, zero outside the support
  float max_cell_mass() const;

  float speed() const { return s_; }
  float out_of_window() const { return oow_; }
  float dropped() const { return dropped_; }
  void clear_dropped() { dropped_ = 0.0f; }
  float last_total() const { return last_total_; }

 private:
  struct TickConst;
  float cut(float v) const { return v < p_->tail_cut ? 0.0f : v; }
  void boxes_from_values();
  void heading_diffusion(const TickConst& k);
  template <bool kRedirect>
  void move(const TickConst& k, const OccupancyMap& occ);
  template <bool kRedirect>
  void account_blocked(const TickConst& k, const OccupancyMap& occ);
  // Grows *acc over row y's cells whose row sum (of non-negative values) is > 0.
  static void acc_row(BoxAcc* acc, const float* sum, int xa, int xb, int y);

  const Grid* g_ = nullptr;
  const Params* p_ = nullptr;
  DoubleBuffered<HeadingField> mv_;
  DoubleBuffered<CellField> st_;
  Span<float> row_a_, row_b_;  // W: row scratch (support sums, factors)
  float s_ = 0.0f;  // leader speed s
  float oow_ = 0.0f, dropped_ = 0.0f, last_total_ = 1.0f;
};

// Truncation radius of the seed's Gaussian (5 sigma, with slack for the geodesic cut).
float seed_reach(const TrackInit& t, float r);

}  // namespace leader_search
