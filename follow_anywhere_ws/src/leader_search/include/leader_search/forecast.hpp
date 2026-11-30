// Forecast of the leader's position: the current belief, resampled onto a coarse grid and predicted
// ahead without observations, as cell marginals b_k at t0 + k dt, k = 0..H. That is the prior the
// planner's future looks act on. A new forecast is computed a few prediction steps per tick (spread
// over forecast_period ticks); planning reads the last complete one, aligned by absolute time.
#pragma once

#include "leader_search/arena.hpp"
#include "leader_search/belief.hpp"
#include "leader_search/grid.hpp"
#include "leader_search/occupancy.hpp"

namespace leader_search {

class Forecast {
 public:
  void carve(const Grid& fine, const Params& p, Arena& a);
  void setup(const Params& p);  // after the real carve
  void reset();                 // no forecast, none running

  // Starts a new forecast from the current belief and occupancy at time t (filter clock).
  void begin(const BeliefFilter& b, const OccupancyMap& occ, const Pose2& robot, float t);
  // Runs up to n prediction steps of the forecast in progress; after the last one it becomes the
  // readable forecast. n < 0: all remaining.
  void advance(int32_t n);
  bool running() const { return k_ <= H_ && k_ > 0; }
  bool ready() const { return ready_; }

  // The readable forecast.
  const Grid& grid() const { return view_grid_; }
  const OccupancyMap& occupancy() const { return view_occ_; }
  int32_t steps() const { return H_; }
  float dt() const { return dt_; }
  float t0() const { return t0_[view_]; }
  float speed() const { return speed_[view_]; }
  // Expected leader speed at t0: s * P(moving). How fast mass mixes between cells.
  float mixing_speed() const { return mixing_[view_]; }
  const float* slot(int32_t k) const { return marg_[view_].data() + k * view_grid_.N; }
  // Slot nearest to absolute time t, clamped to [0, H].
  int32_t slot_at(float t) const;
  // Steps per tick that finish a forecast within forecast_period ticks.
  int32_t steps_per_tick() const { return steps_per_tick_; }

 private:
  const Params* p_ = nullptr;
  int32_t H_ = 0, steps_per_tick_ = 1;
  float dt_ = 1.0f;
  Grid work_grid_, view_grid_;
  OccupancyMap work_occ_, view_occ_;
  BeliefFilter filter_;
  Span<float> marg_[2];  // (H+1) x N coarse marginals
  float t0_[2] = {0.0f, 0.0f}, speed_[2] = {0.0f, 0.0f}, mixing_[2] = {0.0f, 0.0f};
  int view_ = 0;  // index of the readable forecast; the other is being written
  int32_t k_ = 0;  // next slot of the forecast in progress (0 = none running)
  bool ready_ = false;
};

}  // namespace leader_search
