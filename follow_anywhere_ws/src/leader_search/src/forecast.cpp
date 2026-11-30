#include "leader_search/forecast.hpp"

namespace leader_search {

void Forecast::carve(const Grid& fine, const Params& p, Arena& a) {
  H_ = p.forecast_steps;
  work_grid_.carve_coarse(fine, p.coverage_coarse, a);
  view_grid_.carve_coarse(fine, p.coverage_coarse, a);
  work_occ_.carve(work_grid_, a);
  view_occ_.carve(view_grid_, a);
  filter_.carve(work_grid_, a);
  for (auto& m : marg_) m = a.alloc<float>(static_cast<size_t>(H_ + 1) * work_grid_.N);
}

void Forecast::setup(const Params& p) {
  p_ = &p;
  dt_ = p.forecast_dt;
  steps_per_tick_ = (H_ + p.forecast_period - 1) / p.forecast_period;
  work_grid_.setup();
  view_grid_.setup();
  work_occ_.configure(p);
  view_occ_.configure(p);
  filter_.configure(p);
  reset();
}

void Forecast::reset() {
  ready_ = false;
  k_ = 0;
  filter_.reset();
  work_occ_.reset();
  view_occ_.reset();
  for (auto& m : marg_) m.fill(0.0f);
}

void Forecast::begin(const BeliefFilter& b, const OccupancyMap& occ, const Pose2& robot, float t) {
  work_grid_.centre_on(robot);
  work_occ_.downsample(occ);
  work_occ_.build_edges();
  filter_.load_from(b);
  const int w = view_ ^ 1;
  t0_[w] = t;
  speed_[w] = filter_.speed();
  filter_.marginal(marg_[w].data());
  double moving = 0.0, stopped = 0.0;
  for (int c = 0; c < work_grid_.N; ++c) stopped += filter_.stopped().at(c);
  for (int c = 0; c < work_grid_.N; ++c) moving += marg_[w][c];
  moving -= stopped;
  mixing_[w] = moving + stopped > 0.0 ? float(speed_[w] * moving / (moving + stopped)) : 0.0f;
  k_ = 1;
}

void Forecast::advance(int32_t n) {
  if (!running()) return;
  const int w = view_ ^ 1;
  for (int i = 0; (n < 0 || i < n) && k_ <= H_; ++i, ++k_) {
    filter_.predict(dt_, work_occ_);
    // Condition on the motion model, as the filter does every tick: mass that would walk into a
    // wall (DROP) is not a leader that vanished.
    filter_.observe_normalise(nullptr);
    filter_.marginal(marg_[w].data() + k_ * work_grid_.N);
  }
  if (k_ > H_) {  // complete: publish
    view_grid_.ox = work_grid_.ox;
    view_grid_.oy = work_grid_.oy;
    view_occ_.set(work_occ_.values());
    view_ = w;
    ready_ = true;
    k_ = 0;
  }
}

int32_t Forecast::slot_at(float t) const {
  const int32_t k = static_cast<int32_t>(std::lround((t - t0()) / dt_));
  return std::min(H_, std::max(0, k));
}

}  // namespace leader_search
