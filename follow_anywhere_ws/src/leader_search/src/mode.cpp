#include "leader_search/mode.hpp"

#include <cmath>

namespace leader_search {

void ModeMachine::reset() {
  mode_ = Mode::TRACKING;
  time_since_seen_ = time_since_loss_ = time_since_frame_ = 0.0f;
  misses_ = 0;
}

bool ModeMachine::on_match() {
  const bool reacquired = mode_ != Mode::TRACKING;
  mode_ = Mode::TRACKING;
  time_since_seen_ = time_since_frame_ = 0.0f;
  misses_ = 0;
  return reacquired;
}

LossCause ModeMachine::tracking_tick(const Observation* obs, int32_t n_obs,
                                     const Observation* look, float dt) {
  time_since_seen_ += dt;
  time_since_frame_ = look ? 0.0f : time_since_frame_ + dt;
  if (look && std::isfinite(look->lost_duration)) time_since_seen_ = look->lost_duration;
  for (int i = 0; i < n_obs; ++i) misses_ += !obs[i].matched;
  const bool missed = look && time_since_seen_ >= p_->t_grace && misses_ >= p_->n_grace;
  const bool silent = time_since_frame_ >= p_->t_silent;
  if (missed) return LossCause::kNotMatched;
  if (silent) return LossCause::kSilent;
  return LossCause::kNone;
}

void ModeMachine::start_search() {
  reset();
  mode_ = Mode::SEARCH;
}

bool ModeMachine::should_give_up(float max_cell_mass, float out_of_window) const {
  return time_since_loss_ > p_->t_max || max_cell_mass < p_->p_min ||
         out_of_window > p_->p_out_max;
}

}  // namespace leader_search
