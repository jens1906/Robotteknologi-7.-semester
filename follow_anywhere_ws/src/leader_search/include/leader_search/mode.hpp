// TRACKING / SEARCH / GIVE_UP state machine: when the leader counts as lost, when the search gives
// up. Pure bookkeeping on observations and belief statistics; no grid.
#pragma once

#include "leader_search/params.hpp"
#include "leader_search/types.hpp"

namespace leader_search {

class ModeMachine {
 public:
  void configure(const Params& p) { p_ = &p; }
  void reset();  // TRACKING, all clocks and counters 0

  Mode mode() const { return mode_; }

  // A re-ID match: back to TRACKING at once. Returns whether that left SEARCH / GIVE_UP.
  bool on_match();
  // One TRACKING tick with the camera frames since the last one (look: the newest unmatched).
  // Lost only on evidence: unmatched frames for t_grace by perception's own clock (lost_duration)
  // and at least n_grace of them; or no camera frame at all for t_silent. n_grace keeps a single
  // missed re-ID on a slow camera (3 Hz: one frame = 0.33 s) a miss. A tick without a frame is not
  // a miss: on a slow camera that would flip TRACKING -> SEARCH -> TRACKING between frames.
  LossCause tracking_tick(const Observation* obs, int32_t n_obs, const Observation* look,
                          float dt);
  float time_since_seen() const { return time_since_seen_; }

  // TRACKING -> SEARCH (clocks restart).
  void start_search();
  void add_search_time(float dt) { time_since_loss_ += dt; }
  float time_since_loss() const { return time_since_loss_; }
  // SEARCH -> GIVE_UP after t_max, or when the belief is too flat or mostly out of the window.
  bool should_give_up(float max_cell_mass, float out_of_window) const;
  void give_up() { mode_ = Mode::GIVE_UP; }

 private:
  const Params* p_ = nullptr;
  Mode mode_ = Mode::TRACKING;
  float time_since_seen_ = 0.0f, time_since_loss_ = 0.0f;
  float time_since_frame_ = 0.0f;  // since the last camera frame of any kind (TRACKING)
  int32_t misses_ = 0;             // unmatched camera frames since the last match
};

}  // namespace leader_search
