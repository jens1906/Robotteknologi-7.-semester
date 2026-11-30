// Per-stage profiling of one step() (steady_clock, no allocation; off unless enabled).
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>

#include "leader_search/types.hpp"

namespace leader_search {

class StageTimer {
 public:
  bool enabled = false;

  void clear() {
    if (enabled) std::fill(us_, us_ + kNumStages, 0.0);
  }
  void begin() {
    if (enabled) t0_ = now();
  }
  // Adds the time since the last begin()/end() to stage s.
  void end(int s) {
    if (!enabled) return;
    const int64_t t1 = now();
    us_[s] += std::chrono::duration<double, std::micro>(
                  std::chrono::steady_clock::duration(t1 - t0_)).count();
    t0_ = t1;
  }
  const double* us() const { return us_; }

 private:
  static int64_t now() { return std::chrono::steady_clock::now().time_since_epoch().count(); }
  int64_t t0_ = 0;
  double us_[kNumStages] = {};
};

}  // namespace leader_search
