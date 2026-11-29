// Camera (D455 + re-ID) model: which window cells a pose sees, and the detection probability p_d
// per range bin. One definition for the observation update and for planning what to look at.
#pragma once

#include "leader_search/arena.hpp"
#include "leader_search/grid.hpp"
#include "leader_search/occupancy.hpp"

namespace leader_search {

class CameraModel {
 public:
  void carve(const Grid& g, Arena& a);
  void configure(const Params& p);

  // Marks the cells the camera sees from robot: seen[c] = 1 + range bin, 0 = not seen. Rays stop
  // at occupied cells.
  void cast(const Pose2& robot, const OccupancyMap& occ);
  void clear() { seen_.fill(0); }
  // The same visible set as a list (planning): writes up to cap cells and their seen values, returns
  // the count. Leaves seen() all zero (only the touched cells are cleared, no full-window pass).
  int32_t cast_list(const Pose2& robot, const OccupancyMap& occ, int32_t* cells, uint8_t* bins,
                    int32_t cap);
  const uint8_t* seen() const { return seen_.data(); }

  // Non-detection factor 1 - p_d per seen value (index 0 = not seen: 1).
  const float* miss_factor() const { return miss_; }
  float p_detect(uint8_t seen_value) const { return 1.0f - miss_[seen_value]; }

  // Ray spacing at full range, in cells (default 0.5: no cell is skipped). The planner's views use
  // 1: half the rays; a ray visits every cell it crosses, so cells are only missed at the far edge.
  void set_ray_spacing(float cells) { spacing_ = cells; }

  float fov() const { return fov_; }
  float range() const { return range_; }
  float yaw_offset() const { return yaw_; }

 private:
  const Grid* g_ = nullptr;
  float fov_ = 0.0f, range_ = 0.0f, yaw_ = 0.0f, spacing_ = 0.5f;
  template <class F>
  void rays(const Pose2& robot, const OccupancyMap& occ, F&& visit);
  float miss_[kPdBins + 1] = {};
  Span<uint8_t> seen_;
};

}  // namespace leader_search
