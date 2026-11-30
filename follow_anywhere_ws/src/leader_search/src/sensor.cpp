#include "leader_search/sensor.hpp"

namespace leader_search {

void CameraModel::carve(const Grid& g, Arena& a) {
  g_ = &g;
  seen_ = a.alloc<uint8_t>(g.N);
}

void CameraModel::configure(const Params& p) {
  fov_ = p.cam_fov;
  range_ = p.cam_range;
  yaw_ = p.cam_yaw;
  miss_[0] = 1.0f;
  for (int k = 0; k < kPdBins; ++k) miss_[k + 1] = 1.0f - p.p_d[k];
}

// Rays half a cell apart at full range across the FOV; each stops at the first occupied cell, which
// it still sees (a cell is 0.5 m: a leader standing against a wall or pillar is in a wall cell; the
// robot's own cell does not stop the ray).
// visit(c, seen value) once per newly seen cell (seen_ marks them).
template <class F>
void CameraModel::rays(const Pose2& robot, const OccupancyMap& occ, F&& visit) {
  const float r = g_->r;
  const float yaw = robot.yaw + yaw_;
  const Vec2 g0 = g_->to_grid(xy(robot));
  const int32_t own = g_->cell_of(xy(robot));
  const float step = spacing_ * r / range_;  // ray spacing at full range
  const float range2 = range_ * range_;
  const int n_rays = static_cast<int>(std::ceil(fov_ / step)) + 1;
  for (int i = 0; i < n_rays; ++i) {
    const float a = yaw - 0.5f * fov_ + fov_ * i / (n_rays - 1);
    const float gx1 = g0.x + range_ * std::cos(a) / r;
    const float gy1 = g0.y + range_ * std::sin(a) / r;
    traverse(g0.x, g0.y, gx1, gy1, g_->W, [&](int c) {
      const bool stop = c != own && occ.occupied(c);
      if (seen_[c]) return !stop;
      const Vec2 q = g_->centre(c);
      const float d2 = (q.x - robot.x) * (q.x - robot.x) + (q.y - robot.y) * (q.y - robot.y);
      if (d2 <= range2) {
        int bin = 0;  // floor(d), capped, without a square root
        while (bin < kPdBins - 1 && d2 >= float((bin + 1) * (bin + 1))) ++bin;
        seen_[c] = static_cast<uint8_t>(1 + bin);
        visit(c, seen_[c]);
      }
      return !stop;
    });
  }
}

void CameraModel::cast(const Pose2& robot, const OccupancyMap& occ) {
  seen_.fill(0);
  rays(robot, occ, [](int, uint8_t) {});
}

int32_t CameraModel::cast_list(const Pose2& robot, const OccupancyMap& occ, int32_t* cells,
                               uint8_t* bins, int32_t cap) {
  int32_t n = 0;
  rays(robot, occ, [&](int c, uint8_t v) {
    if (n < cap) {
      cells[n] = c;
      bins[n] = v;
      ++n;
    } else {
      seen_[c] = 0;  // not listed: do not leave it marked
    }
  });
  for (int i = 0; i < n; ++i) seen_[cells[i]] = 0;
  return n;
}

}  // namespace leader_search
