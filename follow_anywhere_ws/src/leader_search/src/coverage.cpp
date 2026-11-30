#include "leader_search/coverage.hpp"

#include <algorithm>
#include <cstring>

namespace leader_search {
namespace {

constexpr float kSimDt = 0.2f;  // [s] robot motion integration step of the scorer
constexpr float kLookMargin = 0.1f;  // [rad] inside the MPC's full-vision sector edge

// Camera yaw while driving along seg_yaw: towards want, but at most just inside the full-vision
// sector off the travel direction. Further round the MPC caps the speed (to 0 backwards) and the
// heading cost holds the camera there: the robot stands and stares instead of going.
float driving_yaw(float want, float seg_yaw, float sector_full) {
  const float lim = std::max(0.0f, sector_full - kLookMargin);
  return seg_yaw + std::min(lim, std::max(-lim, wrap(want - seg_yaw)));
}

Vec2 add(Vec2 a, Vec2 b) { return {a.x + b.x, a.y + b.y}; }
Vec2 sub(Vec2 a, Vec2 b) { return {a.x - b.x, a.y - b.y}; }
Vec2 mul(Vec2 a, float k) { return {a.x * k, a.y * k}; }

}  // namespace

void CoverageOptimizer::carve(const Grid& fine, const Forecast& fc, const Params& p, Arena& a) {
  g_ = &fine;
  const Grid& cg = fc.grid();
  // Cells one cast can see: the FOV sector's area plus its rim, in coarse cells.
  const float rc = cg.r, R = p.cam_range;
  cache_cap_ = std::min(cg.N, static_cast<int32_t>(0.5f * p.cam_fov * R * R / (rc * rc) +
                                                   2.0f * (R * p.cam_fov + 2.0f * R) / rc) + 16);
  cache_cells_ = a.alloc<int32_t>(static_cast<size_t>(kCacheSlots) * cache_cap_);
  cache_pd_ = a.alloc<float>(static_cast<size_t>(kCacheSlots) * cache_cap_);
  cam_.carve(fine, a);
  coarse_ = p.coverage_coarse;
  fine_cells_ = a.alloc<int32_t>(fine.N);
  fine_bins_ = a.alloc<uint8_t>(fine.N);
  pd_acc_ = a.alloc<float>(cg.N);
  miss_ = a.alloc<float>(cg.N);
  miss2_ = a.alloc<float>(cg.N);
  agg_ = a.alloc<float>(cg.N);
  touched_ = a.alloc<int32_t>(cg.N);
  front_ = a.alloc<int32_t>(cg.N);
  vis_cells_ = a.alloc<int32_t>(cg.N);
  vis_pd_ = a.alloc<float>(cg.N);
  mark_ = a.alloc<uint8_t>(cg.N);
  nb_ = a.alloc<uint8_t>(cg.N);
  inv_nb_ = a.alloc<float>(cg.N);
}

void CoverageOptimizer::configure(const Params& p) {
  p_ = &p;
  cam_.configure(p);
  cam_.set_ray_spacing(1.0f);
  cam_.clear();
  pd_acc_.fill(0.0f);
  miss_.fill(1.0f);
  mark_.fill(0);
  nb_t0_ = -1.0f;
  for (auto& k : keys_) k.valid = false;
  hits_ = lookups_ = 0;
  has_prev_ = false;
}

// ------------------------------------------------------------------------------------------------
// Objective

void CoverageOptimizer::score(SearchPlan* plan, const Pose2& robot, const Forecast& fc,
                              float t_now) {
  const Params& p = *p_;
  const Grid& cg = fc.grid();
  const OccupancyMap& co = fc.occupancy();
  const int H = fc.steps();
  const float dt = fc.dt(), t0 = fc.t0();
  // Share of a cell's mass that arrives from its neighbours per forecast step.
  const float alpha = std::min(1.0f, fc.mixing_speed() * dt / cg.r);
  const int n = plan->n;
  if (fc.t0() != nb_t0_) {  // a new forecast: its map's neighbour tables, an empty cast cache
    nb_t0_ = fc.t0();
    for (auto& k : keys_) k.valid = false;
    for (int c = 0; c < cg.N; ++c) {
      const int x = c % cg.W, y = c / cg.W;
      unsigned m = 0;
      int k = 0;
      if (!co.occupied(c))
        for (int h = 0; h < kHeadings; ++h)
          if (cg.in_window(x + kDX[h], y + kDY[h]) && !co.occupied((y + kDY[h]) * cg.W + x + kDX[h]))
            m |= 1u << h, ++k;
      nb_[c] = static_cast<uint8_t>(m);
      inv_nb_[c] = k ? 1.0f / k : 0.0f;
    }
  }

  // Robot motion along the polyline: the camera turns toward the segment's look rule at omega_max,
  // the robot drives at the MPC's vision-sector speed for the angle between camera and travel.
  Vec2 pos = plan->wp[0];
  float yaw = robot.yaw;
  int seg = 0;  // travelling wp[seg] -> wp[seg + 1]
  float t = 0.0f, t_done = n <= 1 ? 0.0f : -1.0f;
  // Direction of each segment (the robot drives straight from wp[i] to wp[i + 1]).
  float seg_dir[SearchPlan::kMaxWp];
  for (int i = 0; i + 1 < n; ++i) {
    const Vec2 d = sub(plan->wp[i + 1], plan->wp[i]);
    seg_dir[i] = d.x * d.x + d.y * d.y > 1e-12f ? std::atan2(d.y, d.x) : robot.yaw;
  }
  auto sim = [&](float h) {
    const int ls = std::min(seg, std::max(0, n - 2));
    const float seg_yaw = seg < n - 1 ? seg_dir[seg] : yaw;
    float want = seg_yaw;
    if (!plan->motion[ls]) {
      const Vec2 l = sub(plan->look[ls], pos);
      if (l.x * l.x + l.y * l.y > 0.04f) want = std::atan2(l.y, l.x);
      if (seg < n - 1) want = driving_yaw(want, seg_yaw, p.sector_full);
    }
    const float turn = p.omega_max * h;
    yaw += std::min(turn, std::max(-turn, wrap(want - yaw)));
    if (seg >= n - 1) return;
    const float beta = std::fabs(wrap(seg_yaw - yaw));
    float d = (beta < p.sector_full ? p.v_full : beta < p.sector_part ? p.v_part : 0.0f) * h;
    while (d > 0.0f && seg < n - 1) {
      const float rem = dist(pos, plan->wp[seg + 1]);
      if (rem <= d) {
        pos = plan->wp[seg + 1];
        d -= rem;
        ++seg;
      } else {
        pos = add(pos, mul(sub(plan->wp[seg + 1], pos), d / rem));
        d = 0.0f;
      }
    }
    if (seg >= n - 1 && t_done < 0.0f) t_done = t + h;
  };

  float p_det = 0.0f, ew = 0.0f;
  Vec2 ex{};
  int32_t n_touched = 0;
  bool first = true;
  for (int j = 0; j <= H; ++j) {
    const float tau = t0 + j * dt - t_now;  // look time from now
    if (tau < 0.05f) continue;              // the current frame is already in the belief
    while (t + 1e-4f < tau) {
      const float h = std::min(kSimDt, tau - t);
      sim(h);
      t += h;
    }
    if (!first) transport(co, alpha, &n_touched);
    first = false;
    const int32_t* vc;
    const float* vp;
    const int32_t nv = visible(Pose2{pos.x, pos.y, yaw}, cg, &vc, &vp);
    const float* bk = fc.slot(j);
    float g = 0.0f;
    for (int i = 0; i < nv; ++i) {
      const int c = vc[i];
      const float b = bk[c];
      if (b <= 0.0f) continue;
      const float m = miss_[c];
      if (m == 1.0f && n_touched < cg.N) touched_[n_touched++] = c;
      const float pd = vp[i];
      const float w = b * m * pd;
      g += w;
      const Vec2 q = cg.centre(c);
      ex = add(ex, mul(q, w));
      ew += w;
      miss_[c] = m * (1.0f - pd);
    }
    p_det += g;  // first detections at different looks are disjoint events
  }
  for (int i = 0; i < n_touched; ++i) miss_[touched_[i]] = 1.0f;

  float T = t_done;
  if (T < 0.0f) {  // not at the end within the horizon: the rest at full speed
    float rem = seg < n - 1 ? dist(pos, plan->wp[seg + 1]) : 0.0f;
    for (int i = seg + 1; i < n - 1; ++i) rem += dist(plan->wp[i], plan->wp[i + 1]);
    T = t + rem / p.v_full;
  }
  plan->P = std::min(1.0f, p_det);
  plan->T = T;
  plan->J = plan->P - p.time_weight * T;
  plan->expect = ew > 0.0f ? mul(ex, 1.0f / ew) : fallback_expect(*plan, fc, t_now);
}

Vec2 CoverageOptimizer::fallback_expect(const SearchPlan& plan, const Forecast& fc,
                                        float t_now) const {
  const Grid& cg = fc.grid();
  const int H = fc.steps();
  const float tj = (t_now + std::max(0.0f, plan.T) - fc.t0()) / fc.dt();
  const int j = std::min(H, std::max(0, static_cast<int>(std::lround(tj))));
  const float* b = fc.slot(j);
  const int32_t gc = cg.cell_of(plan.goal);
  if (gc >= 0) {
    const int x = gc % cg.W, y = gc / cg.W;
    double s = 0, sx = 0, sy = 0;
    for (int dy = -1; dy <= 1; ++dy)
      for (int dx = -1; dx <= 1; ++dx) {
        if (!cg.in_square(x + dx, y + dy)) continue;
        const int q = (y + dy) * cg.W + x + dx;
        const Vec2 cc = cg.centre(q);
        s += b[q];
        sx += b[q] * cc.x;
        sy += b[q] * cc.y;
      }
    if (s > 0) return Vec2{float(sx / s), float(sy / s)};
  }
  int32_t best = -1;
  float bv = 0.0f;
  for (int c = 0; c < cg.N; ++c)
    if (b[c] > bv) bv = b[c], best = c;
  return best >= 0 ? local_mean(fc, b, best) : plan.goal;
}

int32_t CoverageOptimizer::visible(const Pose2& pose, const Grid& cg, const int32_t** cells,
                                   const float** pd) {
  uint32_t kx, ky, kyaw;
  std::memcpy(&kx, &pose.x, 4);
  std::memcpy(&ky, &pose.y, 4);
  std::memcpy(&kyaw, &pose.yaw, 4);
  const uint32_t h = (kx * 73856093u) ^ (ky * 19349663u) ^ (kyaw * 83492791u);
  const int slot = static_cast<int>((h ^ (h >> 15)) % kCacheSlots);
  CastKey& k = keys_[slot];
  int32_t* sc = cache_cells_.data() + static_cast<size_t>(slot) * cache_cap_;
  float* sp = cache_pd_.data() + static_cast<size_t>(slot) * cache_cap_;
  ++lookups_;
  if (k.valid && k.x == kx && k.y == ky && k.yaw == kyaw) {
    ++hits_;
    *cells = sc;
    *pd = sp;
    return cache_n_[slot];
  }
  // Cast on the fine map; each visible fine cell adds p_d / f^2 to its coarse cell.
  const int32_t nf = cam_.cast_list(pose, *view_, fine_cells_.data(), fine_bins_.data(), g_->N);
  const float* miss = cam_.miss_factor();
  const float share = 1.0f / static_cast<float>(coarse_ * coarse_);
  int32_t n = 0;
  for (int i = 0; i < nf; ++i) {
    const int32_t c = cg.cell_of(g_->centre(fine_cells_[i]));
    if (c < 0) continue;
    if (pd_acc_[c] == 0.0f) vis_cells_[n++] = c;
    pd_acc_[c] += (1.0f - miss[fine_bins_[i]]) * share;
  }
  for (int i = 0; i < n; ++i) {
    const int32_t c = vis_cells_[i];
    vis_pd_[i] = std::min(1.0f, pd_acc_[c]);
    pd_acc_[c] = 0.0f;
  }
  *cells = vis_cells_.data();
  *pd = vis_pd_.data();
  if (n <= cache_cap_) {
    std::memcpy(sc, vis_cells_.data(), n * sizeof(int32_t));
    std::memcpy(sp, vis_pd_.data(), n * sizeof(float));
    cache_n_[slot] = n;
    k = CastKey{kx, ky, kyaw, true};
  }
  return n;
}

void CoverageOptimizer::transport(const OccupancyMap& co, float alpha, int32_t* n_touched) {
  if (alpha <= 0.0f || *n_touched == 0) return;
  const int W = co.grid().W;
  int off[kHeadings];
  for (int h = 0; h < kHeadings; ++h) off[h] = kDY[h] * W + kDX[h];
  // Front: the touched cells and their free neighbours (where fractions below 1 can move to).
  int32_t nf = 0;
  for (int i = 0; i < *n_touched; ++i) {
    const int c = touched_[i];
    if (!mark_[c]) mark_[c] = 1, front_[nf++] = c;
    const unsigned m = nb_[c];
    for (int h = 0; h < kHeadings; ++h) {
      const int q = c + off[h];
      if (((m >> h) & 1u) && !mark_[q]) mark_[q] = 1, front_[nf++] = q;
    }
  }
  for (int i = 0; i < nf; ++i) {
    const int c = front_[i];
    const unsigned m = nb_[c];
    float sum = 0.0f;
    for (int h = 0; h < kHeadings; ++h)
      if ((m >> h) & 1u) sum += miss_[c + off[h]];
    miss2_[c] = m ? (1.0f - alpha) * miss_[c] + alpha * sum * inv_nb_[c] : miss_[c];
  }
  int32_t nt = 0;
  for (int i = 0; i < nf; ++i) {
    const int c = front_[i];
    miss_[c] = miss2_[c];
    mark_[c] = 0;
    if (miss_[c] < 1.0f) touched_[nt++] = c;
  }
  *n_touched = nt;
}

// Vision-sector travel time to cell: path length d from Dijkstra, first-leg bearing beta from the
// furthest cell on the parent chain that the robot sees directly.
// d = |robot -> leg| + Dijkstra distance leg -> cell + |cell centre -> pk|.
float CoverageOptimizer::travel_time(const Pose2& robot, const GridPlanner& planner, int32_t cell,
                                     Vec2 pk) const {
  const Params& p = *p_;
  if (!planner.reachable(cell)) return kInf;
  const Vec2 rp = xy(robot);
  int leg_cell = cell;
  for (int c = cell; c >= 0; c = planner.parent(c)) {
    if (planner.line_of_sight(rp, g_->centre(c))) {
      leg_cell = c;
      break;
    }
  }
  const Vec2 leg = leg_cell == cell ? pk : g_->centre(leg_cell);
  float d = dist(leg, rp);
  if (leg_cell != cell)
    d += planner.dist(cell) - planner.dist(leg_cell) + dist(pk, g_->centre(cell));
  if (d < 1e-3f) return 0.0f;
  const float beta = std::fabs(wrap(std::atan2(leg.y - rp.y, leg.x - rp.x) - robot.yaw));
  const float turn = (beta - p.sector_full) / p.omega_max;
  if (beta < p.sector_full) return d / p.v_full;
  if (beta < p.sector_part) {
    const float strafe = p.v_part > 0.0f ? d / p.v_part : kInf;
    return std::min(strafe, turn + d / p.v_full);
  }
  return turn + d / p.v_full;
}

// ------------------------------------------------------------------------------------------------
// Goals

// Fine planner cell for a goal point: its own cell if reachable, else the nearest reachable fine
// cell within half a coarse cell (the point may lie in a wall cell of the fine map).
int32_t CoverageOptimizer::fine_goal(const GridPlanner& planner, const Forecast& fc, Vec2 q,
                                     Vec2* pt) const {
  const int32_t f = g_->cell_of(q);
  if (planner.reachable(f)) {
    *pt = q;
    return f;
  }
  const float half = 0.5f * fc.grid().r;
  const int k = static_cast<int>(std::ceil(half / g_->r));
  const int fx = static_cast<int>(std::floor(q.x / g_->r)) - g_->ox;
  const int fy = static_cast<int>(std::floor(q.y / g_->r)) - g_->oy;
  int32_t best = -1;
  float best_d = kInf;
  for (int y = fy - k; y <= fy + k; ++y)
    for (int x = fx - k; x <= fx + k; ++x) {
      if (!g_->in_window(x, y)) continue;
      const int c = y * g_->W + x;
      if (!planner.reachable(c)) continue;
      const float d = dist(g_->centre(c), q);
      if (d <= 1.5f * half && d < best_d) best_d = d, best = c;
    }
  if (best >= 0) *pt = g_->centre(best);
  return best;
}

Vec2 CoverageOptimizer::local_mean(const Forecast& fc, const float* b, int32_t c) const {
  const Grid& cg = fc.grid();
  const int x = c % cg.W, y = c / cg.W;
  double s = 0, sx = 0, sy = 0;
  for (int dy = -1; dy <= 1; ++dy)
    for (int dx = -1; dx <= 1; ++dx) {
      if (!cg.in_square(x + dx, y + dy)) continue;
      const int q = (y + dy) * cg.W + x + dx;
      const Vec2 cc = cg.centre(q);
      s += b[q];
      sx += b[q] * cc.x;
      sy += b[q] * cc.y;
    }
  return s > 0 ? Vec2{float(sx / s), float(sy / s)} : cg.centre(c);
}

void CoverageOptimizer::forecast_maxima(const Forecast& fc, float t_now) {
  const Grid& cg = fc.grid();
  const int H = fc.steps();
  j0_ = fc.slot_at(t_now);
  agg_.fill(0.0f);
  for (int j = 0; j <= H; ++j) {
    peak_[j] = -1;
    if (j < j0_) continue;
    const float* bk = fc.slot(j);
    float pv = 0.0f;
    for (int c = 0; c < cg.N; ++c) {
      agg_[c] += bk[c];
      if (bk[c] > pv) pv = bk[c], peak_[j] = c;
    }
  }
  amax_ = 0.0f;
  for (int c = 0; c < cg.N; ++c) amax_ = std::max(amax_, agg_[c]);
  n_top_ = 0;
  for (int y = 0; y < cg.W; ++y)
    for (int x = 0; x < cg.W; ++x) {
      const int c = y * cg.W + x;
      const float v = agg_[c];
      if (v <= 0.0f || v < 0.01f * amax_) continue;
      bool is_max = true;
      for (int dy = -1; dy <= 1 && is_max; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
          if (!(dx || dy) || !cg.in_square(x + dx, y + dy)) continue;
          const int u = (y + dy) * cg.W + x + dx;
          // Ties: the lower index wins, so a plateau gives one maximum.
          if (agg_[u] > v || (agg_[u] == v && u < c)) {
            is_max = false;
            break;
          }
        }
      if (!is_max) continue;
      int i;  // insertion into the descending top list
      if (n_top_ < kTop) {
        i = n_top_++;
      } else if (v > agg_[top_[kTop - 1]]) {
        i = kTop - 1;
      } else {
        continue;
      }
      while (i > 0 && agg_[top_[i - 1]] < v) {
        top_[i] = top_[i - 1];
        --i;
      }
      top_[i] = c;
    }
  for (int j = j0_; j <= H; ++j)
    if (peak_[j] >= 0) peak_pt_[j] = local_mean(fc, fc.slot(j), peak_[j]);
  for (int i = 0; i < n_top_; ++i) top_pt_[i] = local_mean(fc, agg_.data(), top_[i]);
}

int32_t CoverageOptimizer::goal_cells(const OccupancyMap& occ, const Forecast& fc,
                                      int32_t* cells, int32_t cap) const {
  const float rad = 0.75f * fc.grid().r;  // fine_goal's search radius
  const int k = static_cast<int>(std::ceil(rad / g_->r));
  int32_t n = 0;
  auto add_around = [&](Vec2 q) {
    const int fx = static_cast<int>(std::floor(q.x / g_->r)) - g_->ox;
    const int fy = static_cast<int>(std::floor(q.y / g_->r)) - g_->oy;
    for (int y = fy - k; y <= fy + k; ++y)
      for (int x = fx - k; x <= fx + k; ++x) {
        if (!g_->in_window(x, y) || n >= cap) continue;
        const int c = y * g_->W + x;
        if (!occ.occupied(c) && dist(g_->centre(c), q) <= rad + 0.5f * g_->r) cells[n++] = c;
      }
  };
  for (int j = j0_; j <= fc.steps(); ++j)
    if (peak_[j] >= 0) add_around(peak_pt_[j]);
  for (int i = 0; i < n_top_; ++i) add_around(top_pt_[i]);
  return n;
}

// goals[0]: the intercept, the earliest forecast peak the robot reaches in time (spec tick 8,
// generalised from the constant-velocity line to the forecast). Then up to n_goals more: the
// largest local maxima of the forecast summed over the horizon, at least 2 coarse cells apart.
int32_t CoverageOptimizer::find_goals(const Pose2& robot, const GridPlanner& planner,
                                      const Forecast& fc, float t_now, Vec2* goals,
                                      int32_t* cells) const {
  const Params& p = *p_;
  const Grid& cg = fc.grid();
  int32_t n = 0, last = -1;
  Vec2 last_pt;
  for (int j = j0_; j <= fc.steps() && n == 0; ++j) {
    if (peak_[j] < 0) continue;
    Vec2 pt;
    const int32_t cell = fine_goal(planner, fc, peak_pt_[j], &pt);
    if (cell < 0) continue;
    last = cell;
    last_pt = pt;
    const float t_reach = fc.t0() + j * fc.dt() - t_now;
    if (travel_time(robot, planner, cell, pt) <= t_reach + p.t_margin) {
      goals[0] = pt;
      cells[0] = cell;
      n = 1;
    }
  }
  if (n == 0 && last >= 0) {  // none in time: the last reachable peak
    goals[0] = last_pt;
    cells[0] = last;
    n = 1;
  }
  if (n == 0 && n_top_ > 0) {  // nothing reachable on the peaks: nearest reachable to the mass
    const int32_t cell = planner.nearest_reachable(cg.centre(top_[0]));
    if (cell < 0) return 0;
    goals[0] = g_->centre(cell);
    cells[0] = cell;
    n = 1;
  }
  if (n == 0) return 0;
  const int want = std::min(p.n_goals, kMaxGoals - 1);
  for (int i = 0; i < n_top_ && n < want + 1; ++i) {
    Vec2 pt;
    const int32_t cell = fine_goal(planner, fc, top_pt_[i], &pt);
    if (cell < 0) continue;
    bool far = true;
    for (int k = 0; k < n && far; ++k) far = dist(goals[k], pt) >= 2.0f * cg.r;
    if (!far) continue;
    goals[n] = pt;
    cells[n] = cell;
    ++n;
  }
  return n;
}

// ------------------------------------------------------------------------------------------------
// Candidates

bool CoverageOptimizer::from_goal(const Pose2& robot, const GridPlanner& planner, int32_t cell,
                                  Vec2 goal, SearchPlan* out) const {
  int32_t n = planner.corners(robot, cell, goal, out->wp, SearchPlan::kMaxWp);
  if (n == 0) return false;
  n = GridPlanner::cut_end(out->wp, n, p_->standoff);
  if (n == 2 && dist(out->wp[0], out->wp[1]) < 1e-3f) n = 1;  // within standoff: turn in place
  out->n = n;
  out->goal = goal;
  for (int i = 0; i < SearchPlan::kMaxWp; ++i) {
    out->look[i] = goal;
    out->motion[i] = 0;
  }
  return true;
}

bool CoverageOptimizer::segment_free(const GridPlanner& planner, Vec2 a, Vec2 b,
                                     bool clear) const {
  const int32_t cb = g_->cell_of(b);
  if (cb < 0 || planner.blocked(cb)) return false;
  return planner.line_of_sight(a, b, clear);
}

// A waypoint the optimiser adds or moves: on a free cell that is not next to a wall.
// line_of_sight exempts a segment's end cells, and a waypoint pressed against a door frame gives a
// path the robot cannot drive. (The shortest path's own corners keep their place.)
bool CoverageOptimizer::waypoint_ok(const GridPlanner& planner, Vec2 q) const {
  const int32_t c = g_->cell_of(q);
  return c >= 0 && !planner.blocked(c) && !planner.near_wall(c);
}

// Last tick's plan from the current pose: drop the part already driven (up to the segment the
// robot is closest to) and start from the robot. False if what is left is no longer free. Only
// collision-free, not clear of the wall-adjacent cells: in a door or between pillars every cell is
// next to a wall, and dropping the plan there flips the route every tick.
bool CoverageOptimizer::retime(const SearchPlan& prev, const Pose2& robot,
                               const GridPlanner& planner, SearchPlan* out) const {
  const Vec2 rp = xy(robot);
  int seg = 0;
  float best = kInf;
  for (int i = 0; i + 1 < prev.n; ++i) {
    const Vec2 a = prev.wp[i], d = sub(prev.wp[i + 1], a);
    const float l2 = d.x * d.x + d.y * d.y;
    float u = l2 > 0.0f ? ((rp.x - a.x) * d.x + (rp.y - a.y) * d.y) / l2 : 0.0f;
    u = std::min(1.0f, std::max(0.0f, u));
    const float e = dist(rp, add(a, mul(d, u)));
    if (e < best) best = e, seg = i;
  }
  *out = prev;
  out->wp[0] = rp;
  int n = 1;
  for (int i = seg + 1; i < prev.n; ++i, ++n) {
    out->wp[n] = prev.wp[i];
    out->look[n - 1] = prev.look[i - 1];
    out->motion[n - 1] = prev.motion[i - 1];
  }
  if (prev.n <= 1) {
    out->look[0] = prev.look[0];
    out->motion[0] = prev.motion[0];
  }
  out->n = n;
  if (n == 2 && dist(out->wp[0], out->wp[1]) < 1e-3f) out->n = 1;
  for (int i = 0; i + 1 < out->n; ++i)
    if (!segment_free(planner, out->wp[i], out->wp[i + 1], false)) return false;
  return true;
}

// Deterministic hill climbing within opt_iters evaluations: camera rule of the first segments
// (each goal, or the direction of travel), a detour waypoint on the first segment, and lateral
// shifts of the first corners. Every move keeps the segments collision-free.
void CoverageOptimizer::local_search(SearchPlan* best, const Pose2& robot,
                                     const GridPlanner& planner, const Forecast& fc, float t_now,
                                     const Vec2* looks, int32_t n_looks) {
  const Params& p = *p_;
  int budget = p.opt_iters;
  // A change must be clearly better: the look rule of a segment (camera on the target vs. the way
  // ahead) often scores within noise of the other, and taking whichever is ahead this tick swings
  // the heading reference by up to the sector edge every tick.
  auto offer = [&](SearchPlan& c) {
    score(&c, robot, fc, t_now);
    --budget;
    const float need = 0.25f * p.switch_margin + 0.2f * p.switch_rel * std::fabs(best->J);
    if (c.J > best->J + std::max(1e-6f, need)) {
      *best = c;
      return true;
    }
    return false;
  };
  bool improved = true;
  while (improved && budget > 0) {
    improved = false;
    const int nseg = std::max(1, best->n - 1);
    for (int s = 0; s < std::min(nseg, 3) && budget > 0; ++s) {
      for (int o = -1; o < n_looks && budget > 0; ++o) {
        SearchPlan c = *best;
        if (o < 0) {
          if (c.motion[s]) continue;
          c.motion[s] = 1;
        } else {
          if (!c.motion[s] && dist(c.look[s], looks[o]) < 1e-3f) continue;
          c.motion[s] = 0;
          c.look[s] = looks[o];
        }
        improved |= offer(c);
      }
    }
    // Detour: a waypoint beside the middle of the first segment.
    if (best->n >= 2 && best->n < SearchPlan::kMaxWp) {
      const Vec2 a = best->wp[0], b = best->wp[1], d = sub(b, a);
      const float len = std::hypot(d.x, d.y);
      if (len > 2.0f * p.offset_step) {
        const Vec2 nrm{-d.y / len, d.x / len}, mid = mul(add(a, b), 0.5f);
        for (int k : {-2, -1, 1, 2}) {
          if (budget <= 0) break;
          const Vec2 q = add(mid, mul(nrm, k * p.offset_step));
          if (!waypoint_ok(planner, q) || !segment_free(planner, a, q) || !segment_free(planner, q, b))
            continue;
          SearchPlan c = *best;
          for (int i = c.n; i > 1; --i) {
            c.wp[i] = c.wp[i - 1];
            c.look[i] = c.look[i - 1];
            c.motion[i] = c.motion[i - 1];
          }
          c.wp[1] = q;
          ++c.n;
          improved |= offer(c);
        }
      }
    }
    // Look somewhere else after arriving: a short last segment towards another look point,
    // facing it (the camera's schedule continues past the goal).
    for (int o = 0; o < n_looks && budget > 0 && best->n < SearchPlan::kMaxWp; ++o) {
      const Vec2 end = best->wp[best->n - 1], d = sub(looks[o], end);
      const float len = std::hypot(d.x, d.y);
      const int last = std::max(0, best->n - 2);
      if (len < 2.0f * p.offset_step || (!best->motion[last] && dist(best->look[last], looks[o]) < 1e-3f))
        continue;
      const Vec2 q = add(end, mul(d, p.offset_step / len));
      if (!waypoint_ok(planner, q) || !segment_free(planner, end, q)) continue;
      SearchPlan c = *best;
      if (c.n == 1) {  // turning in place: the first look stays, the new one follows
        c.wp[1] = q;
        c.look[1] = looks[o];
        c.motion[1] = 0;
        c.n = 2;
        c.look[0] = looks[o];
      } else {
        c.wp[c.n] = q;
        c.look[c.n - 1] = looks[o];
        c.motion[c.n - 1] = 0;
        ++c.n;
      }
      improved |= offer(c);
    }
    // Lateral shifts of the first corners.
    for (int i = 1; i < std::min(best->n - 1, 4) && budget > 0; ++i) {
      const Vec2 d = sub(best->wp[i + 1], best->wp[i - 1]);
      const float len = std::hypot(d.x, d.y);
      if (len < 1e-3f) continue;
      const Vec2 nrm{-d.y / len, d.x / len};
      for (int k : {-2, -1, 1, 2}) {
        if (budget <= 0) break;
        const Vec2 q = add(best->wp[i], mul(nrm, k * p.offset_step));
        if (!waypoint_ok(planner, q) || !segment_free(planner, best->wp[i - 1], q) ||
            !segment_free(planner, q, best->wp[i + 1]))
          continue;
        SearchPlan c = *best;
        c.wp[i] = q;
        improved |= offer(c);
      }
    }
  }
}

int32_t CoverageOptimizer::look_points(const Forecast& fc, const Vec2* goals, int32_t n_goals,
                                       Vec2* out, int32_t cap) const {
  int32_t n = 0;
  auto add = [&](Vec2 q) {
    for (int i = 0; i < n; ++i)
      if (dist(out[i], q) < fc.grid().r) return;
    if (n < cap) out[n++] = q;
  };
  for (int i = 0; i < n_goals; ++i) add(goals[i]);
  for (int i = 0; i < n_top_; ++i) add(top_pt_[i]);
  return n;
}

PathView CoverageOptimizer::emit(const SearchPlan& plan, const Pose2& robot,
                                 GridPlanner& planner) const {
  const float sector = p_->sector_full;
  return planner.resample(robot, plan.wp, plan.n, [&](int seg, Vec2 q, float seg_yaw) {
    const int s = std::min(seg, std::max(0, plan.n - 2));
    if (plan.motion[s]) return seg_yaw;
    const float lx = plan.look[s].x - q.x, ly = plan.look[s].y - q.y;
    if (!(std::hypot(lx, ly) > 0.2f)) return seg_yaw;
    const float want = std::atan2(ly, lx);
    // Turning in place (one waypoint) or at the end: free; while driving: within the sector.
    if (plan.n <= 1 || dist(q, plan.wp[plan.n - 1]) < 1e-3f) return want;
    return driving_yaw(want, seg_yaw, sector);
  });
}

// ------------------------------------------------------------------------------------------------

CoverageOptimizer::Result CoverageOptimizer::plan(const Pose2& robot, const OccupancyMap& occ,
                                                  GridPlanner& planner, const Forecast& fc,
                                                  float t_now, PathView* path,
                                                  StageTimer* timer) {
  const Params& p = *p_;
  Result res;
  n_cand_ = 0;
  *path = PathView{};
  if (!fc.ready()) return res;
  set_view_map(&occ);  // this tick's map: cached views are stale
  forecast_maxima(fc, t_now);
  {
    const Span<int32_t> gc = planner.scratch_cells();
    planner.plan(occ, g_->cell_of(xy(robot)), gc.data(), goal_cells(occ, fc, gc.data(), gc.size()));
  }
  if (timer) timer->end(kStDijkstra);
  Vec2 goals[kMaxGoals];
  int32_t cells[kMaxGoals];
  const int32_t ng = find_goals(robot, planner, fc, t_now, goals, cells);
  if (ng == 0) return res;

  int best = -1;
  for (int g = 0; g < ng; ++g) {
    SearchPlan c;
    if (!from_goal(robot, planner, cells[g], goals[g], &c)) continue;
    score(&c, robot, fc, t_now);
    cand_[n_cand_++] = c;
    if (best < 0 || (p.coverage_enabled && c.J > cand_[best].J)) best = n_cand_ - 1;
    if (!p.coverage_enabled) break;  // baseline: the intercept only, facing it
    c.motion[0] = 1;  // variant: watch the way ahead first
    score(&c, robot, fc, t_now);
    cand_[n_cand_++] = c;
    if (c.J > cand_[best].J) best = n_cand_ - 1;
  }
  if (best < 0) return res;
  SearchPlan chosen = cand_[best];
  if (p.coverage_enabled && has_prev_) {
    // Hysteresis. The current branch: the fresh candidates heading for a goal near the last plan's
    // goal (the forecast moved it: the goal follows), the last plan re-timed, or, when neither
    // exists, a new path to the last goal. The re-timed plan keeps its route unless a fresh one to
    // the same goal is better by the margin (two routes round a pillar score alike and the best
    // flips with every scan); another branch must beat the branch by switch_margin +
    // switch_rel * |J| and not within switch_hold of the last switch.
    const float same = 2.0f * fc.grid().r;
    const int n_fresh = n_cand_;
    int bb = -1, ob = -1;  // best of the current branch / of the others
    for (int i = 0; i < n_fresh; ++i) {
      int& k = dist(cand_[i].goal, prev_.goal) < same ? bb : ob;
      if (k < 0 || cand_[i].J > cand_[k].J) k = i;
    }
    SearchPlan warm;
    bool have_warm = retime(prev_, robot, planner, &warm);
    if (!have_warm && bb < 0) {
      Vec2 pt;
      const int32_t cell = fine_goal(planner, fc, prev_.goal, &pt);
      have_warm = cell >= 0 && from_goal(robot, planner, cell, pt, &warm);
    }
    if (have_warm && n_cand_ < kMaxCand) {  // at most 2 (n_goals + 1) fresh: there is room
      if (bb >= 0) warm.goal = cand_[bb].goal;  // the branch's goal as the forecast has it now
      score(&warm, robot, fc, t_now);
      cand_[n_cand_++] = warm;
      if (bb < 0 ||
          warm.J + p.switch_margin + p.switch_rel * std::fabs(warm.J) >= cand_[bb].J)
        bb = n_cand_ - 1;
    }
    if (bb >= 0) {
      chosen = cand_[bb];
      const bool hold_over = t_now - last_switch_t_ >= p.switch_hold;
      if (ob >= 0 && hold_over &&
          cand_[ob].J > chosen.J + p.switch_margin + p.switch_rel * std::fabs(chosen.J)) {
        chosen = cand_[ob];
        last_switch_t_ = t_now;
      }
    } else {
      last_switch_t_ = t_now;  // the branch is gone: take the best, a switch
    }
  }
  if (p.coverage_enabled) {
    Vec2 looks[kMaxLooks];
    const int32_t nl = look_points(fc, goals, ng, looks, kMaxLooks);
    local_search(&chosen, robot, planner, fc, t_now, looks, nl);
  }
  const bool switched = has_prev_ && dist(chosen.goal, prev_.goal) > 2.0f * fc.grid().r;
  constexpr float kTargetGain = 0.2f;  // per tick: ~0.5 s time constant at 10 Hz
  if (!has_prev_ || switched) {
    target_ = chosen.expect;
  } else {
    target_ = add(target_, mul(sub(chosen.expect, target_), kTargetGain));
  }
  prev_ = chosen;
  has_prev_ = true;
  // Debug order: the chosen plan first.
  if (n_cand_ < kMaxCand) cand_[n_cand_++] = cand_[0];
  cand_[0] = chosen;

  if (timer) timer->end(kStCoverage);
  *path = emit(chosen, robot, planner);
  if (timer) timer->end(kStPath);
  res.valid = path->size > 0;
  res.goal = chosen.goal;
  res.target = target_;
  res.switched = switched;
  res.p_detect = chosen.P;
  return res;
}

}  // namespace leader_search
