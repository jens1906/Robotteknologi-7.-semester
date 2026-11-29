// Lost-leader search: wiring of the components and the per-tick sequence. See search_filter.hpp.
#include "leader_search/search_filter.hpp"

namespace leader_search {

// ------------------------------------------------------------------------------------------------
// Setup

void SearchFilter::carve(Arena& a) {
  grid_.carve(p_, a);
  occ_.carve(grid_, a);
  cam_.carve(grid_, a);
  belief_.carve(grid_, a);
  forecast_.carve(grid_, p_, a);
  planner_.carve(grid_, p_, a);
  coverage_.carve(grid_, forecast_, p_, a);
  edge_ = a.alloc<uint8_t>(grid_.NS);
}

bool SearchFilter::init(const Params& p, std::string* err) {
  if (!validate(p, err)) return false;
  p_ = p;
  Arena count;  // sizes only
  carve(count);
  if (!arena_.reserve(count.used())) {
    if (err) *err = "out of memory";
    return false;
  }
  carve(arena_);
  grid_.setup();
  grid_.centre_on(Pose2{});
  occ_.configure(p_);
  cam_.configure(p_);
  belief_.configure(p_);
  forecast_.setup(p_);
  planner_.configure(p_);
  coverage_.configure(p_);
  mode_.configure(p_);
  reset();
  return true;
}

void SearchFilter::reset() { reset_state(false); }

void SearchFilter::reset_state(bool keep_occ) {
  belief_.reset();
  if (!keep_occ) occ_.reset();
  cam_.clear();
  forecast_.reset();
  planner_.reset();
  coverage_.reset();
  edge_.fill(kEdgeBlocked);
  mode_.reset();
  has_track_ = clamped_ = false;
}

const char* SearchFilter::stage_name(int s) {
  static const char* names[kNumStages] = {"shift", "rasterize", "edge mask", "heading diffusion",
                                          "move", "observe + normalise", "forecast", "dijkstra",
                                          "coverage", "path"};
  return s >= 0 && s < kNumStages ? names[s] : "?";
}

const uint8_t* SearchFilter::edge_open() const {
  occ_.expand_edges(edge_.data());
  return edge_.data();
}

// ------------------------------------------------------------------------------------------------
// Belief part of a tick

// Spec tick 1: whole-cell shift so the robot stays in the centre cell.
void SearchFilter::shift_window(const Pose2& robot) {
  const int dx = grid_.origin_x_for(robot) - grid_.ox;
  const int dy = grid_.origin_y_for(robot) - grid_.oy;
  if (dx == 0 && dy == 0) return;
  belief_.shift(dx, dy);
  occ_.shift(dx, dy);
  grid_.ox += dx;
  grid_.oy += dy;
}

void SearchFilter::on_loss(const TrackInit& t, const Pose2& robot, const ScanView* scan) {
  reset_state(true);
  shift_window(robot);  // the occupancy so far moves with the window
  occ_.rasterize(robot, scan, true);
  // The leader's own returns are no wall (the seed would land in its footprint).
  occ_.clear_disc(t.p, p_.leader_clear);
  occ_.build_edges();

  // Clamp p into the window (warn via SearchOutput::clamped).
  clamped_ = grid_.cell_of(t.p) < 0;
  const Vec2 p = clamped_ ? grid_.clamp_into_window(t.p) : t.p;
  // Geodesic distances from p for the seed's wall cut.
  planner_.plan(occ_, grid_.cell_of(p), nullptr, 0, seed_reach(t, grid_.r));
  belief_.seed(t, p, occ_, planner_.dists());
  mode_.start_search();
  last_track_ = t;
  last_seen_ = t.p;
  has_track_ = true;
}

void SearchFilter::filter_tick(const Pose2& robot, const ScanView* scan,
                               const Observation* looked, float dt) {
  timer_.begin();
  belief_.clear_dropped();
  shift_window(robot);
  timer_.end(kStShift);
  occ_.rasterize(robot, scan);
  timer_.end(kStRaster);
  // Only cells near the support need edges: elsewhere there is no mass to move.
  const int n_sub = belief_.substeps(dt);
  occ_.build_edges(grid_.region(grid_.expand(belief_.support(), n_sub + 1)));
  timer_.end(kStEdges);
  belief_.predict(dt, occ_, &timer_);
  timer_.begin();
  if (looked) {
    cam_.cast(looked->robot, occ_);
  } else {
    cam_.clear();
  }
  belief_.observe_normalise(&cam_);
  timer_.end(kStObserve);
}

// ------------------------------------------------------------------------------------------------
// Robot side (spec tick 7-9)

int8_t SearchFilter::heading_at(Vec2 q) const {
  const int32_t c = grid_.cell_of(q);
  if (c < 0) return -1;
  int8_t best = -1;
  float bv = belief_.stopped().at(c);
  for (int h = 0; h < kHeadings; ++h)
    if (belief_.moving().at(c, h) > bv) bv = belief_.moving().at(c, h), best = static_cast<int8_t>(h);
  return best;
}

void SearchFilter::search_path(const Pose2& robot, SearchOutput* out) {
  const float t_now = mode_.time_since_loss();
  timer_.begin();
  // A new forecast once the last one is done, a few prediction steps per tick. The first after a
  // loss is computed at once: there is nothing to plan on before it.
  if (!forecast_.running()) forecast_.begin(belief_, occ_, robot, t_now);
  forecast_.advance(forecast_.ready() ? forecast_.steps_per_tick() : -1);
  timer_.end(kStForecast);
  PathView path;
  const CoverageOptimizer::Result r =
      coverage_.plan(robot, occ_, planner_, forecast_, t_now, &path, &timer_);
  if (!r.valid) return;
  out->path = path;
  out->path_valid = path.size > 0;
  out->intercept = r.goal;
  out->target = r.target;
  out->target_heading = heading_at(r.target);
  out->target_switched = r.switched;
  out->p_detect = r.p_detect;
}

// GIVE_UP: path to the last-seen point (kept in odom, clamped into the window), then rotate.
void SearchFilter::give_up_path(const Pose2& robot, SearchOutput* out) {
  if (dist(last_seen_, xy(robot)) <= p_.giveup_reach) {
    out->path = planner_.turn_in_place(robot, 1.0f);
    out->path_valid = true;
    return;
  }
  const Vec2 g = grid_.cell_of(last_seen_) < 0 ? grid_.clamp_into_window(last_seen_) : last_seen_;
  int goal = grid_.cell_of(g);
  planner_.plan(occ_, grid_.cell_of(xy(robot)), &goal, goal >= 0 ? 1 : 0);
  Vec2 gp = g;
  if (!planner_.reachable(goal)) {  // unreachable: nearest reachable cell
    goal = planner_.nearest_reachable(g);
    if (goal >= 0) gp = grid_.centre(goal);
  }
  out->intercept = gp;
  out->path = planner_.build_path(robot, goal, gp, g, 0.0f);  // all the way to the last-seen point
  out->path_valid = out->path.size > 0;
}

// ------------------------------------------------------------------------------------------------
// Tick and state machine.

SearchOutput SearchFilter::step(const Pose2& robot, const ScanView* scan, const Observation* obs,
                                int32_t obs_count, float dt) {
  SearchOutput out;
  timer_.clear();
  const Observation* match = nullptr;
  const Observation* look = nullptr;
  for (int i = 0; i < obs_count; ++i) (obs[i].matched ? match : look) = &obs[i];
  // While tracking, keep the occupancy current (the belief is empty: the shift moves nothing
  // else), so a search starts with every wall seen so far.
  const bool tracking = mode_.mode() == Mode::TRACKING;
  if (tracking) {
    // The leader shows up in the scan: its returns are not walls.
    const bool here = match && match->has_track;
    const bool known = here || has_track_;
    occ_.set_exclusion(here ? match->track.p : last_seen_, known ? p_.leader_clear : 0.0f);
    shift_window(robot);
    occ_.rasterize(robot, scan);
    occ_.set_exclusion(Vec2{}, 0.0f);
  }

  // Reacquired: back to TRACKING at once; the tracker is reseeded from the detection.
  if (match) {
    if (match->has_track) {
      last_track_ = match->track;
      last_seen_ = match->track.p;
      has_track_ = true;
    }
    out.reacquired = mode_.on_match();
    if (out.reacquired) coverage_.reset();
    out.mode = mode_.mode();
    return out;
  }

  float dt_eff = dt;
  if (tracking) {
    const LossCause cause = mode_.tracking_tick(obs, obs_count, look, dt);
    if (!has_track_ || cause == LossCause::kNone) {
      out.mode = mode_.mode();
      return out;
    }
    out.lost = cause;
    out.lost_after = mode_.time_since_seen();
    on_loss(last_track_, robot, nullptr);  // this tick's scan is already in the occupancy
    out.clamped = clamped_;
    dt_eff = out.lost_after;  // predict from the last sighting to now
    scan = nullptr;           // already rasterized
  }

  mode_.add_search_time(dt_eff);
  if (mode_.mode() == Mode::SEARCH) {
    filter_tick(robot, scan, look, dt_eff);
    if (mode_.should_give_up(belief_.max_cell_mass(), belief_.out_of_window())) {
      mode_.give_up();
    } else {
      search_path(robot, &out);
    }
  } else {  // GIVE_UP: keep the window and occupancy current, drive to the last-seen point
    shift_window(robot);
    occ_.rasterize(robot, scan);
  }
  if (mode_.mode() == Mode::GIVE_UP) give_up_path(robot, &out);
  out.mode = mode_.mode();
  out.out_of_window = belief_.out_of_window();
  out.dropped_mass = belief_.dropped();
  out.time_since_loss = mode_.time_since_loss();
  return out;
}

}  // namespace leader_search
