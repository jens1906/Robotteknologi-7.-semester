// Search parameters: defaults, validation and YAML loading.
#pragma once

#include <string>

#include "leader_search/types.hpp"

namespace leader_search {

struct Params {
  float rate_hz = 10.0f;       // search tick rate, dt = 1 / rate_hz
  float window_radius = 15.0f; // [m] round window around the robot; 0 = square of window_cells
  int32_t window_cells = 20;   // W of the square window (window_radius = 0)
  float resolution = 0.5f;     // r [m]
  float t_grace = 0.3f;        // [s] without a re-ID match before SEARCH (perception's clock)
  int32_t n_grace = 2;         // and at least this many unmatched frames in a row (slow cameras)
  float t_silent = 1.0f;       // [s] without any camera frame before SEARCH (perception stalled)
  float s_min = 0.3f;          // [m/s] leader speed clamp
  float s_max = 2.0f;
  float v_stop = 0.15f;        // [m/s] below: leader treated as stopped at loss
  float sigma_theta0 = 0.3f;   // [rad] initial heading spread
  float sigma_h = 0.6f;        // [rad/sqrt(s)] heading diffusion rate
  bool stopped_enabled = true;
  float p_stop0 = 0.1f;        // initial stopped mass
  float lambda_stop = 0.2f;    // [1/s] moving -> stopped
  float lambda_go = 0.5f;      // [1/s] stopped -> moving
  BlockedMode blocked_mode = BlockedMode::DROP;
  // Occupancy: log-odds per cell, one update per scan (hit / pass-through), clamped, and decayed
  // toward 0 (unknown) where the scan does not reach (lidar blind sectors keep walls for a while).
  float occ_l_hit = 0.85f;     // log-odds added to a cell a beam ends in (p = 0.7)
  float occ_l_miss = -0.4f;    // log-odds added to a cell a beam passes through
  float occ_l_min = -2.0f;     // clamps
  float occ_l_max = 3.5f;
  float occ_l_occ = 0.5f;      // occupied above this
  float occ_l_free = -0.2f;    // free below this (unknown in between: treated as free)
  // Per scan, cells the scan does not reach (1 = keep forever). 0.995 at 15 Hz: an unseen wall
  // stays occupied for ~25 s (0.98 forgot walls behind the robot in ~6 s).
  float occ_decay = 0.995f;
  // [m] free space along a beam without a return (inf / >= range_max). 0: none, such a beam carries
  // no information. The robot's /perception/scan is built from obstacle points: inf there means
  // "nothing reported" (blind sector behind, gaps between wall pieces), not "free to range_max".
  float occ_free_inf = 0.0f;
  // [m] the leader is no wall: while tracking, scan returns within this distance of the leader
  // are not hits, and at the loss the occupancy within it of the last-seen point is cleared (the
  // scan is built from every lidar cluster, the leader's included; otherwise the seed lands in the
  // leader's own footprint, where its mass is stuck and the camera never sees it).
  float leader_clear = 0.6f;
  int32_t occ_ray_stride = 1;  // every beam marks its hit; free space is traced every k-th beam
  float cam_fov = 1.52f;       // [rad] D455 horizontal FOV
  float cam_range = 6.0f;      // [m] re-ID range
  float cam_yaw = 0.0f;        // [rad] camera mount yaw in base_link
  float p_d[kPdBins] = {0.6f, 0.6f, 0.6f, 0.6f, 0.6f, 0.6f, 0.6f, 0.6f, 0.6f, 0.6f};
  float t_margin = 0.5f;       // [s] intercept slack
  float v_full = 0.5f;         // [m/s] full-vision sector speed (MPC speed_limit[0])
  float v_part = 0.2f;         // [m/s] partial-vision sector speed (MPC speed_limit[1])
  float omega_max = 0.5f;      // [rad/s] turn rate (MPC speed_limit[3])
  float sector_full = 1.4f;    // [rad] MPC full-vision sector edge
  float sector_part = 2.3f;    // [rad] MPC partial-vision sector edge
  int32_t inflate_cells = 0;   // planner obstacle inflation
  // Planner clearance. The follower MPC keeps ~0.9 m from every lidar piece (velocity unknown: its
  // margin grows by 0.5 m), so it cannot drive close to walls: gaps below ~1.8 m and doors are
  // impassable for it. Entering a cell with clearance d < clearance costs
  // wall_cost * (1 - d / clearance) more [m], and string pulling keeps the clearance of the grid
  // path (up to clearance) instead of cutting corners.
  float wall_cost = 4.0f;
  float clearance = 1.0f;      // [m]
  float path_spacing = 0.1f;   // [m] output path resampling
  float tail_cut = 1e-6f;      // belief below this is set to 0 (skips empty cells; 0 = exact)
  float standoff = 1.0f;       // [m] SEARCH path stops this far before the intercept (look)
  float t_max = 20.0f;         // [s] give up after this long in SEARCH
  float p_min = 0.01f;         // give up when the largest cell mass is below this
  float p_out_max = 0.5f;      // give up when out_of_window exceeds this
  float giveup_reach = 0.3f;   // [m] at the last-seen point: rotate in place

  // Forecast: the belief predicted (no observations) on a coarse grid at t0 + k forecast_dt,
  // k = 0..forecast_steps; a new one every forecast_period ticks, spread over those ticks.
  float forecast_dt = 1.0f;       // [s]
  int32_t forecast_steps = 8;     // horizon H (8 s at the defaults)
  int32_t forecast_period = 8;    // [ticks]
  int32_t coverage_coarse = 2;    // coarse cell = this many fine cells across (1 m at r = 0.5)
  // Coverage optimiser: around the shortest path to the earliest reachable forecast peak, search
  // paths and camera headings for the highest probability of detecting the leader over the
  // horizon, J = P_det - time_weight * T.
  bool coverage_enabled = true;   // false: shortest path to the intercept, facing it (baseline)
  int32_t n_goals = 3;            // alternative goals: forecast maxima besides the intercept
  int32_t opt_iters = 12;         // local-search evaluations per tick (it continues next tick)
  float offset_step = 0.5f;       // [m] lateral waypoint offsets tried: +-1 and +-2 steps
  float time_weight = 0.01f;      // [1/s] cost of time to the goal, in detection probability
  // Hysteresis: a new plan replaces the current one only when its J is higher by
  // switch_margin + switch_rel * |J_current|, and not within switch_hold s of the last switch
  // (unless the current plan cannot be driven any more).
  float switch_margin = 0.02f;
  float switch_rel = 0.25f;
  float switch_hold = 2.0f;       // [s]
};

// Checks ranges and consistency. Writes a reason to *err when false.
bool validate(const Params& p, std::string* err);
// Reads a YAML file: either flat keys or nested `<node>: ros__parameters:`. Missing keys keep
// their defaults. Init-time only (allocates).
bool load_params(const std::string& yaml_path, Params* out, std::string* err);

}  // namespace leader_search
