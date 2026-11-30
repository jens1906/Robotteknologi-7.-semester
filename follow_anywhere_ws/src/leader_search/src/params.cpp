#include "leader_search/params.hpp"

#include <yaml-cpp/yaml.h>

#include <cmath>

#include "leader_search/grid.hpp"

namespace leader_search {

bool validate(const Params& p, std::string* err) {
  auto fail = [&](const char* why) {
    if (err) *err = why;
    return false;
  };
  if (!(p.rate_hz > 0.0f)) return fail("rate_hz must be > 0");
  if (p.window_cells < 4 || p.window_cells > 512) return fail("window_cells must be in [4, 512]");
  if (p.window_radius < 0.0f || 2.0f * std::ceil(p.window_radius / p.resolution) > 512.0f ||
      (p.window_radius > 0.0f && p.window_radius < 2.0f * p.resolution))
    return fail("window_radius must be 0 (square window) or in [2 r, 256 r]");
  if (!(p.resolution > 0.0f)) return fail("resolution must be > 0");
  if (!(p.s_min > 0.0f) || p.s_max < p.s_min) return fail("need 0 < s_min <= s_max");
  if (p.t_grace < 0.0f || p.t_max <= 0.0f) return fail("t_grace >= 0, t_max > 0");
  if (p.t_silent < p.t_grace) return fail("t_silent >= t_grace");
  if (p.n_grace < 1) return fail("n_grace >= 1");
  if (p.sigma_theta0 <= 0.0f || p.sigma_h < 0.0f) return fail("sigma_theta0 > 0, sigma_h >= 0");
  if (p.p_stop0 < 0.0f || p.p_stop0 > 1.0f) return fail("p_stop0 must be in [0, 1]");
  const float dt = 1.0f / p.rate_hz;
  if (p.lambda_stop < 0.0f || p.lambda_go < 0.0f || p.lambda_stop * dt > 1.0f ||
      p.lambda_go * dt > 1.0f)
    return fail("lambda_stop/lambda_go must be >= 0 and lambda*dt <= 1");
  if (!(p.cam_fov > 0.0f) || p.cam_fov > 2.0f * kPi || !(p.cam_range > 0.0f))
    return fail("cam_fov in (0, 2pi], cam_range > 0");
  for (float pd : p.p_d)
    if (pd < 0.0f || pd >= 1.0f) return fail("p_d[k] must be in [0, 1)");
  if (p.t_margin < 0.0f) return fail("t_margin >= 0");
  if (!(p.occ_l_hit > 0.0f) || !(p.occ_l_miss < 0.0f) || !(p.occ_l_min < p.occ_l_free) ||
      !(p.occ_l_free < p.occ_l_occ) || !(p.occ_l_occ < p.occ_l_max) || !(p.occ_l_occ < p.occ_l_hit) ||
      p.occ_decay < 0.0f || p.occ_decay > 1.0f || p.occ_free_inf < 0.0f || p.leader_clear < 0.0f)
    return fail("occupancy: need l_hit > 0 > l_miss, l_min < l_free < l_occ < min(l_hit, l_max), "
                "decay in [0, 1], occ_free_inf >= 0, leader_clear >= 0");
  if (p.occ_ray_stride < 1 || p.occ_ray_stride > 16) return fail("occ_ray_stride in [1, 16]");
  if (!(p.forecast_dt > 0.0f) || p.forecast_steps < 1 || p.forecast_steps > 64 ||
      p.forecast_period < 1 || p.coverage_coarse < 1 || p.coverage_coarse > 8)
    return fail("forecast_dt > 0, forecast_steps in [1, 64], forecast_period >= 1, "
                "coverage_coarse in [1, 8]");
  if (p.n_goals < 0 || p.n_goals > 8 || p.opt_iters < 0 || p.opt_iters > 512 ||
      !(p.offset_step > 0.0f) || p.time_weight < 0.0f || p.switch_margin < 0.0f ||
      p.switch_rel < 0.0f || p.switch_hold < 0.0f)
    return fail("n_goals in [0, 8], opt_iters in [0, 512], offset_step > 0, time_weight >= 0, "
                "switch_margin, switch_rel, switch_hold >= 0");
  if (!(p.v_full > 0.0f) || p.v_part < 0.0f || !(p.omega_max > 0.0f))
    return fail("v_full > 0, v_part >= 0, omega_max > 0");
  if (p.inflate_cells < 0 || !(p.path_spacing > 0.0f) || p.wall_cost < 0.0f || !(p.clearance > 0.0f) || p.standoff < 0.0f ||
      p.tail_cut < 0.0f || p.tail_cut > 1e-3f)
    return fail("inflate_cells >= 0, path_spacing > 0, wall_cost >= 0, clearance > 0, standoff >= 0, "
                "tail_cut in [0, 1e-3]");
  return true;
}

bool load_params(const std::string& yaml_path, Params* out, std::string* err) {
  try {
    YAML::Node root = YAML::LoadFile(yaml_path);
    YAML::Node n = root;
    if (root.IsMap()) {
      for (const auto& kv : root) {
        if (kv.second.IsMap() && kv.second["ros__parameters"]) {
          n = kv.second["ros__parameters"];
          break;
        }
      }
    }
    Params p = *out;
#define LS_READ(name) \
  if (n[#name]) p.name = n[#name].as<decltype(p.name)>();
    LS_READ(rate_hz) LS_READ(window_cells) LS_READ(window_radius) LS_READ(resolution)
    LS_READ(t_grace) LS_READ(n_grace) LS_READ(t_silent)
    LS_READ(s_min) LS_READ(s_max) LS_READ(v_stop) LS_READ(sigma_theta0) LS_READ(sigma_h)
    LS_READ(stopped_enabled) LS_READ(p_stop0) LS_READ(lambda_stop) LS_READ(lambda_go)
    LS_READ(occ_l_hit) LS_READ(occ_l_miss) LS_READ(occ_l_min) LS_READ(occ_l_max)
    LS_READ(occ_l_occ) LS_READ(occ_l_free) LS_READ(occ_decay) LS_READ(occ_free_inf) LS_READ(leader_clear) LS_READ(occ_ray_stride) LS_READ(cam_fov) LS_READ(cam_range) LS_READ(cam_yaw)
    LS_READ(t_margin)
    LS_READ(v_full) LS_READ(v_part) LS_READ(omega_max) LS_READ(sector_full) LS_READ(sector_part)
    LS_READ(inflate_cells) LS_READ(wall_cost) LS_READ(clearance) LS_READ(path_spacing) LS_READ(standoff)
    LS_READ(tail_cut) LS_READ(t_max) LS_READ(p_min) LS_READ(p_out_max) LS_READ(giveup_reach)
    LS_READ(forecast_dt) LS_READ(forecast_steps) LS_READ(forecast_period) LS_READ(coverage_coarse)
    LS_READ(coverage_enabled) LS_READ(n_goals) LS_READ(opt_iters) LS_READ(offset_step)
    LS_READ(time_weight) LS_READ(switch_margin) LS_READ(switch_rel) LS_READ(switch_hold)
#undef LS_READ
    if (n["blocked_mode"]) {
      const std::string m = n["blocked_mode"].as<std::string>();
      if (m == "DROP") {
        p.blocked_mode = BlockedMode::DROP;
      } else if (m == "REDIRECT") {
        p.blocked_mode = BlockedMode::REDIRECT;
      } else {
        if (err) *err = "blocked_mode must be DROP or REDIRECT";
        return false;
      }
    }
    if (n["p_d"]) {
      const YAML::Node pd = n["p_d"];
      if (!pd.IsSequence() || pd.size() != static_cast<size_t>(kPdBins)) {
        if (err) *err = "p_d must be a list of 10 values";
        return false;
      }
      for (int k = 0; k < kPdBins; ++k) p.p_d[k] = pd[k].as<float>();
    }
    if (!validate(p, err)) return false;
    *out = p;
    return true;
  } catch (const std::exception& e) {
    if (err) *err = e.what();
    return false;
  }
}

}  // namespace leader_search
