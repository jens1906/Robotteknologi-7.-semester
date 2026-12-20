// follow_leader_region: leader-following MPC (OSQP) inside the lidar's free region. Started from better_nav.
//
// Instead of one half-plane per obstacle, the lidar (lidar_region_node) publishes one convex free region: at most
// Z lines h_i(p) = a_i^T p - b_i >= 0 (/perception/free_region). The same polygon is used for every horizon step, as
// discrete-time control-barrier rows
//   h_i(p_{k+1}) >= (1 - gamma) h_i(p_k),      k = 0 .. N-1,
// with h_i shrunk by the robot's size (hard margin), so the robot may approach a line by at most a share gamma of its
// remaining distance per step and never cross it; one that starts outside is led back in. These are linear rows in
// OSQP, each with a heavy slack (linear + quadratic) so the QP is never infeasible. As better_nav's soft margin, a
// level row per step with a cheap slack asks for region_soft_extra more clearance where there is room.
// The message also carries the nearest moving obstacles (people), left out of the region: each gets the same rows
// with a line that follows its predicted position from step to step (better_nav's obstacle half-planes), and people
// a larger soft clearance. 8 region lines + 5 moving obstacles.
// The rest is better_nav's: leader distance and bearing, search path, lidar vision sectors, deadband.
// See README.md.

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <osqp.h>

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include "flip_solver.hpp"

#include "follow_anywhere_interfaces/msg/perception_free_region.hpp"
#include "follow_anywhere_interfaces/msg/perception_leader.hpp"
#include "geometry_msgs/msg/point_stamped.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "nav_msgs/msg/path.hpp"
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/u_int8.hpp"
#include "unitree_api/msg/request.hpp"

using follow_anywhere_interfaces::msg::PerceptionFreeRegion;
using follow_anywhere_interfaces::msg::PerceptionLeader;
using geometry_msgs::msg::PointStamped;
using nav_msgs::msg::Odometry;
using nav_msgs::msg::Path;
using std::chrono::duration;
using std::chrono::steady_clock;
using unitree_api::msg::Request;

using SpMat = Eigen::SparseMatrix<OSQPFloat, Eigen::ColMajor, OSQPInt>;
using Triplet = Eigen::Triplet<OSQPFloat, OSQPInt>;

OSQPCscMatrix to_csc(SpMat &M) {
  M.makeCompressed();
  OSQPCscMatrix csc{};
  csc.m = M.rows();
  csc.n = M.cols();
  csc.p = M.outerIndexPtr();
  csc.i = M.innerIndexPtr();
  csc.x = M.valuePtr();
  csc.nzmax = M.nonZeros();
  csc.nz = -1;
  return csc;
}

constexpr int API_STOP_MOVE = 1003;
constexpr int API_MOVE = 1008;

static double time_now() {
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// Lines of the region the QP has room for: Z, the lidar's regionMaxLines (more are
// dropped with a warning).
constexpr int MAX_LINES = 8;
// Moving obstacles (people) sent with the region, kept clear of along their
// predicted motion (the lidar's regionMaxMovingObstacles, at most this).
constexpr int MAX_MOVING = 5;
constexpr int SLOTS = MAX_LINES + MAX_MOVING;
constexpr int PREDICTION_HORIZON = 15;

// Variable order and exact sizes of the QP. build_qp() asserts the sizes, so
// update the counts here when adding a row, a variable or a matrix entry.
struct QpLayout {
  static constexpr int N = PREDICTION_HORIZON, L = SLOTS; // lines, then moving

  // First index of each block: x, u, m, d, r
  static constexpr int X = 0;
  static constexpr int U = X + 3 * (N + 1);
  static constexpr int VISION = U + 3 * N;     // m: cone, backwards
  static constexpr int DEAD = VISION + 2 * N;  // d: deadband slack
  // r, s: hard and soft slack, per slot (region line or moving obstacle) and step
  static constexpr int REGION = DEAD + 3 * N;
  static constexpr int SOFT = REGION + L * N;
  static constexpr int VARS = SOFT + L * N;

  // Per step: dynamics 3, speed limits 3, deadband 6, vision 5.
  // Per slot: a barrier row, a soft row, two slack bounds.
  static constexpr int ROWS = 3 + N * (17 + 4 * L);
  // Triplets. Per step: dynamics 15, speed limits 3, deadband 9, vision 10.
  // Per slot: barrier row x, y, heading at k+1 and at k, slack (7); soft row
  // x, y, heading at k+1, slack (4); slack bounds (2).
  static constexpr int A_NNZ = 3 + N * (37 + 13 * L);
  // Per step: vision 2, leader 3, search path 2, heading 1, R 3, S 3 (and 6
  // more to the step before), region slacks 2 per slot.
  static constexpr int P_NNZ = N * (14 + 2 * L) + 6 * (N - 1);

  static constexpr int x(int r, int k) { return X + 3 * k + r; }
  static constexpr int u(int r, int k) { return U + 3 * k + r; }
  static constexpr int m(int i, int k) { return VISION + 2 * k + i; }
  static constexpr int d(int r, int k) { return DEAD + 3 * k + r; }
  static constexpr int r(int i, int k) { return REGION + L * k + i; }
  static constexpr int s(int i, int k) { return SOFT + L * k + i; }
};
constexpr uint8_t SEARCH_TRACKING =
    0; // /search/mode: 0 TRACKING, 1 SEARCH, 2 GIVE_UP
constexpr double MAX_SEARCH_PATH_AGE = 0.5; // s; older: path weights 0
constexpr double MAX_ODOM_AGE = 0.5;        // s; older: no motion compensation
constexpr double MAX_TIMEOUT_PRIMAL_RESIDUAL = 1e-2; // see read_answer()

struct Command {
  double vx = 0.0;
  double vy = 0.0;
  double wz = 0.0;

  bool is_zero(double eps = 1e-6) const {
    return std::abs(vx) < eps && std::abs(vy) < eps && std::abs(wz) < eps;
  }

  bool is_valid(double eps = 1e-6) const {
    return !is_zero(eps) && std::isfinite(vx) && std::isfinite(vy) &&
           std::isfinite(wz);
  }
};

struct Leader {
  bool has_leader = false;
  Eigen::Vector2d pos =
      Eigen::Vector2d::Zero(); // position in Cartesian coordinates (x, y)
  Eigen::Vector2d vel =
      Eigen::Vector2d::Zero(); // velocity in Cartesian coordinates (vx, vy)
  double vel_std = 0.0;        // standard deviation of the leader's velocity
  double pos_std = 0.0;        // standard deviation of the leader's position
};

// The free region: lines a_i^T p - b_i >= 0 in base_link at the image time, and
// the odom pose of that base_link.
struct Region {
  bool valid = false;
  int size = 0;
  std::array<Eigen::Vector2d, MAX_LINES> normal;
  std::array<double, MAX_LINES> offset{};
  Eigen::Vector3d pose = Eigen::Vector3d::Zero(); // x, y, yaw in odom
  // Moving obstacles: nearest point, ground velocity, 1-sigma uncertainties.
  int moving = 0;
  std::array<Eigen::Vector2d, MAX_MOVING> moving_pos;
  std::array<Eigen::Vector2d, MAX_MOVING> moving_vel;
  std::array<double, MAX_MOVING> moving_pos_std{};
  std::array<double, MAX_MOVING> moving_vel_std{};
  std::array<bool, MAX_MOVING> moving_person{};
  // Scratch: the lines and moving obstacles in the current body frame
  // (build_qp).
  std::array<Eigen::Vector2d, MAX_LINES> body_normal;
  std::array<double, MAX_LINES> body_offset{};
  std::array<Eigen::Vector2d, MAX_MOVING> body_moving_pos;
  std::array<Eigen::Vector2d, MAX_MOVING> body_moving_vel;
};

// Search path from leader_search (/search/path, odom frame), kept in odom; it
// is moved into the current body frame on every solve with the latest odometry.
struct SearchRef {
  uint8_t mode = SEARCH_TRACKING;
  std::vector<Eigen::Vector3d> odom; // x, y, yaw
  rclcpp::Time stamp;
  bool has_target = false;
  Eigen::Vector2d target = Eigen::Vector2d::Zero(); // predicted leader, odom
  bool has_odom = false;
  Eigen::Vector3d robot = Eigen::Vector3d::Zero(); // robot pose in odom
  std::vector<Eigen::Vector3d> body; // scratch: path in the body frame
  Eigen::Vector2d target_body =
      Eigen::Vector2d::Zero(); // scratch: target in the body frame
  std::vector<double> arc;     // scratch: arc length along body
};

class LeaderFollower : public rclcpp::Node {
private:
  Leader leader;

  bool last_path_valid = false;
  Eigen::Matrix<double, 3, PREDICTION_HORIZON> last_path;

  Region region;
  rclcpp::Time region_stamp;
  SearchRef search_ref;
  double odom_arrival = -1.0; // steady clock, s
  // Heading weight while tracking the search path: the camera has to turn
  // towards the predicted leader, which Q(1) (tuned for following) does too
  // weakly.
  double search_heading_weight = 2.0;
  // [m] the search path reference runs this far ahead of the robot (see
  // better_nav).
  double search_lead = 0.8;
  // [m] body of the Go2, a rectangle centred on base_link. Against a line with
  // normal a it reaches (length/2)|a.e(theta)| + (width/2)|a.e_perp(theta)|
  // (its support), which the rows use exactly, with the heading linearised.
  // region_clearance is kept between body and line (hard margin).
  double robot_length = 0.70;
  double robot_width = 0.31;
  double region_clearance = 0.05; // as better_nav's hard_clearance
  // [m] preferred clearance beyond the hard margin (as better_nav's soft
  // margin, 0.1 m beyond its hard one), and the cost of giving it up (plain
  // level rows, not barrier rows).
  double region_soft_extra = 0.10;
  double region_soft_quadratic = 20.0;
  double region_soft_linear = 5.0;
  // Moving obstacles: people keep this much more clearance where there is
  // room; a standing person may start this fast, so their margin grows along
  // the horizon (at most max_moving_margin), as in better_nav.
  double person_soft_extra = 0.3;
  double person_start_speed = 0.5;
  double max_moving_margin = 0.5;
  // Discrete control barrier: h(p_{k+1}) >= (1 - gamma) h(p_k), 0 < gamma <= 1.
  // 1: only stay inside; smaller: slow down earlier when approaching a line.
  // Per step (1/15 s): the robot may close in on a line at gamma * h / dt, so
  // 0.1 allows 0.45 m/s at 0.3 m from it (0.3 allowed 1.35 m/s: braked late).
  double cbf_gamma = 0.1;
  // Slack cost per line and step (exact penalty: large linear part).
  double region_slack_quadratic = 1000.0;
  double region_slack_linear = 1000.0;
  // Move the region from the image's pose to the current one with odometry.
  bool compensate_region_motion = true;

  rclcpp::Time leader_stamp;

  // The robot does not move for commands below the deadband (vx, vy, wz; fitted
  // to the robot, see 2dSim/USAGE.txt). The weights are the cost per m/s or
  // rad/s of staying under it; 0 switches it off.
  std::vector<double> deadband = {0.04, 0.06, 0.04};
  std::vector<double> deadband_weight = {0.2, 0.3, 0.04};

  Command cmd;

  bool moving = false;

  // [s] an older region: stand still, there is no picture of the surroundings
  // to plan in.
  double max_region_age = 0.5;

  double dt; // model step; the lidar period is close to it (15 Hz)
  double last_tick = 0.0;
  rclcpp::TimerBase::SharedPtr timer; // backup, when no region arrives
  rclcpp::TimerBase::SharedPtr answer_timer; // runs only while a QP is out
  rclcpp::Publisher<Request>::SharedPtr pub;
  rclcpp::Subscription<PerceptionLeader>::SharedPtr leader_sub;
  rclcpp::Subscription<PerceptionFreeRegion>::SharedPtr region_sub;
  rclcpp::Subscription<Path>::SharedPtr search_path_sub;
  rclcpp::Subscription<std_msgs::msg::UInt8>::SharedPtr search_mode_sub;
  rclcpp::Subscription<PointStamped>::SharedPtr search_target_sub;
  rclcpp::Subscription<Odometry>::SharedPtr odom_sub;

  std::vector<Triplet> A_c, P_c;
  std::vector<OSQPFloat> l, u, q;

  FlipSolver qp; // solver thread; this node is the feeder

public:
  LeaderFollower() : Node("region_follower") {
    pub = create_publisher<Request>("/api/sport/request", 10);
    leader_sub = create_subscription<PerceptionLeader>(
        "/perception/leader", 10,
        [this](const PerceptionLeader::SharedPtr msg) {
          this->leader_callback(msg);
        });
    region_sub = create_subscription<PerceptionFreeRegion>(
        "/perception/free_region", 10,
        [this](const PerceptionFreeRegion::SharedPtr msg) {
          this->region_callback(msg);
        });
    search_path_sub = create_subscription<Path>(
        "/search/path", 10, [this](const Path::SharedPtr msg) {
          search_ref.odom.clear();
          for (const auto &ps : msg->poses) {
            const auto &o = ps.pose.orientation;
            search_ref.odom.emplace_back(
                ps.pose.position.x, ps.pose.position.y,
                std::atan2(2.0 * (o.w * o.z + o.x * o.y),
                           1.0 - 2.0 * (o.y * o.y + o.z * o.z)));
          }
          search_ref.stamp = msg->header.stamp;
        });
    search_mode_sub = create_subscription<std_msgs::msg::UInt8>(
        "/search/mode", 10, [this](const std_msgs::msg::UInt8::SharedPtr msg) {
          search_ref.mode = msg->data;
          if (msg->data == SEARCH_TRACKING)
            search_ref.has_target = false;
        });
    search_target_sub = create_subscription<PointStamped>(
        "/search/target", 10, [this](const PointStamped::SharedPtr msg) {
          search_ref.target = Eigen::Vector2d(msg->point.x, msg->point.y);
          search_ref.has_target = true;
        });
    odom_sub = create_subscription<Odometry>(
        "/utlidar/robot_odom", rclcpp::SensorDataQoS(),
        [this](const Odometry::SharedPtr msg) {
          const auto &o = msg->pose.pose.orientation;
          search_ref.robot = Eigen::Vector3d(
              msg->pose.pose.position.x, msg->pose.pose.position.y,
              std::atan2(2.0 * (o.w * o.z + o.x * o.y),
                         1.0 - 2.0 * (o.y * o.y + o.z * o.z)));
          search_ref.has_odom = true;
          odom_arrival = time_now();
        });
    search_ref.odom.reserve(1024);
    search_ref.body.reserve(1024);
    search_ref.arc.reserve(1024);
    search_heading_weight =
        declare_parameter("search_heading_weight", search_heading_weight);
    search_lead = declare_parameter("search_lead", search_lead);
    robot_length = declare_parameter("robot_length", robot_length);
    robot_width = declare_parameter("robot_width", robot_width);
    region_clearance = declare_parameter("region_clearance", region_clearance);
    cbf_gamma = std::clamp(declare_parameter("cbf_gamma", cbf_gamma), 1e-3, 1.0);
    region_slack_quadratic =
        declare_parameter("region_slack_quadratic", region_slack_quadratic);
    region_slack_linear =
        declare_parameter("region_slack_linear", region_slack_linear);
    region_soft_extra =
        std::max(0.0, declare_parameter("region_soft_extra", region_soft_extra));
    region_soft_quadratic =
        declare_parameter("region_soft_quadratic", region_soft_quadratic);
    region_soft_linear =
        declare_parameter("region_soft_linear", region_soft_linear);
    person_soft_extra = declare_parameter("person_soft_extra", person_soft_extra);
    person_start_speed =
        declare_parameter("person_start_speed", person_start_speed);
    max_moving_margin = declare_parameter("max_moving_margin", max_moving_margin);
    compensate_region_motion =
        declare_parameter("compensate_region_motion", compensate_region_motion);
    max_region_age = declare_parameter("max_region_age", max_region_age);
    const double rate = declare_parameter("rate", 15.0);
    dt = 1.0 / rate;
    deadband = declare_parameter("deadband", deadband);
    deadband_weight = declare_parameter("deadband_weight", deadband_weight);
    if (deadband.size() != 3 || deadband_weight.size() != 3)
      throw std::invalid_argument("deadband, deadband_weight: need vx, vy, wz");
    timer = create_wall_timer(duration<double>(1.5 * dt),
                              [this]() { this->tick(); });
    answer_timer = create_wall_timer(std::chrono::milliseconds(1),
                                     [this]() { this->take_answer(); });
    answer_timer->cancel();

    RCLCPP_INFO(get_logger(),
                "QP: %d variables, %d constraints (%d region lines + %d moving, body "
                "%.2f x %.2f m, clearance %.2f + %.2f m, gamma %.2f)",
                QpLayout::VARS, QpLayout::ROWS, MAX_LINES, MAX_MOVING, robot_length,
                robot_width, region_clearance, region_soft_extra, cbf_gamma);
    A_c.reserve(QpLayout::A_NNZ);
    P_c.reserve(QpLayout::P_NNZ);
    l.reserve(QpLayout::ROWS);
    u.reserve(QpLayout::ROWS);
    q.reserve(QpLayout::VARS);
  }

  void leader_callback(const PerceptionLeader::SharedPtr msg) {
    Eigen::Vector2d p(msg->closest_point.x, msg->closest_point.y);
    if (msg->status != PerceptionLeader::VISIBLE || !std::isfinite(p.x()) ||
        !std::isfinite(p.y())) {
      leader.has_leader = false;
      // While searching the warm start stays valid: it sets the sector speed
      // limits.
      if (msg->lost_duration > 1.0 && search_ref.mode == SEARCH_TRACKING) {
        last_path_valid = false;
      }
      return;
    }
    leader.pos = p;
    leader_stamp = msg->header.stamp;
    leader.vel = Eigen::Vector2d(msg->velocity.x, msg->velocity.y);
    leader.vel_std = msg->velocity_uncertainty;
    leader.pos_std = msg->position_uncertainty;
    if (leader.vel.norm() < leader.vel_std * 2.0) {
      leader.vel = Eigen::Vector2d::Zero();
    }
    leader.has_leader = true;
  }

  void region_callback(const PerceptionFreeRegion::SharedPtr msg) {
    region.valid = msg->valid;
    region.size = 0;
    for (const auto &line : msg->half_planes) {
      const Eigen::Vector2d a(line.normal.x, line.normal.y);
      const double length = a.norm();
      if (!std::isfinite(length) || length < 1e-6 ||
          !std::isfinite(line.offset))
        continue;
      if (region.size == MAX_LINES) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                             "Region has %zu lines, the QP takes %d: the "
                             "rest is dropped (lower regionMaxLines).",
                             msg->half_planes.size(), MAX_LINES);
        break;
      }
      region.normal[region.size] = a / length;
      region.offset[region.size] = line.offset / length;
      ++region.size;
    }
    region.moving = 0;
    for (const auto &obstacle : msg->moving_obstacles) {
      const Eigen::Vector2d pos(obstacle.closest_point.x, obstacle.closest_point.y);
      Eigen::Vector2d vel(obstacle.velocity.x, obstacle.velocity.y);
      if (!pos.allFinite())
        continue;
      if (region.moving == MAX_MOVING)
        break; // nearest first
      // As better_nav: a velocity below 2 sigma is not significant.
      if (!vel.allFinite() || vel.norm() < 2.0 * obstacle.velocity_uncertainty)
        vel.setZero();
      const int j = region.moving++;
      region.moving_pos[j] = pos;
      region.moving_vel[j] = vel;
      region.moving_pos_std[j] =
          std::isfinite(obstacle.position_uncertainty) ? obstacle.position_uncertainty : 0.1;
      region.moving_vel_std[j] =
          std::isfinite(obstacle.velocity_uncertainty) ? obstacle.velocity_uncertainty : 1.0;
      region.moving_person[j] = obstacle.is_person;
    }
    region.pose = Eigen::Vector3d(msg->odom_x, msg->odom_y, msg->odom_yaw);
    region_stamp = msg->header.stamp;

    // New lidar data: solve now. Not for the second of two messages in a row.
    if (time_now() - last_tick >= 0.5 * dt) {
      timer->reset();
      tick();
    }
  }

  // Feeder: builds the next QP and flips it to the solver thread. If that one
  // is still solving, the QP waits in the back buffer and take_answer() flips.
  // Runs on every region message, and on the timer when none arrive.
  void tick() {
    last_tick = time_now();
    take_answer(); // newest nominal for the build

    if (!region_fresh()) {
      RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 2000,
          "No fresh free region (%.2f s old%s), standing still.",
          region_stamp.nanoseconds() == 0 ? INFINITY
                                          : message_age(region_stamp),
          region.valid ? "" : ", invalid");
      cmd = Command();
      send_command();
      return;
    }

    if (!build_qp()) {
      RCLCPP_WARN(get_logger(), "OSQP setup or update failed.");
      last_path_valid = false;
      cmd = Command();
      send_command();
      return;
    }
    if (!qp.flip())
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                           "Solver is still busy, the next QP waits.");
    answer_timer->reset();
  }

  // Collects a finished solve, flips in the waiting QP if there is one, and
  // sends the command.
  void take_answer() {
    const OSQPSolver *solver = qp.collect();
    if (!solver) {
      if (!qp.busy())
        answer_timer->cancel();
      return;
    }
    read_answer(*solver);
    if (!region_fresh()) // went stale while solving
      cmd = Command();
    if (!qp.flip())
      answer_timer->cancel();
    send_command();
  }

  void read_answer(const OSQPSolver &solver) {
    cmd = Command();
    const OSQPInt status = solver.info->status_val;
    if (status == OSQP_SOLVED_INACCURATE)
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                           "OSQP: solved inaccurate");
    // A solve stopped by the time limit with a small primal residual (the rows
    // hold to 1 cm) is used too: near a tight gap the dual converges slowly
    // and dropping the answer would leave the robot without a command.
    const bool timed_out_but_feasible =
        status == OSQP_TIME_LIMIT_REACHED &&
        solver.info->prim_res <= MAX_TIMEOUT_PRIMAL_RESIDUAL;
    if (timed_out_but_feasible)
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                           "OSQP: time limit, used (%d iterations, primal "
                           "residual %.2g, dual residual %.2g)",
                           static_cast<int>(solver.info->iter),
                           solver.info->prim_res, solver.info->dual_res);
    if (status == OSQP_SOLVED || status == OSQP_SOLVED_INACCURATE ||
        timed_out_but_feasible) {
      const OSQPFloat *z = solver.solution->x + QpLayout::U;
      for (int k = 0; k < PREDICTION_HORIZON; ++k)
        for (int r = 0; r < 3; ++r)
          last_path(r, k) = z[3 * k + r];
      last_path_valid = true;
      cmd.vx = z[0];
      cmd.vy = z[1];
      cmd.wz = z[2];
    } else {
      RCLCPP_WARN(get_logger(), "OSQP: %s (%d iterations, %.1f ms, primal "
                  "residual %.2g, dual residual %.2g)",
                  solver.info->status, static_cast<int>(solver.info->iter),
                  1e3 * solver.info->run_time, solver.info->prim_res,
                  solver.info->dual_res);
      last_path_valid = false;
    }
  }

  void send_command() {
    if (cmd.is_valid()) {
      char buf[128];
      std::snprintf(buf, sizeof(buf), "{\"x\": %.4f, \"y\": %.4f, \"z\": %.4f}",
                    cmd.vx, cmd.vy, cmd.wz);
      send(API_MOVE, buf);
      moving = true;
    } else if (moving) {
      stop();
    }
  }

  void send(int api_id, const std::string &parameter = "") {
    Request msg;
    msg.header.identity.id =
        std::chrono::duration_cast<std::chrono::microseconds>(
            steady_clock::now().time_since_epoch())
            .count();
    msg.header.identity.api_id = api_id;
    msg.parameter = parameter;
    pub->publish(msg);
  }

  void stop() {
    send(API_STOP_MOVE);
    moving = false;
  }

  bool region_fresh() {
    return region.valid && region_stamp.nanoseconds() != 0 &&
           message_age(region_stamp) <= max_region_age + dt;
  }

  // Seconds from the perception image to when the command takes effect (one
  // control step later). Unset stamps are treated as fresh.
  double message_age(const rclcpp::Time &stamp) {
    if (stamp.nanoseconds() == 0)
      return dt;
    return std::max(0.0, (now() - stamp).seconds()) + dt;
  }

  // The region's lines in the current body frame. With fresh odometry the
  // robot's motion since the image is taken out:
  //   a_now = R(yaw_img - yaw_now) a,  b_now = b - a^T R(yaw_img)^T (t_now - t_img).
  void prepare_region() {
    const bool compensate = compensate_region_motion && search_ref.has_odom &&
                            odom_arrival >= 0.0 &&
                            time_now() - odom_arrival <= MAX_ODOM_AGE;
    const Eigen::Vector3d &img = region.pose;
    const Eigen::Vector3d &now_pose = search_ref.robot;
    const Eigen::Rotation2Dd turn(compensate ? img(2) - now_pose(2) : 0.0);
    const Eigen::Vector2d shift =
        compensate ? Eigen::Rotation2Dd(-img(2)) *
                         (now_pose.head<2>() - img.head<2>())
                   : Eigen::Vector2d::Zero();
    for (int i = 0; i < region.size; ++i) {
      region.body_normal[i] = turn * region.normal[i];
      region.body_offset[i] = region.offset[i] - region.normal[i].dot(shift);
    }
    // Points: p_now = R(yaw_img - yaw_now) p_img + R(-yaw_now) (t_img - t_now).
    const Eigen::Vector2d move =
        compensate ? Eigen::Rotation2Dd(-now_pose(2)) *
                         (img.head<2>() - now_pose.head<2>())
                   : Eigen::Vector2d::Zero();
    for (int j = 0; j < region.moving; ++j) {
      region.body_moving_pos[j] = turn * region.moving_pos[j] + move;
      region.body_moving_vel[j] = turn * region.moving_vel[j];
    }
  }

  // Moves the search path into the current body frame (x0 = 0) with the latest
  // odometry. False when there is no usable path: then the path weights are 0,
  // as without a leader.
  bool prepare_search_ref() {
    SearchRef &s = search_ref;
    if (s.mode == SEARCH_TRACKING || s.odom.empty() || !s.has_odom ||
        s.stamp.nanoseconds() == 0 ||
        (now() - s.stamp).seconds() > MAX_SEARCH_PATH_AGE)
      return false;
    const double c = std::cos(s.robot(2)), sn = std::sin(s.robot(2));
    auto to_body = [&](double x, double y) {
      const double dx = x - s.robot(0), dy = y - s.robot(1);
      return Eigen::Vector2d(c * dx + sn * dy, -sn * dx + c * dy);
    };
    s.body.clear();
    s.arc.clear();
    for (const Eigen::Vector3d &q : s.odom) {
      const Eigen::Vector2d b = to_body(q(0), q(1));
      s.arc.push_back(
          s.body.empty() ? 0.0
                         : s.arc.back() + (b - s.body.back().head<2>()).norm());
      s.body.emplace_back(b(0), b(1), q(2) - s.robot(2));
    }
    if (s.has_target)
      s.target_body = to_body(s.target(0), s.target(1));
    else
      s.target_body = s.body.back().head<2>();
    return true;
  }

  // Reference r_k and yaw psi_k at arc length `at` along the body-frame search
  // path, clamped at its end.
  Eigen::Vector3d sample_search_ref(double at) const {
    const SearchRef &s = search_ref;
    const size_t n = s.body.size();
    if (n == 1 || at >= s.arc.back())
      return s.body.back();
    size_t i = 1;
    while (i < n - 1 && s.arc[i] < at)
      ++i;
    const double seg = s.arc[i] - s.arc[i - 1];
    const double f = seg > 1e-9 ? (at - s.arc[i - 1]) / seg : 0.0;
    Eigen::Vector3d r = s.body[i - 1] + f * (s.body[i] - s.body[i - 1]);
    r(2) = s.body[i - 1](2) +
           f * std::remainder(s.body[i](2) - s.body[i - 1](2), 2.0 * M_PI);
    return r;
  }

  Eigen::Matrix<double, 3, 3> B(double theta) {
    Eigen::Matrix<double, 3, 3> B;
    const double cos_t = std::cos(theta);
    const double sin_t = std::sin(theta);
    B << cos_t, -sin_t, 0.0, sin_t, cos_t, 0.0, 0.0, 0.0, 1.0;
    return B;
  }

  // Builds the QP from the latest messages into the back buffer.
  bool build_qp() {
    const double dt = this->dt;
    // While a solve is still out, last_path is one step older than usual: the
    // command before this QP is then its second input, not its first.
    const int lag = qp.busy() ? 1 : 0;

    constexpr int n_vars = QpLayout::VARS;
    constexpr auto xi = QpLayout::x;
    constexpr auto ui = QpLayout::u;
    constexpr auto mi = QpLayout::m;
    constexpr auto di = QpLayout::d;
    constexpr auto ri = QpLayout::r;
    constexpr auto si = QpLayout::s;

    A_c.clear();
    l.clear();
    u.clear();
    P_c.clear();
    q.assign(n_vars, 0.0);

    auto add_row = [&](OSQPFloat lo, OSQPFloat hi) {
      l.push_back(lo);
      u.push_back(hi);
      return static_cast<OSQPInt>(l.size() - 1);
    };

    const Eigen::Vector2d Q = Eigen::Vector2d(8.0, 1.5);
    const Eigen::Vector3d R = Eigen::Vector3d(25.0, 30.0, 1.0);
    const Eigen::Vector3d S = Eigen::Vector3d(50.0, 80.0, 0.5);

    Eigen::Vector3d u_prev = Eigen::Vector3d::Zero();
    if (last_path_valid)
      u_prev = last_path.col(lag);

    const Eigen::Vector3d x0 = Eigen::Vector3d::Zero();
    Eigen::Vector2d p = Eigen::Vector2d::Zero();
    double t = 0.0;

    const double leader_margin = 1.5;
    const double min_sector_speed = 0.1; // below this the nominal has no direction

    const double phi = 1.4; // full-vision half-angle (~80°)
    const double sphi = std::sin(phi), cphi = std::cos(phi);
    const double w_cone_q = 30.0, w_cone_l = 6.0;  // outside full-vision cone
    const double w_back_q = 80.0, w_back_l = 16.0; // moving backwards

    const bool use_leader = leader.has_leader;
    const double leader_age = use_leader ? message_age(leader_stamp) : 0.0;
    // SEARCH / GIVE_UP: track /search/path instead (a valid track wins in the
    // same tick).
    const bool use_search = !use_leader && prepare_search_ref();

    prepare_region(); // fresh, tick() checks
    const int num_lines = region.size;
    const double moving_age = message_age(region_stamp);
    const double keep = 1.0 - cbf_gamma;
    const double half_length = robot_length / 2.0;
    const double half_width = robot_width / 2.0;
    // Support of the body against a line with normal a at heading theta, and
    // its derivative: s = hl |a.e| + hw |a.e_perp|, with e' = e_perp and
    // e_perp' = -e.
    auto support = [&](const Eigen::Vector2d &a, double theta, double &slope) {
      const Eigen::Vector2d e(std::cos(theta), std::sin(theta));
      const Eigen::Vector2d e_perp(-e.y(), e.x());
      const double along = a.dot(e), across = a.dot(e_perp);
      const double sign_along = along < 0.0 ? -1.0 : 1.0;
      const double sign_across = across < 0.0 ? -1.0 : 1.0;
      slope = half_length * sign_along * across - half_width * sign_across * along;
      return half_length * std::abs(along) + half_width * std::abs(across);
    };

    std::array<double, 6> leader_arr = {leader.pos.x(), leader.pos.y(),
                                        leader.vel.x(), leader.vel.y(),
                                        leader.pos_std, leader.vel_std};
    leader_arr[0] += leader_arr[2] * leader_age;
    leader_arr[1] += leader_arr[3] * leader_age;
    std::array<double, 4> speed_limit = {
        1.5, 0.5, 0.0,
        1.0}; // full_vision, partial_vision, poor_vision, heading_limit
    const double v_ref =
        speed_limit[0]; // search path sampled at v_ref*dt*(k+1)

    for (int r = 0; r < 3; ++r) {
      A_c.emplace_back(add_row(x0[r], x0[r]), xi(r, 0), 1.0);
    }

    for (int k = 0; k < PREDICTION_HORIZON; ++k) {
      Eigen::Matrix<double, 3, 3> Bm = B(t);
      for (int r = 0; r < 3; ++r) {
        int row_idx = add_row(0.0, 0.0);
        A_c.emplace_back(row_idx, xi(r, k + 1), 1.0); // 0.0 <= x_{k+1} <= 0.0
        A_c.emplace_back(row_idx, xi(r, k),
                         -1.0); // 0.0 <= x_{k+1} - x_k <= 0.0
        for (int c = 0; c < 3; ++c) {
          A_c.emplace_back(
              row_idx, ui(c, k),
              -dt * Bm(r, c)); // 0.0 <= x_{k+1} - x_k - dt*B*u_k <= 0.0
        }
      }

      A_c.emplace_back(add_row(-speed_limit[3], speed_limit[3]), ui(2, k),
                       1.0); // wz limit
      const double t_before = t; // nominal heading at k
      const Eigen::Vector2d p_before = p; // nominal position at k
      Eigen::Vector3d u_nom = Eigen::Vector3d::Zero();
      if (last_path_valid) {
        int idx = std::min(k + 1 + lag, PREDICTION_HORIZON - 1);
        u_nom = last_path.col(idx);
        double cos_t = std::cos(t);
        double sin_t = std::sin(t);
        p(0) += last_path(0, idx) * dt * cos_t - last_path(1, idx) * dt * sin_t;
        p(1) += last_path(0, idx) * dt * sin_t + last_path(1, idx) * dt * cos_t;
        t += last_path(2, idx) * dt;
        double abs_dir =
            std::abs(std::atan2(last_path(1, idx), last_path(0, idx)));
        if (std::hypot(last_path(0, idx), last_path(1, idx)) < min_sector_speed)
          abs_dir = 0.0;     // standing still: solver noise has no direction
        if (abs_dir < 1.4) { // +/- 80 degrees full vision
          A_c.emplace_back(add_row(-speed_limit[2], speed_limit[0]), ui(0, k),
                           1.0); // vx limit
          A_c.emplace_back(add_row(-speed_limit[1], speed_limit[1]), ui(1, k),
                           1.0); // vy limit
        } else if (abs_dir <
                   2.3) { // +/- 130 degrees partial vision 100%-60% vision
          A_c.emplace_back(add_row(-speed_limit[2], speed_limit[1]), ui(0, k),
                           1.0); // vx limit
          A_c.emplace_back(add_row(-speed_limit[1], speed_limit[1]), ui(1, k),
                           1.0); // vy limit
        } else {                 // walking backwards
          A_c.emplace_back(add_row(-speed_limit[2], speed_limit[2]), ui(0, k),
                           1.0); // vx limit
          A_c.emplace_back(add_row(-speed_limit[2], speed_limit[2]), ui(1, k),
                           1.0); // vy limit
        }
      } else {
        A_c.emplace_back(add_row(-speed_limit[2], speed_limit[1]), ui(0, k),
                         1.0); // vx limit
        A_c.emplace_back(add_row(-speed_limit[1], speed_limit[1]), ui(1, k),
                         1.0); // vy limit
      }
      // Deadband: d >= deadband - |u|, d >= 0, with |u| = side * u and the side
      // taken from the nominal. The linear cost lifts a command that is nearly
      // large enough over the deadband; a smaller one stays under it.
      for (int r = 0; r < 3; ++r) {
        const bool active = std::abs(u_nom(r)) > 1e-3;
        const double side = u_nom(r) < 0.0 ? -1.0 : 1.0;
        const int row = add_row(active ? deadband[r] : -OSQP_INFTY, OSQP_INFTY);
        A_c.emplace_back(row, ui(r, k), active ? side : 0.0);
        A_c.emplace_back(row, di(r, k), active ? 1.0 : 0.0);
        A_c.emplace_back(add_row(0.0, OSQP_INFTY), di(r, k), 1.0);
        q[di(r, k)] += deadband_weight[r];
      }

      const int vx = ui(0, k), vy = ui(1, k);
      const int m_cone = mi(0, k), m_back = mi(1, k);

      // m_cone >= -sinφ·vx + cosφ·vy  and  m_cone >= -sinφ·vx - cosφ·vy
      // (distance of v outside the ±φ cone; outward normals of the two edges)
      int r = add_row(0.0, OSQP_INFTY);
      A_c.emplace_back(r, m_cone, 1.0);
      A_c.emplace_back(r, vx, sphi);
      A_c.emplace_back(r, vy, -cphi);

      r = add_row(0.0, OSQP_INFTY);
      A_c.emplace_back(r, m_cone, 1.0);
      A_c.emplace_back(r, vx, sphi);
      A_c.emplace_back(r, vy, cphi);

      // m_back >= -vx
      r = add_row(0.0, OSQP_INFTY);
      A_c.emplace_back(r, m_back, 1.0);
      A_c.emplace_back(r, vx, 1.0);

      // m >= 0
      A_c.emplace_back(add_row(0.0, OSQP_INFTY), m_cone, 1.0);
      A_c.emplace_back(add_row(0.0, OSQP_INFTY), m_back, 1.0);

      // cost: quadratic + linear (linear term = penalty even at small speeds)
      P_c.emplace_back(m_cone, m_cone, w_cone_q);
      P_c.emplace_back(m_back, m_back, w_back_q);
      q[m_cone] += w_cone_l;
      q[m_back] += w_back_l;

      leader_arr[0] += leader_arr[2] * dt;
      leader_arr[1] += leader_arr[3] * dt;
      leader_arr[4] += leader_arr[5] * dt;

      // Without a visible leader the leader terms are switched off (weights 0,
      // same sparsity).
      Eigen::Vector2d leader_dir = Eigen::Vector2d::UnitX();
      const double Qd = use_leader ? Q(0) : 0.0;
      const double Qh =
          use_leader ? Q(1) : (use_search ? search_heading_weight : 0.0);
      double leader_cost = 0.0, leader_heading = 0.0;
      // SEARCH / GIVE_UP: 2-D tracking of the search path, P += Qp*I and
      // q -= Qp*r_k with r_k at arc length search_lead + v_ref*dt*(k+1), Qp = Q(0).
      double Qp = 0.0;
      Eigen::Vector2d r_xy = Eigen::Vector2d::Zero();
      if (use_search) {
        const Eigen::Vector3d r_k =
            sample_search_ref(search_lead + v_ref * dt * (k + 1));
        Qp = Q(0);
        r_xy = r_k.head<2>();
        leader_heading = t + std::remainder(r_k(2) - t, 2.0 * M_PI);
      }
      if (use_leader) {
        Eigen::Vector2d leader_pos(leader_arr[0], leader_arr[1]);
        Eigen::Vector2d leader_rel_pos = leader_pos - p;
        const double leader_dist = leader_rel_pos.norm();
        if (leader_dist > 1e-6)
          leader_dir = leader_rel_pos / leader_dist;
        leader_pos -= leader_dir * leader_arr[4];
        leader_cost = leader_dir.dot(leader_pos) - leader_margin;
        leader_heading = std::atan2(leader_dir(1), leader_dir(0));
        double leader_heading_err =
            std::remainder(leader_heading - t, 2.0 * M_PI);
        leader_heading = t + leader_heading_err;
      }

      int px = xi(0, k + 1), py = xi(1, k + 1);
      q[px] += -Qd * leader_dir(0) * leader_cost;
      q[py] += -Qd * leader_dir(1) * leader_cost;
      q[xi(2, k + 1)] += -Qh * leader_heading;
      q[px] += -Qp * r_xy(0); // search path (0 while following)
      q[py] += -Qp * r_xy(1);

      P_c.emplace_back(px, px, Qd * leader_dir(0) * leader_dir(0));
      P_c.emplace_back(px, py, Qd * leader_dir(0) * leader_dir(1));
      P_c.emplace_back(py, py, Qd * leader_dir(1) * leader_dir(1));
      // Search path, summed onto the same entries by setFromTriplets: added in
      // every mode (0 while following) so the sparsity stays the same.
      P_c.emplace_back(px, px, Qp);
      P_c.emplace_back(py, py, Qp);

      for (int r = 0; r < 3; ++r) {
        P_c.emplace_back(ui(r, k), ui(r, k), R(r)); // cost for control input
      }

      P_c.emplace_back(xi(2, k + 1), xi(2, k + 1), Qh); // cost for heading

      for (int r = 0; r < 3; ++r) {
        const int a = ui(r, k);
        P_c.emplace_back(a, a, S(r));
        if (k == 0) {
          q[a] += -S(r) * u_prev(r);
        } else {
          const int b = ui(r, k - 1);
          P_c.emplace_back(b, b, S(r));
          P_c.emplace_back(b, a, -S(r)); // upper triangle: b < a
        }
      }

      // Free region, the same lines at every step. The body keeps the hard
      // margin when a^T p - b - support(theta) - clearance >= 0; the support,
      // linearised at the nominal heading tn (support ~ sn + sn' (theta - tn)):
      //   h = a^T p + c theta + kappa,
      //   c = -sn',  kappa = -b - sn + sn' tn - clearance.
      // Barrier row on the hard margin, heavy slack r:
      //   h_{k+1} - (1 - gamma) h_k + r_{i,k} >= 0, i.e.
      //   a^T p_{k+1} + c_{k+1} theta_{k+1} - (1-gamma)(a^T p_k + c_k theta_k)
      //     + r_{i,k} >= -kappa_{k+1} + (1-gamma) kappa_k.
      // Level row on the soft margin (hard + region_soft_extra), cheap slack s:
      //   a^T p_{k+1} + c_{k+1} theta_{k+1} + s_{i,k} >= -kappa_soft_{k+1}.
      // (A slack inside the barrier row would relax the step, not the level:
      // a cheap one there lets the robot close in a little every step, past the
      // hard margin.)
      //
      // Moving obstacle j (slots after the lines): its nearest point moves at
      // constant velocity, o(tau) = o + v tau, tau = age + dt * step. At each
      // step it is a line through the predicted point, facing the nominal
      // position (as better_nav's obstacle half-planes), pushed out by the
      // growing uncertainty d = pos_std + min(growth * tau, max_moving_margin):
      //   a = -n, b = -n^T o(tau) + d,  n = (o(tau) - nominal) / |...|.
      // So the line changes from step to step; the rows are the same.
      auto moving_line = [&](int j, int step, const Eigen::Vector2d &nominal,
                             Eigen::Vector2d &a, double &b) {
        const double tau = moving_age + dt * step;
        const Eigen::Vector2d o =
            region.body_moving_pos[j] + region.body_moving_vel[j] * tau;
        Eigen::Vector2d n = o - nominal;
        n = n.norm() > 1e-6 ? Eigen::Vector2d(n / n.norm())
                            : Eigen::Vector2d::UnitX();
        double growth = region.body_moving_vel[j].isZero()
                            ? 0.0
                            : region.moving_vel_std[j];
        if (region.moving_person[j])
          growth = std::max(growth, person_start_speed);
        const double margin = region.moving_pos_std[j] +
                              std::min(growth * tau, max_moving_margin);
        a = -n;
        b = -n.dot(o) + margin;
      };
      for (int i = 0; i < SLOTS; ++i) {
        const int r_ik = ri(i, k);
        const int s_ik = si(i, k);
        P_c.emplace_back(r_ik, r_ik, region_slack_quadratic);
        q[r_ik] += region_slack_linear;
        P_c.emplace_back(s_ik, s_ik, region_soft_quadratic);
        q[s_ik] += region_soft_linear;
        const bool is_line = i < MAX_LINES;
        const int j = i - MAX_LINES; // moving obstacle index
        const bool used = is_line ? i < num_lines : j < region.moving;
        Eigen::Vector2d a_k = Eigen::Vector2d::Zero(), a_next = a_k;
        double b_k = 0.0, b_next = 0.0;
        double soft_extra = region_soft_extra;
        if (used && is_line) {
          a_k = a_next = region.body_normal[i];
          b_k = b_next = region.body_offset[i];
        } else if (used) {
          moving_line(j, k, p_before, a_k, b_k);
          moving_line(j, k + 1, p, a_next, b_next);
          if (region.moving_person[j])
            soft_extra = person_soft_extra;
        }
        {
          double slope_next = 0.0, slope_k = 0.0;
          const double support_next = support(a_next, t, slope_next);
          const double support_k = support(a_k, t_before, slope_k);
          const double c_next = used ? -slope_next : 0.0;
          const double c_k = used ? -slope_k : 0.0;
          const double kappa_next =
              -b_next - support_next + slope_next * t - region_clearance;
          const double kappa_k =
              -b_k - support_k + slope_k * t_before - region_clearance;
          const int soft_row =
              used ? add_row(-kappa_next + soft_extra, OSQP_INFTY)
                   : add_row(-OSQP_INFTY, OSQP_INFTY);
          A_c.emplace_back(soft_row, xi(0, k + 1), a_next(0));
          A_c.emplace_back(soft_row, xi(1, k + 1), a_next(1));
          A_c.emplace_back(soft_row, xi(2, k + 1), c_next);
          A_c.emplace_back(soft_row, s_ik, used ? 1.0 : 0.0);
          const int row =
              used ? add_row(-kappa_next + keep * kappa_k, OSQP_INFTY)
                   : add_row(-OSQP_INFTY, OSQP_INFTY); // dummy, fixed sparsity
          A_c.emplace_back(row, xi(0, k + 1), a_next(0));
          A_c.emplace_back(row, xi(1, k + 1), a_next(1));
          A_c.emplace_back(row, xi(2, k + 1), c_next);
          A_c.emplace_back(row, xi(0, k), -keep * a_k(0));
          A_c.emplace_back(row, xi(1, k), -keep * a_k(1));
          A_c.emplace_back(row, xi(2, k), -keep * c_k);
          A_c.emplace_back(row, r_ik, used ? 1.0 : 0.0);
        }
        A_c.emplace_back(add_row(0.0, OSQP_INFTY), r_ik, 1.0); // r_{i,k} >= 0
        A_c.emplace_back(add_row(0.0, OSQP_INFTY), s_ik, 1.0); // s_{i,k} >= 0
      }
    }

    constexpr int n_rows = QpLayout::ROWS;
    assert(l.size() == QpLayout::ROWS);
    assert(A_c.size() == QpLayout::A_NNZ);
    assert(P_c.size() == QpLayout::P_NNZ);
    SpMat A(n_rows, n_vars);
    A.setFromTriplets(A_c.begin(), A_c.end());
    SpMat P(n_vars, n_vars);
    P.setFromTriplets(P_c.begin(),
                      P_c.end()); // only upper-triangle entries were added

    OSQPCscMatrix A_csc = to_csc(A);
    OSQPCscMatrix P_csc = to_csc(P);

    OSQPSettings settings;
    osqp_set_default_settings(&settings);
    settings.time_limit = 0.7 * dt;
    settings.verbose = 0;
    return qp.load(P_csc, q, A_csc, l, u, settings);
  }
};

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<LeaderFollower>();
  rclcpp::contexts::get_global_default_context()->add_pre_shutdown_callback(
      [weak = std::weak_ptr<LeaderFollower>(node)]() {
        if (auto leaderFollower = weak.lock())
          leaderFollower->stop();
      });
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
