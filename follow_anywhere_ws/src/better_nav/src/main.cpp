// Optional parts of the QP, 1 = on, 0 = off. Change them here, or build with
// --cmake-args -DNAV_WALL_LINES=0 -DNAV_LOS=0 -DNAV_THREE_POINTS=0. A part that is off is not in the
// QP at all: no variables, no rows, and the buffers get smaller with it.
#ifndef NAV_WALL_LINES
#define NAV_WALL_LINES 1 // walls as lines, 0: as their nearest points
#endif
#ifndef NAV_LOS
#define NAV_LOS 1 // keep obstacles out of the line of sight to the leader
#endif
#ifndef NAV_THREE_POINTS
#define NAV_THREE_POINTS 1 // robot as centre, front and back point, 0: centre
#endif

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

#include "follow_anywhere_interfaces/msg/perception_leader.hpp"
#include "follow_anywhere_interfaces/msg/perception_obstacle_array.hpp"
#include "geometry_msgs/msg/point_stamped.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "nav_msgs/msg/path.hpp"
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/u_int8.hpp"
#include "unitree_api/msg/request.hpp"

using follow_anywhere_interfaces::msg::PerceptionLeader;
using follow_anywhere_interfaces::msg::PerceptionObstacle;
using follow_anywhere_interfaces::msg::PerceptionObstacleArray;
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

constexpr int MAX_OBSTACLES = 10;
constexpr int PREDICTION_HORIZON = 15;
constexpr bool USE_WALL_LINES = NAV_WALL_LINES != 0;
constexpr bool USE_LOS = NAV_LOS != 0;
constexpr bool USE_THREE_POINTS = NAV_THREE_POINTS != 0;

// Variable order and exact sizes of the QP. build_qp() asserts the sizes, so
// update the counts here when adding a row, a variable or a matrix entry.
struct QpLayout {
  static constexpr int N = PREDICTION_HORIZON, M = MAX_OBSTACLES;
  static constexpr int LOS = USE_LOS ? 1 : 0;
  static constexpr int EXTRA = USE_THREE_POINTS ? 2 : 0; // front, back point

  // First index of each block: x, u, s, l, m, h, d
  static constexpr int X = 0;
  static constexpr int U = X + 3 * (N + 1);
  static constexpr int SOFT = U + 3 * N;             // s: soft margin slack
  static constexpr int SIGHT = SOFT + M * N;         // l: line of sight slack
  static constexpr int VISION = SIGHT + LOS * M * N; // m: cone, backwards
  static constexpr int HARD = VISION + 2 * N;        // h: hard margin slack
  static constexpr int DEAD = HARD + M * N;          // d: deadband slack
  static constexpr int VARS = DEAD + 3 * N;

  // Per step: dynamics 3, speed limits 3, deadband 6, vision 5.
  // Per obstacle: margin, s and h bounds; with LOS its row and the l bound;
  // with three points a margin row for the front and the back point.
  static constexpr int ROWS = 3 + N * (17 + M * (3 + 2 * LOS + EXTRA));
  // Triplets. Per step: dynamics 15, speed limits 3, deadband 9, vision 10.
  // Per obstacle point row: x, y, (heading,) s, h.
  static constexpr int A_NNZ = 3 + N * (37 + M * (6 + 4 * LOS + 5 * EXTRA));
  // Per step: vision 2, leader 3, search path 2, heading 1, R 3, S 3 (and 6
  // more to the step before).
  static constexpr int P_NNZ = N * (14 + M * (2 + LOS)) + 6 * (N - 1);

  static constexpr int x(int r, int k) { return X + 3 * k + r; }
  static constexpr int u(int r, int k) { return U + 3 * k + r; }
  static constexpr int s(int i, int k) { return SOFT + M * k + i; }
  static constexpr int l(int i, int k) { return SIGHT + M * k + i; }
  static constexpr int m(int i, int k) { return VISION + 2 * k + i; }
  static constexpr int h(int i, int k) { return HARD + M * k + i; }
  static constexpr int d(int r, int k) { return DEAD + 3 * k + r; }
};
constexpr uint8_t SEARCH_TRACKING =
    0; // /search/mode: 0 TRACKING, 1 SEARCH, 2 GIVE_UP
constexpr double MAX_SEARCH_PATH_AGE = 0.5; // s; older: path weights 0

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

struct Obstacle {
  Eigen::Vector2d near_pol =
      Eigen::Vector2d::Zero(); // position in polar coordinates (r, theta)
  Eigen::Vector2d near_pos =
      Eigen::Vector2d::Zero(); // position in Cartesian coordinates (x, y)
  Eigen::Vector2d los_pol =
      Eigen::Vector2d::Zero(); // position in polar coordinates (r, theta)
  Eigen::Vector2d los_pos =
      Eigen::Vector2d::Zero(); // position in Cartesian coordinates (x, y)
  Eigen::Vector2d vel =
      Eigen::Vector2d::Zero(); // velocity in Cartesian coordinates (vx, vy)
  double pos_std = 0.0;        // standard deviation of the obstacle position
  double vel_std = 0.0;
  double spd = 0.0;       // speed of the obstacle
  bool is_person = false; // may start moving at any time, also while standing
  bool is_wall = false; // straight wall piece from wall_a to wall_b
  Eigen::Vector2d wall_a = Eigen::Vector2d::Zero();
  Eigen::Vector2d wall_b = Eigen::Vector2d::Zero();
};

// Half-plane dir.(point - x) >= margin that keeps the robot off an obstacle.
struct HalfPlane {
  Eigen::Vector2d dir;
  Eigen::Vector2d point;
};

// Half-plane of a wall piece for the predicted position p.
//
// While p is beside the piece, dir is the wall normal. While the piece is still
// ahead, its nearest point gives a slanted half-plane that also limits motion
// along the wall. The line through both ends then describes the wall better,
// and is used if p keeps the margin to that line and the line restrains the
// direction of travel less. A wall straight ahead keeps the nearest point, so
// the line never closes the door next to a piece.
HalfPlane wall_half_plane(const Obstacle &obs, const Eigen::Vector2d &p,
                          const Eigen::Vector2d &travel, double margin) {
  const Eigen::Vector2d ab = obs.wall_b - obs.wall_a;
  Eigen::Vector2d normal = Eigen::Vector2d(-ab.y(), ab.x()).normalized();
  if (normal.dot(obs.wall_a) < 0.0) // the robot, now at 0, is in front of it
    normal = -normal;
  const double along = (p - obs.wall_a).dot(ab) / ab.squaredNorm();
  const Eigen::Vector2d nearest =
      obs.wall_a + std::clamp(along, 0.0, 1.0) * ab;
  const Eigen::Vector2d rel = nearest - p;
  const double dist = rel.norm();
  if ((along > 0.0 && along < 1.0) || dist < 1e-6)
    return {normal, nearest};
  const Eigen::Vector2d radial = rel / dist;
  if (normal.dot(rel) >= margin && normal.dot(travel) < radial.dot(travel))
    return {normal, nearest};
  return {radial, nearest};
}

struct Leader {
  bool has_leader = false;
  Eigen::Vector2d pol =
      Eigen::Vector2d::Zero(); // position in polar coordinates (r, theta)
  Eigen::Vector2d pos =
      Eigen::Vector2d::Zero(); // position in Cartesian coordinates (x, y)
  Eigen::Vector2d vel =
      Eigen::Vector2d::Zero(); // velocity in Cartesian coordinates (vx, vy)
  double vel_std = 0.0;        // standard deviation of the leader's velocity
  double pos_std = 0.0;        // standard deviation of the leader's position
  double spd = 0.0;            // speed of the leader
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

Obstacle from_obstacle(const PerceptionObstacle &obstacle) {
  Obstacle obs;
  obs.near_pos =
      Eigen::Vector2d(obstacle.closest_point.x, obstacle.closest_point.y);
  obs.near_pol = Eigen::Vector2d(
      obs.near_pos.norm(), std::atan2(obs.near_pos.y(), obs.near_pos.x()));
  obs.los_pos = Eigen::Vector2d(obstacle.line_of_sight_point.x,
                                obstacle.line_of_sight_point.y);
  obs.los_pol = Eigen::Vector2d(obs.los_pos.norm(),
                                std::atan2(obs.los_pos.y(), obs.los_pos.x()));
  obs.vel = Eigen::Vector2d(obstacle.velocity.x, obstacle.velocity.y);
  obs.vel_std = obstacle.velocity_uncertainty;
  obs.pos_std = obstacle.position_uncertainty;
  obs.spd = obs.vel.norm();
  obs.is_person = obstacle.is_person;
  obs.wall_a = Eigen::Vector2d(obstacle.wall_start.x, obstacle.wall_start.y);
  obs.wall_b = Eigen::Vector2d(obstacle.wall_end.x, obstacle.wall_end.y);
  obs.is_wall = obstacle.is_wall && obs.wall_a.allFinite() &&
                obs.wall_b.allFinite() &&
                (obs.wall_b - obs.wall_a).norm() > 0.05;
  if (obs.vel.norm() < obstacle.velocity_uncertainty * 2.0) {
    obs.vel = Eigen::Vector2d::Zero();
  }
  return obs;
}

struct ObstacleList {
  std::array<Obstacle, MAX_OBSTACLES> obstacles;
  int size = 0;
  void clear() { size = 0; }
  void fill_from_obstacles(const PerceptionObstacleArray &msg,
                           std::array<uint8_t, MAX_OBSTACLES> order) {
    clear();
    for (size_t i = 0; i < msg.obstacles.size() && i < MAX_OBSTACLES; ++i) {
      if (order[i] == 255)
        break;
      obstacles[i] = from_obstacle(msg.obstacles[order[i]]);
      size++;
    }
  }
};

class LeaderFollower : public rclcpp::Node {
private:
  Leader leader;

  bool last_path_valid = false;
  Eigen::Matrix<double, 3, PREDICTION_HORIZON> last_path;

  ObstacleList obstacles;
  rclcpp::Time obstacles_stamp;
  SearchRef search_ref;
  // Heading weight while tracking the search path: the camera has to turn
  // towards the predicted leader, which Q(1) = 0.25 (tuned for following) does
  // too weakly.
  double search_heading_weight = 2.0;
  // [m] the search path reference runs this far ahead of the robot. Sampled from the robot at
  // v_ref * t alone, the tracking error is so small against the input costs R and S that the
  // optimum is ~1/3 of v_ref; with the lead the robot drives at the speed limits, as when
  // following. Near the path end the reference clamps to the end, so it still stops there.
  double search_lead = 0.8;
  // [m] body of the Go2. With three points the front and back point sit
  // (length - width) / 2 ahead of and behind the centre on the body x-axis, so
  // each covers its end of the rectangle with radius hypot(width/2, width/2).
  // The margins are tuned for one point, a circle of radius length/2; with three
  // points they shrink by the difference, so the robot may come closer sideways
  // while its ends keep their clearance.
  // The hard margin is not shrunk: it keeps hard_clearance between the actual
  // body and the obstacle, measured from the point whose part of the body
  // reaches farthest (an end point, out to its corners). The points share one
  // hard margin, so the centre point keeps a little more than that sideways.
  double robot_length = 0.70;
  double robot_width = 0.31;
  double hard_clearance = 0.05;     // [m] body to obstacle, three points
  double body_point_offset = 0.0;   // derived
  double body_margin_shrink = 0.0;  // derived
  double body_point_radius = 0.0;   // derived: end point to its corners
  rclcpp::Time leader_stamp;

  // The robot does not move for commands below the deadband (vx, vy, wz; fitted
  // to the robot, see 2dSim/USAGE.txt). The weights are the cost per m/s or
  // rad/s of staying under it; 0 switches it off.
  std::vector<double> deadband = {0.04, 0.06, 0.04};
  std::vector<double> deadband_weight = {0.2, 0.3, 0.04};

  Command cmd;

  bool moving = false;

  // [s] older fused obstacles: stand still, there is no picture of the
  // surroundings to plan in.
  double max_obstacle_age = 0.5;

  double dt; // model step; the lidar period is close to it (15 Hz)
  double last_tick = 0.0;
  rclcpp::TimerBase::SharedPtr timer; // backup, when no obstacles arrive
  rclcpp::TimerBase::SharedPtr answer_timer; // runs only while a QP is out
  rclcpp::Publisher<Request>::SharedPtr pub;
  rclcpp::Subscription<PerceptionLeader>::SharedPtr leader_sub;
  rclcpp::Subscription<PerceptionObstacleArray>::SharedPtr obstacles_sub;
  rclcpp::Subscription<Path>::SharedPtr search_path_sub;
  rclcpp::Subscription<std_msgs::msg::UInt8>::SharedPtr search_mode_sub;
  rclcpp::Subscription<PointStamped>::SharedPtr search_target_sub;
  rclcpp::Subscription<Odometry>::SharedPtr odom_sub;

  std::vector<Triplet> A_c, P_c;
  std::vector<OSQPFloat> l, u, q;

  FlipSolver qp; // solver thread; this node is the feeder

public:
  LeaderFollower() : Node("leader_follower") {
    // Initialize parameters
    pub = create_publisher<Request>("/api/sport/request", 10);
    leader_sub = create_subscription<PerceptionLeader>(
        "/perception/leader", 10,
        [this](const PerceptionLeader::SharedPtr msg) {
          this->leader_callback(msg);
        });
    obstacles_sub = create_subscription<PerceptionObstacleArray>(
        "/perception/obstacles_combined", 10,
        [this](const PerceptionObstacleArray::SharedPtr msg) {
          this->obstacles_callback(msg);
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
        });
    search_ref.odom.reserve(1024);
    search_ref.body.reserve(1024);
    search_ref.arc.reserve(1024);
    search_heading_weight =
        declare_parameter("search_heading_weight", search_heading_weight);
    search_lead = declare_parameter("search_lead", search_lead);
    robot_length = declare_parameter("robot_length", robot_length);
    robot_width = declare_parameter("robot_width", robot_width);
    hard_clearance = declare_parameter("hard_clearance", hard_clearance);
    if (USE_THREE_POINTS) {
      body_point_offset = std::max(0.0, (robot_length - robot_width) / 2.0);
      body_point_radius = std::hypot(robot_length / 2.0 - body_point_offset,
                                     robot_width / 2.0);
      body_margin_shrink = robot_length / 2.0 - body_point_radius;
    }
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
                "QP: %d variables, %d constraints (wall lines %s, LOS %s, "
                "three points %s)",
                QpLayout::VARS, QpLayout::ROWS, USE_WALL_LINES ? "on" : "off",
                USE_LOS ? "on" : "off", USE_THREE_POINTS ? "on" : "off");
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
    leader.pol = Eigen::Vector2d(p.norm(), std::atan2(p.y(), p.x()));
    leader.vel = Eigen::Vector2d(msg->velocity.x, msg->velocity.y);
    leader.vel_std = msg->velocity_uncertainty;
    leader.pos_std = msg->position_uncertainty;
    leader.spd = leader.vel.norm();
    if (leader.spd < leader.vel_std * 2.0) {
      leader.vel = Eigen::Vector2d::Zero();
    }
    leader.has_leader = true;
  }

  void obstacles_callback(const PerceptionObstacleArray::SharedPtr msg) {
    std::array<uint8_t, MAX_OBSTACLES> d_order;
    std::array<double, MAX_OBSTACLES> d_distances;

    int count = 0;
    for (size_t i = 0; i < msg->obstacles.size(); ++i) {
      const PerceptionObstacle &obstacle = msg->obstacles[i];
      if (!std::isfinite(obstacle.closest_point.x) ||
          !std::isfinite(obstacle.closest_point.y))
        continue;
      Obstacle o = from_obstacle(obstacle);
      double dist = std::hypot(o.near_pos.x(), o.near_pos.y());

      // find sorted insertion point
      int k = count;
      while (k > 0 && d_distances[k - 1] > dist)
        --k;
      if (k >= MAX_OBSTACLES)
        continue; // farther than everything kept

      // shift [k, last) right by one; drops the farthest when full
      int last = std::min(count, MAX_OBSTACLES - 1);
      std::copy_backward(d_distances.begin() + k, d_distances.begin() + last,
                         d_distances.begin() + last + 1);
      std::copy_backward(d_order.begin() + k, d_order.begin() + last,
                         d_order.begin() + last + 1);
      d_distances[k] = dist;
      d_order[k] = i;
      if (count < MAX_OBSTACLES)
        ++count;
    }

    for (int j = count; j < MAX_OBSTACLES; ++j) {
      d_order[j] = 255;
      d_distances[j] = std::numeric_limits<double>::infinity();
    }

    obstacles.fill_from_obstacles(*msg, d_order);
    obstacles_stamp = msg->header.stamp;

    // New lidar data: solve now. Not for the second of two messages in a row.
    if (time_now() - last_tick >= 0.5 * dt) {
      timer->reset();
      tick();
    }
  }

  // Feeder: builds the next QP and flips it to the solver thread. If that one
  // is still solving, the QP waits in the back buffer and take_answer() flips.
  // Runs on every obstacle message, and on the timer when none arrive.
  void tick() {
    last_tick = time_now();
    take_answer(); // newest nominal for the build

    if (!obstacles_fresh()) {
      RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 2000,
          "No fresh fused obstacles (%.2f s old), standing still.",
          obstacles_stamp.nanoseconds() == 0 ? INFINITY
                                             : message_age(obstacles_stamp));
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
    if (!obstacles_fresh()) // went stale while solving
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
    if (status == OSQP_SOLVED || status == OSQP_SOLVED_INACCURATE) {
      const OSQPFloat *z = solver.solution->x + QpLayout::U;
      for (int k = 0; k < PREDICTION_HORIZON; ++k)
        for (int r = 0; r < 3; ++r)
          last_path(r, k) = z[3 * k + r];
      last_path_valid = true;
      cmd.vx = z[0];
      cmd.vy = z[1];
      cmd.wz = z[2];
    } else {
      RCLCPP_WARN(get_logger(), "OSQP: %s", solver.info->status);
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

  bool obstacles_fresh() {
    return obstacles_stamp.nanoseconds() != 0 &&
           message_age(obstacles_stamp) <= max_obstacle_age + dt;
  }

  // Seconds from the perception image to when the command takes effect (one
  // control step later). Unset stamps are treated as fresh.
  double message_age(const rclcpp::Time &stamp) {
    if (stamp.nanoseconds() == 0)
      return dt;
    return std::max(0.0, (now() - stamp).seconds()) + dt;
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
    constexpr auto si = QpLayout::s;
    constexpr auto li = QpLayout::l;
    constexpr auto mi = QpLayout::m;
    constexpr auto hi = QpLayout::h;
    constexpr auto di = QpLayout::d;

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

    // Margins from the centre for one point. Three points shrink the soft one
    // and set the hard one to hard_clearance from the body (see robot_length).
    double soft_margin = 0.5 - body_margin_shrink;
    double hard_margin =
        USE_THREE_POINTS ? body_point_radius + hard_clearance : 0.3;
    soft_margin = std::max(soft_margin, hard_margin);
    double leader_margin = 1.5;
    double margin_cost = 20.0;
    double margin_cost_linear = 5.0;
    // exact penalty on breaking the hard margin; keeps the QP always feasible
    double hard_cost_quadratic = 1000.0;
    double hard_cost_linear = 1000.0;
    double max_vel_margin = 0.5; // cap on uncertainty growth along the horizon
    double person_start_speed = 0.5; // a standing person may start this fast
    double min_sector_speed = 0.1; // below this the nominal has no direction

    double los_margin = 1.0;
    double los_cost_linear = 10.0;
    double los_cost_quadratic = 20.0;

    const double phi = 1.4; // full-vision half-angle (~80°)
    const double sphi = std::sin(phi), cphi = std::cos(phi);
    const double w_cone_q = 30.0, w_cone_l = 6.0;  // outside full-vision cone
    const double w_back_q = 80.0, w_back_l = 16.0; // moving backwards

    const bool use_leader = leader.has_leader;
    const double leader_age = use_leader ? message_age(leader_stamp) : 0.0;
    // SEARCH / GIVE_UP: track /search/path instead (a valid track wins in the
    // same tick).
    const bool use_search = !use_leader && prepare_search_ref();

    const int num_obstacles = obstacles.size; // fresh, tick() checks
    const double obs_age = message_age(obstacles_stamp);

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
      const Eigen::Vector2d p_before = p;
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
      // same sparsity) and only obstacle avoidance remains.
      Eigen::Vector2d leader_dir = Eigen::Vector2d::UnitX();
      double leader_dist = 0.0;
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
        // Line of sight: the search target plays the leader.
        const Eigen::Vector2d rel = search_ref.target_body - p;
        leader_dist = rel.norm();
        if (leader_dist > 1e-6)
          leader_dir = rel / leader_dist;
      }
      if (use_leader) {
        Eigen::Vector2d leader_pos(leader_arr[0], leader_arr[1]);
        Eigen::Vector2d leader_rel_pos = leader_pos - p;
        leader_dist = std::hypot(leader_rel_pos(0), leader_rel_pos(1));
        if (leader_dist > 1e-6)
          leader_dir = leader_rel_pos / leader_dist;
        leader_pos -= leader_dir * leader_arr[4];
        leader_cost = leader_dir.dot(leader_pos) - leader_margin;
        leader_heading = std::atan2(leader_dir(1), leader_dir(0));
        double leader_heading_err =
            std::remainder(leader_heading - t, 2.0 * M_PI);
        leader_heading = t + leader_heading_err;
      }
      // Direction of travel for the wall constraints: the nominal's, or towards
      // the leader while it stands still.
      Eigen::Vector2d travel = p - p_before;
      if (travel.norm() >= min_sector_speed * dt)
        travel.normalize();
      else if (use_leader || use_search)
        travel = leader_dir;
      else
        travel.setZero();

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
                                                        //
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

      // Line of sight: per step only the point that breaks its margin most on
      // each side, so a wall in many pieces pushes as one obstacle.
      std::array<int, 2> worst_los_row = {-1, -1};
      std::array<double, 2> worst_los_violation = {
          -std::numeric_limits<double>::infinity(),
          -std::numeric_limits<double>::infinity()};
      for (int i = 0; i < MAX_OBSTACLES; ++i) {
        P_c.emplace_back(si(i, k), si(i, k),
                         margin_cost); // cost for soft margin
        q[si(i, k)] += margin_cost_linear;
        const int h_ik = hi(i, k);
        P_c.emplace_back(h_ik, h_ik, hard_cost_quadratic);
        q[h_ik] += hard_cost_linear;
        const int l_ik = li(i, k); // only exists with LOS
        if constexpr (USE_LOS) {
          P_c.emplace_back(l_ik, l_ik, los_cost_quadratic);
          q[l_ik] += los_cost_linear;
        }

        if (i < num_obstacles) {
          Obstacle &obs = obstacles.obstacles[i];
          const double t_pred = obs_age + dt * (k + 1);
          const double look_ahead = 1.0;
          const Eigen::Vector2d obs_vel = obs.vel;
          const Eigen::Vector2d a =
              obs.near_pos + obs_vel * t_pred; // predicted, absolute
          const Eigen::Vector2d ab =
              obs_vel * look_ahead; // swept segment a -> a+ab
          const double ab2 = ab.squaredNorm();
          // People grow their margin even while standing; other obstacles
          // only while moving.
          double growth_speed = obs.vel.isZero() ? 0.0 : obs.vel_std;
          if (obs.is_person)
            growth_speed = std::max(obs.vel_std, person_start_speed);
          double obs_margin =
              obs.pos_std + std::min(growth_speed * t_pred, max_vel_margin);

          // Half-plane dir.(point - x) >= margin for a robot point at pos.
          auto obstacle_half_plane = [&](const Eigen::Vector2d &pos) {
            double tau = 0.0;
            if (ab2 > 1e-9)
              tau = std::clamp((pos - a).dot(ab) / ab2, 0.0, 1.0);
            const Eigen::Vector2d near =
                a + tau * ab; // closest point of segment to pos
            const Eigen::Vector2d rel = near - pos;
            const double dist = rel.norm();
            Eigen::Vector2d dir;
            if (dist > 1e-6)
              dir = rel / dist;
            else if (ab2 > 1e-9)
              dir = Eigen::Vector2d(-ab.y(), ab.x())
                        .normalized(); // on the segment: push sideways
            else
              dir = Eigen::Vector2d::UnitX();
            if (USE_WALL_LINES && obs.is_wall)
              return wall_half_plane(obs, pos, travel,
                                     soft_margin + obs_margin);
            return HalfPlane{dir, near};
          };

          const HalfPlane hp = obstacle_half_plane(p);
          int row_idx =
              add_row(soft_margin + obs_margin - hp.dir.dot(hp.point),
                      OSQP_INFTY);
          // soft_margin - dir.(point) <= -dir.(x_{k+1}) + s_{i,k} + h_{i,k}
          A_c.emplace_back(row_idx, xi(0, k + 1), -hp.dir(0));
          A_c.emplace_back(row_idx, xi(1, k + 1), -hp.dir(1));
          A_c.emplace_back(row_idx, si(i, k), 1.0);
          A_c.emplace_back(row_idx, h_ik, 1.0);

          // Front and back point at x + o*e(theta), e = (cos, sin), linearised
          // around the nominal heading t:
          //   x + o*e(t) + o*e'(t)*(theta - t),  e' = (-sin, cos).
          // They share the obstacle's slacks, which then cover the worst point.
          if constexpr (USE_THREE_POINTS) {
            const Eigen::Vector2d e(std::cos(t), std::sin(t));
            const Eigen::Vector2d e_perp(-e.y(), e.x());
            for (const double o : {body_point_offset, -body_point_offset}) {
              const HalfPlane hq = obstacle_half_plane(p + o * e);
              const double turn = o * hq.dir.dot(e_perp);
              const int row = add_row(soft_margin + obs_margin -
                                          hq.dir.dot(hq.point) +
                                          o * hq.dir.dot(e) - turn * t,
                                      OSQP_INFTY);
              A_c.emplace_back(row, xi(0, k + 1), -hq.dir(0));
              A_c.emplace_back(row, xi(1, k + 1), -hq.dir(1));
              A_c.emplace_back(row, xi(2, k + 1), -turn);
              A_c.emplace_back(row, si(i, k), 1.0);
              A_c.emplace_back(row, h_ik, 1.0);
            }
          }

          if constexpr (USE_LOS) {
            Eigen::Vector2d obs_pos = obs.los_pos;
            obs_pos(0) += obs_vel(0) * t_pred;
            obs_pos(1) += obs_vel(1) * t_pred;
            const Eigen::Vector2d obs_mov = obs_pos;
            obs_pos(0) -= p(0);
            obs_pos(1) -= p(1);

            const double along = leader_dir.dot(obs_pos);
            if ((use_leader || use_search) && std::isfinite(along) &&
                along > 0.0 && along < leader_dist) {
              const Eigen::Vector2d n_left(-leader_dir(1), leader_dir(0));
              const double off = n_left.dot(obs_pos);
              double side = off > 0.0 ? 1.0 : -1.0;
              Eigen::Vector2d m = side * n_left;

              double los_margin_i = los_margin + obs_margin;
              int los_row = add_row(los_margin_i - m.dot(obs_mov), OSQP_INFTY);
              A_c.emplace_back(los_row, xi(0, k + 1), -m(0));
              A_c.emplace_back(los_row, xi(1, k + 1), -m(1));
              A_c.emplace_back(los_row, l_ik, 1.0);

              const int side_index = off > 0.0 ? 1 : 0;
              const double violation = los_margin_i - std::abs(off);
              if (violation > worst_los_violation[side_index]) {
                if (worst_los_row[side_index] >= 0)
                  l[worst_los_row[side_index]] = -OSQP_INFTY;
                worst_los_violation[side_index] = violation;
                worst_los_row[side_index] = los_row;
              } else {
                l[los_row] = -OSQP_INFTY;
              }
            } else {
              int los_row =
                  add_row(-OSQP_INFTY, OSQP_INFTY); // dummy, keeps sparsity fixed
              A_c.emplace_back(los_row, xi(0, k + 1), 0.0);
              A_c.emplace_back(los_row, xi(1, k + 1), 0.0);
              A_c.emplace_back(los_row, l_ik, 0.0);
            }
          }
        } else {
          int row_idx = add_row(-OSQP_INFTY, OSQP_INFTY);
          A_c.emplace_back(row_idx, xi(0, k + 1),
                           0.0); // dummy constraint for unused obstacles
          A_c.emplace_back(row_idx, xi(1, k + 1), 0.0);
          A_c.emplace_back(row_idx, si(i, k), 0.0);
          A_c.emplace_back(row_idx, h_ik, 0.0);

          if constexpr (USE_THREE_POINTS) {
            for (int j = 0; j < 2; ++j) { // dummies, keep sparsity fixed
              const int row = add_row(-OSQP_INFTY, OSQP_INFTY);
              for (const int c : {xi(0, k + 1), xi(1, k + 1), xi(2, k + 1),
                                  si(i, k), h_ik})
                A_c.emplace_back(row, c, 0.0);
            }
          }

          if constexpr (USE_LOS) {
            int los_row = add_row(-OSQP_INFTY,
                                  OSQP_INFTY); // dummy, keeps sparsity fixed
            A_c.emplace_back(los_row, xi(0, k + 1), 0.0);
            A_c.emplace_back(los_row, xi(1, k + 1), 0.0);
            A_c.emplace_back(los_row, l_ik, 0.0);
          }
        }
        int s_row_idx = add_row(0.0, soft_margin - hard_margin);
        // 0.0 <= s_{i,k} <= soft_margin - hard_margin
        A_c.emplace_back(s_row_idx, si(i, k),
                         1.0); // s_{i,k} = 0 for unused obstacles

        if constexpr (USE_LOS)
          A_c.emplace_back(add_row(0.0, OSQP_INFTY), l_ik, 1.0);
        A_c.emplace_back(add_row(0.0, OSQP_INFTY), h_ik, 1.0); // h_{i,k} >= 0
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
