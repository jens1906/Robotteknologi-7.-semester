// Plain value types shared by the search core and its users. Pure C++17, no ROS.
#pragma once

#include <cstdint>
#include <limits>

namespace leader_search {

constexpr int kHeadings = 8;
constexpr int kPdBins = 10;  // p_d range bins of 1 m: [0,1), [1,2), ... [9,10)

enum class BlockedMode : uint8_t { DROP = 0, REDIRECT = 1 };
enum class Mode : uint8_t { TRACKING = 0, SEARCH = 1, GIVE_UP = 2 };

// Values of the occupancy window.
enum : uint8_t { kFree = 0, kOccupied = 1, kUnknown = 2 };
// Values of the edge mask.
enum : uint8_t { kEdgeBlocked = 0, kEdgeOpen = 1, kEdgeLeaves = 2 };

struct Vec2 {
  float x = 0.0f, y = 0.0f;
};
struct Pose2 {
  float x = 0.0f, y = 0.0f, yaw = 0.0f;
};

// Last tracker estimate, odom frame.
struct TrackInit {
  Vec2 p;                                   // position
  Vec2 v;                                   // velocity over ground
  float cov[4] = {0.0f, 0.0f, 0.0f, 0.0f};  // position covariance, row-major 2x2
};

// One LaserScan, non-owning. Beams are in the sensor frame; sensor_in_base places it on the robot.
struct ScanView {
  const float* ranges = nullptr;
  int32_t count = 0;
  float angle_min = 0.0f, angle_increment = 0.0f, range_min = 0.0f, range_max = 0.0f;
  Pose2 sensor_in_base;
  // Scan number: a scan passed again with the same seq is not new evidence and is skipped by the
  // occupancy update. 0 = unknown, every call counts as a new scan.
  uint32_t seq = 0;
};

// One camera frame's re-ID result. matched = leader identified (reacquired).
struct Observation {
  bool matched = false;
  bool has_track = false;  // matched with a usable position/velocity
  TrackInit track;         // valid when has_track
  Pose2 robot;             // robot pose in odom at the frame
  // Unmatched frames: perception's time since its last match (PerceptionLeader.lost_duration).
  // NaN = unknown; then the filter counts its own ticks instead.
  float lost_duration = std::numeric_limits<float>::quiet_NaN();
};

struct PathView {
  const Pose2* poses = nullptr;  // filter-owned, valid until the next step()
  int32_t size = 0;
};

enum class LossCause : uint8_t {
  kNone = 0,
  kNotMatched,  // camera frames kept coming without a match for t_grace
  kSilent,      // no camera frame at all for t_silent
};

struct SearchOutput {
  Mode mode = Mode::TRACKING;
  bool reacquired = false;            // SEARCH/GIVE_UP -> TRACKING this tick
  LossCause lost = LossCause::kNone;  // TRACKING -> SEARCH this tick, and why
  float lost_after = 0.0f;            // [s] since the last match when it happened
  bool target_switched = false;       // the search plan changed goal this tick
  bool clamped = false;               // loss point was outside the window and clamped (warn)
  bool path_valid = false;
  PathView path;                      // odom frame, from the robot; yaw = camera heading plan
  Vec2 target;                        // odom: where the plan expects to see the leader
  int8_t target_heading = -1;         // most likely heading at target (-1 = stopped)
  Vec2 intercept;                     // odom: the forecast point the plan heads for
  float p_detect = 0.0f;              // the plan's detection probability over the horizon
  float out_of_window = 0.0f;
  float dropped_mass = 0.0f;          // DROP (or REDIRECT without an open h+-1) this tick
  float time_since_loss = 0.0f;
};

// Per-stage time of the last step() in microseconds (profiling, off unless enabled).
enum Stage : int {
  kStShift, kStRaster, kStEdges, kStDiffuse, kStMove, kStObserve, kStForecast,
  kStDijkstra, kStCoverage, kStPath, kNumStages
};

}  // namespace leader_search
