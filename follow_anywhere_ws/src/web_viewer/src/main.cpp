// web_viewer: serves www/ over HTTP and streams topics to the browser over a
// WebSocket on the same port. Subscriptions are made on demand, when the
// first browser asks for a topic, and dropped when the last one leaves.
//
// Browser -> server (text JSON):
//   {"op":"sub","topic":"/x"}   {"op":"unsub","topic":"/x"}
//   optional in sub: "hz":n      max rate of this stream, 0 = every message
//                    "pair":"/y" (images) only send the image whose header
//                                stamp equals a message on /y, "" = unpair
//   {"op":"calibrate","track_id":7}   {"op":"clear_leader"}
//   {"op":"record_start"}   {"op":"record_stop","title":"first_follow",
//     "collision":-1,"wrong_leader":0,"leader_in_sight":1,"notes":"..."}
//     (answers for the evaluation report: -1 = not answered, 0 = no, 1 = yes)
//   {"op":"mark_event","event_type":"collision|wrong_leader","note":"..."}
//   {"op":"navigation_start"}   {"op":"navigation_stop"}
//   {"op":"los","enabled":0|1}   (only while navigation is off and no bag records)
// Server -> browser:
//   text   {"op":"hello","defaults":[...]}
//   text   {"op":"topics","topics":[["/x","pkg/msg/T"],...]}
//   text   {"op":"subscribed","topic":"/x","type":"...","kind":"image|cloud|json"}
//   text   {"op":"msg","topic":"/x","data":{...}}           (kind json)
//   text   {"op":"error","topic":"/x","error":"..."}
//   text   {"op":"result","success":true,"message":"..."}   (calibrate, clear_leader)
//   text   {"op":"mark_result","success":true,"message":"..."}   (mark_event)
//   text   {"op":"recording","state":"idle|starting|recording|finishing|saving","name":"...","elapsed":s,"error":"..."}
//   text   {"op":"navigation","state":"off|on|stopping","error":"..."}
//   text   {"op":"los","enabled":true|false}
//   binary [u8 kind][u8 0][u16le topic_len][topic][pad to 4][payload]
//          kind 1 = JPEG, 2 = PNG, 3 = float32 x,y,z,intensity points
//          kind 1 and 2 start the payload with [u32 sec][u32 nanosec] of the
//          image header stamp

#include <atomic>
#include <chrono>
#include <cctype>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <thread>

#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <ament_index_cpp/get_package_share_path.hpp>
#include <follow_anywhere_interfaces/srv/evaluation_finish_run.hpp>
#include <follow_anywhere_interfaces/srv/evaluation_mark_event.hpp>
#include <follow_anywhere_interfaces/srv/perception_calibrate_leader.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/transform_listener.hpp>

#include "encoders.hpp"
#include "msg_json.hpp"
#include "server.hpp"

using namespace std::chrono_literals;

extern char ** environ;

namespace web_viewer
{

namespace
{

constexpr auto RECORDER_STOP_TIMEOUT = 15s;
constexpr auto EVALUATION_FINISH_TIMEOUT = 3s;
constexpr auto NAVIGATION_STOP_TIMEOUT = 5s;
constexpr auto EVALUATION_START_TIMEOUT = 20s;
constexpr auto EVALUATION_STOP_TIMEOUT = 5s;

// Reads a string or number field from the flat JSON objects the browser sends.
std::string json_field(const std::string & js, const std::string & key)
{
  auto k = js.find("\"" + key + "\"");
  if (k == std::string::npos) {return {};}
  auto c = js.find(':', k);
  if (c == std::string::npos) {return {};}
  size_t i = js.find_first_not_of(" \t\r\n", c + 1);
  if (i == std::string::npos) {return {};}
  std::string v;
  if (js[i] == '"') {
    for (++i; i < js.size() && js[i] != '"'; ++i) {
      if (js[i] == '\\' && i + 1 < js.size()) {++i;}
      v += js[i];
    }
  } else {
    for (; i < js.size() && js[i] != ',' && js[i] != '}'; ++i) {v += js[i];}
  }
  return v;
}

bool has_field(const std::string & js, const std::string & key)
{
  return js.find("\"" + key + "\"") != std::string::npos;
}

// Header stamp of a message that starts with std_msgs/Header, read straight
// from the CDR bytes (4 byte encapsulation, then int32 sec, uint32 nanosec),
// as sec << 32 | nanosec. 0 when the message is too short.
uint64_t header_stamp(const rclcpp::SerializedMessage & raw)
{
  const auto & m = raw.get_rcl_serialized_message();
  if (m.buffer_length < 12) {return 0;}
  uint32_t sec, nsec;
  std::memcpy(&sec, m.buffer + 4, 4);
  std::memcpy(&nsec, m.buffer + 8, 4);
  if (!(m.buffer[1] & 1)) {  // big endian CDR
    sec = __builtin_bswap32(sec);
    nsec = __builtin_bswap32(nsec);
  }
  return (static_cast<uint64_t>(sec) << 32) | nsec;
}

Payload text(std::string s) {return std::make_shared<const std::string>(std::move(s));}

Payload binary_frame(
  uint8_t kind, const std::string & topic, const void * data, size_t size, uint64_t stamp = 0)
{
  size_t head = 4 + topic.size();
  size_t pad = (4 - head % 4) % 4;
  auto out = std::make_shared<std::string>();
  out->reserve(head + pad + 8 + size);
  out->push_back(static_cast<char>(kind));
  out->push_back(0);
  out->push_back(static_cast<char>(topic.size() & 0xff));
  out->push_back(static_cast<char>((topic.size() >> 8) & 0xff));
  out->append(topic);
  out->append(pad, '\0');
  if (kind == 1 || kind == 2) {
    uint32_t t[2] = {static_cast<uint32_t>(stamp >> 32), static_cast<uint32_t>(stamp)};
    out->append(reinterpret_cast<const char *>(t), sizeof(t));
  }
  out->append(static_cast<const char *>(data), size);
  return out;
}

enum class Kind { Image, Compressed, Cloud, Scan, Json };

Kind kind_of(const std::string & type)
{
  if (type == "sensor_msgs/msg/Image") {return Kind::Image;}
  if (type == "sensor_msgs/msg/CompressedImage") {return Kind::Compressed;}
  if (type == "sensor_msgs/msg/PointCloud2") {return Kind::Cloud;}
  if (type == "sensor_msgs/msg/LaserScan") {return Kind::Scan;}
  return Kind::Json;
}

const char * kind_name(Kind k)
{
  switch (k) {
    case Kind::Image: case Kind::Compressed: return "image";
    case Kind::Cloud: case Kind::Scan: return "cloud";
    default: return "json";
  }
}

std::string clean_title(std::string title)
{
  for (auto & c : title) {
    if (!std::isalnum(static_cast<unsigned char>(c)) && c != '_' && c != '-') {c = '_';}
  }
  return title.empty() ? "bag" : title;
}

int8_t answer_field(const std::string & js, const std::string & key)
{
  auto v = json_field(js, key);
  return v.empty() ? -1 : static_cast<int8_t>(std::strtol(v.c_str(), nullptr, 10));
}

bool write_text_file(const std::filesystem::path & path, const std::string & content)
{
  std::ofstream file(path);
  file << content;
  return static_cast<bool>(file);
}

std::filesystem::path free_path(const std::filesystem::path & dir, const std::string & name)
{
  auto path = dir / name;
  for (int i = 2; std::filesystem::exists(path); ++i) {
    path = dir / (name + "_" + std::to_string(i));
  }
  return path;
}

int spawn_process_group(std::vector<std::string> args, pid_t & pid)
{
  std::vector<char *> argv;
  for (auto & a : args) {argv.push_back(a.data());}
  argv.push_back(nullptr);
  posix_spawnattr_t attr;
  posix_spawnattr_init(&attr);
  posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETPGROUP);
  posix_spawnattr_setpgroup(&attr, 0);
  posix_spawn_file_actions_t files;
  posix_spawn_file_actions_init(&files);
  posix_spawn_file_actions_addopen(&files, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
  int err = posix_spawnp(&pid, argv[0], &files, &attr, argv.data(), environ);
  posix_spawn_file_actions_destroy(&files);
  posix_spawnattr_destroy(&attr);
  return err;
}

std::string exit_reason(int status)
{
  return WIFSIGNALED(status) ? "signal " + std::to_string(WTERMSIG(status)) :
    "exit code " + std::to_string(WEXITSTATUS(status));
}

}  // namespace

class WebViewer : public rclcpp::Node
{
public:
  WebViewer()
  : Node("web_viewer")
  {
    auto address = declare_parameter<std::string>("address", "0.0.0.0");
    auto port = declare_parameter<int>("port", 8080);
    auto www = declare_parameter<std::string>("www_root", "");
    image_hz_ = declare_parameter<double>("image_hz", 15.0);
    cloud_hz_ = declare_parameter<double>("cloud_hz", 10.0);
    // Clouds in another frame are moved into this one with TF ("" = draw each in its own frame).
    cloud_frame_ = declare_parameter<std::string>("cloud_frame", "base_link");
    json_hz_ = declare_parameter<double>("json_hz", 10.0);
    max_points_ = declare_parameter<int>("max_points", 40000);
    max_array_ = declare_parameter<int>("max_array", 64);
    pair_buffer_ = declare_parameter<int>("pair_buffer", 30);
    img_opt_.jpeg_quality = declare_parameter<int>("jpeg_quality", 50);
    img_opt_.max_width = declare_parameter<int>("max_width", 640);
    img_opt_.depth_max_m = declare_parameter<double>("depth_max_m", 6.0);
    defaults_ = declare_parameter<std::vector<std::string>>(
      "default_topics",
      {"/camera/camera/color/image_raw", "/utlidar/cloud_base", "/sportmodestate"});
    bag_directory_ = declare_parameter<std::string>("bag_directory", WEB_VIEWER_BAG_DIR);
    record_regex_ = declare_parameter<std::string>(
      "record_regex",
      "^/camera/camera/color/image_raw/compressed$|"
      "^/camera/camera/aligned_depth_to_color/image_raw/compressedDepth$|"
      "^/camera/camera/(color|aligned_depth_to_color)/camera_info$|"
      "^/perception/.*|^/evaluation/.*|^/utlidar/(robot_odom|cloud_base)$|^/sportmodestate$|"
      "^/tf_static$|^/rosout$|^/api/sport/request$|^/web_viewer/debug$|"
      "^/search/(path|mode|target|markers)$");

    if (www.empty()) {
      www = (ament_index_cpp::get_package_share_path("web_viewer") / "www").string();
    }

    ServerCallbacks cb;
    cb.on_open = [this](const SessionPtr & s) {on_open(s);};
    cb.on_text = [this](const SessionPtr & s, const std::string & m) {on_text(s, m);};
    cb.on_close = [this](const SessionPtr & s) {on_close(s);};
    calibrate_client_ = create_client<follow_anywhere_interfaces::srv::PerceptionCalibrateLeader>(
      "/perception/calibrate_leader");
    clear_client_ = create_client<std_srvs::srv::Trigger>("/perception/clear_leader");
    start_run_client_ = create_client<std_srvs::srv::Trigger>("/evaluation/start_run");
    finish_run_client_ = create_client<follow_anywhere_interfaces::srv::EvaluationFinishRun>(
      "/evaluation/finish_run");
    mark_event_client_ = create_client<follow_anywhere_interfaces::srv::EvaluationMarkEvent>(
      "/evaluation/mark_event");
    tf_buffer_ = std::make_unique<tf2_ros::Buffer>(get_clock());
    tf_listener_ = std::make_unique<tf2_ros::TransformListener>(*tf_buffer_);
    // Output topics
    debug_pub_ = create_publisher<std_msgs::msg::String>("/web_viewer/debug", 10);

    server_ = std::make_unique<Server>(address, static_cast<uint16_t>(port), www, cb);
    server_->start();

    topics_timer_ = create_wall_timer(2s, [this] {refresh_topics(false);});
    RCLCPP_INFO(get_logger(), "web_viewer on http://%s:%ld (files from %s)",
      address.c_str(), port, www.c_str());
  }

  ~WebViewer() override
  {
    {
      std::lock_guard<std::mutex> lk(record_mtx_);
      if (record_state_ == "recording" || record_state_ == "finishing") {signal_recorder_stop();}
    }
    if (recorder_thread_.joinable()) {recorder_thread_.join();}
    {
      std::lock_guard<std::mutex> lk(record_mtx_);
      if (record_state_ == "starting") {record_state_ = "idle";}
    }
    if (evaluation_start_thread_.joinable()) {evaluation_start_thread_.join();}
    stop_evaluation_node();
    {
      std::lock_guard<std::mutex> lk(navigation_mtx_);
      if (navigation_state_ == "on") {signal_navigation_stop();}
    }
    if (navigation_thread_.joinable()) {navigation_thread_.join();}
    server_->stop();
  }

private:
  struct Stream
  {
    std::string topic, type;
    Kind kind;
    rclcpp::CallbackGroup::SharedPtr group;
    rclcpp::GenericSubscription::SharedPtr sub;
    std::unique_ptr<MsgToJson> json;
    std::map<uint64_t, std::weak_ptr<WsSession>> clients;
    std::chrono::steady_clock::time_point last{};
    bool warned = false;
    double hz = -1;  // < 0: the default of its kind
    // Paired image stream: images wait here until a message on `pair` has
    // the same stamp. Guarded by pair_mtx (and mtx_ when written).
    std::mutex pair_mtx;
    std::string pair;
    std::deque<std::pair<uint64_t, std::shared_ptr<const rclcpp::SerializedMessage>>> held;
  };

  // ------------------------------------------------------------ sessions

  void on_open(const SessionPtr & s)
  {
    std::string hello = "{\"op\":\"hello\",\"defaults\":[";
    for (size_t i = 0; i < defaults_.size(); ++i) {
      if (i) {hello += ',';}
      json_escape(hello, defaults_[i]);
    }
    hello += "]}";
    s->send(text(hello), false, false);
    {
      std::lock_guard<std::mutex> lk(mtx_);
      sessions_[s->id()] = s;
    }
    refresh_topics(true, s);
    s->send(recording_state(), false, false);
    s->send(navigation_state(), false, false);
    s->send(los_state(), false, false);
  }

  void on_close(const SessionPtr & s)
  {
    std::lock_guard<std::mutex> lk(mtx_);
    sessions_.erase(s->id());
    for (auto it = streams_.begin(); it != streams_.end(); ) {
      it->second->clients.erase(s->id());
      it = it->second->clients.empty() ? streams_.erase(it) : std::next(it);
    }
  }

  void on_text(const SessionPtr & s, const std::string & msg)
  {
    auto op = json_field(msg, "op");
    if (op == "calibrate") {
      auto id = json_field(msg, "track_id");
      calibrate(s, id.empty() ? -1 : static_cast<int32_t>(std::strtol(id.c_str(), nullptr, 10)));
      return;
    }
    if (op == "clear_leader") {
      clear_leader(s);
      return;
    }
    if (op == "record_start") {
      start_recording();
      return;
    }
    if (op == "record_stop") {
      auto req = std::make_shared<follow_anywhere_interfaces::srv::EvaluationFinishRun::Request>();
      req->collision = answer_field(msg, "collision");
      req->wrong_leader = answer_field(msg, "wrong_leader");
      req->leader_in_sight_at_end = answer_field(msg, "leader_in_sight");
      req->notes = json_field(msg, "notes");
      stop_recording(json_field(msg, "title"), req);
      return;
    }
    if (op == "mark_event") {
      mark_event(s, json_field(msg, "event_type"), json_field(msg, "note"));
      return;
    }
    if (op == "navigation_start") {
      start_navigation();
      return;
    }
    if (op == "navigation_stop") {
      stop_navigation();
      return;
    }
    if (op == "los") {
      set_los(json_field(msg, "enabled") == "1");
      return;
    }
    auto topic = json_field(msg, "topic");
    if (topic.empty()) {return;}
    if (op == "sub") {
      std::optional<double> hz;
      std::optional<std::string> pair;
      if (has_field(msg, "hz")) {hz = std::strtod(json_field(msg, "hz").c_str(), nullptr);}
      if (has_field(msg, "pair")) {pair = json_field(msg, "pair");}
      subscribe(s, topic, hz, pair);
    } else if (op == "unsub") {
      std::lock_guard<std::mutex> lk(mtx_);
      auto it = streams_.find(topic);
      if (it != streams_.end()) {
        it->second->clients.erase(s->id());
        if (it->second->clients.empty()) {streams_.erase(it);}
      }
    }
  }

  void send_error(const SessionPtr & s, const std::string & topic, const std::string & err)
  {
    std::string m = "{\"op\":\"error\",\"topic\":";
    json_escape(m, topic);
    m += ",\"error\":";
    json_escape(m, err);
    m += '}';
    s->send(text(m), false, false);
  }

  // ------------------------------------------------------------ services

  void calibrate(const SessionPtr & s, int32_t track_id)
  {
    using Srv = follow_anywhere_interfaces::srv::PerceptionCalibrateLeader;
    if (!calibrate_client_->service_is_ready()) {
      send_result(s, false, "/perception/calibrate_leader is not available");
      return;
    }
    auto req = std::make_shared<Srv::Request>();
    req->track_id = track_id;
    std::weak_ptr<WsSession> weak = s;
    calibrate_client_->async_send_request(req, [this, weak](rclcpp::Client<Srv>::SharedFuture f) {
        if (auto sp = weak.lock()) {send_result(sp, f.get()->success, f.get()->message);}
      });
  }

  void clear_leader(const SessionPtr & s)
  {
    using Srv = std_srvs::srv::Trigger;
    if (!clear_client_->service_is_ready()) {
      send_result(s, false, "/perception/clear_leader is not available");
      return;
    }
    std::weak_ptr<WsSession> weak = s;
    clear_client_->async_send_request(std::make_shared<Srv::Request>(),
      [this, weak](rclcpp::Client<Srv>::SharedFuture f) {
        if (auto sp = weak.lock()) {send_result(sp, f.get()->success, f.get()->message);}
      });
  }

  void mark_event(const SessionPtr & s, const std::string & event_type, const std::string & note)
  {
    using Srv = follow_anywhere_interfaces::srv::EvaluationMarkEvent;
    if (!mark_event_client_->service_is_ready()) {
      send_result(s, false, "/evaluation/mark_event is not available", "mark_result");
      return;
    }
    auto req = std::make_shared<Srv::Request>();
    req->event_type = event_type;
    req->note = note;
    std::weak_ptr<WsSession> weak = s;
    mark_event_client_->async_send_request(req, [this, weak](rclcpp::Client<Srv>::SharedFuture f) {
        if (auto sp = weak.lock()) {send_result(sp, f.get()->success, f.get()->message, "mark_result");}
      });
  }

  void send_result(
    const SessionPtr & s, bool success, const std::string & message, const std::string & op = "result")
  {
    std::string m = "{\"op\":\"" + op + "\",\"success\":";
    m += success ? "true" : "false";
    m += ",\"message\":";
    json_escape(m, message);
    m += '}';
    s->send(text(m), false, false);
  }

  // ----------------------------------------------------------- recording

  void start_recording()
  {
    {
      std::lock_guard<std::mutex> lk(record_mtx_);
      if (record_state_ != "idle") {return;}
    }
    if (evaluation_start_thread_.joinable()) {evaluation_start_thread_.join();}
    auto missing = missing_camera_images();
    if (!missing.empty()) {
      refuse_recording("BagRecorder", "no compressed camera images (" + missing + "): camera not running or "
        "ros-jazzy-image-transport-plugins not installed, not recording");
      return;
    }
    if (start_run_client_->service_is_ready()) {
      start_bag();
      return;
    }
    std::string error;
    {
      std::lock_guard<std::mutex> lk(record_mtx_);
      if (record_state_ != "idle") {return;}
      error = spawn_evaluation_node();
      if (error.empty()) {
        record_state_ = "starting";
        record_error_.clear();
        record_start_ = std::chrono::steady_clock::now();
        evaluation_start_thread_ = std::thread([this] {wait_for_evaluation_node();});
      }
    }
    if (!error.empty()) {
      refuse_recording("EvaluationReport", error);
      return;
    }
    broadcast(recording_state());
  }

  std::string missing_camera_images()
  {
    auto topics = get_topic_names_and_types();
    std::string missing;
    for (std::string topic : {"/camera/camera/color/image_raw/compressed",
        "/camera/camera/aligned_depth_to_color/image_raw/compressedDepth"})
    {
      if (!topics.count(topic)) {missing += (missing.empty() ? "" : ", ") + topic;}
    }
    return missing;
  }

  void refuse_recording(const std::string & area, const std::string & error)
  {
    {
      std::lock_guard<std::mutex> lk(record_mtx_);
      record_error_ = error;
    }
    report_error(area, error);
    broadcast(recording_state());
  }

  std::string spawn_evaluation_node()
  {
    int status = 0;
    if (evaluation_pid_ > 0 && waitpid(evaluation_pid_, &status, WNOHANG) == 0) {return "";}
    pid_t pid;
    int err = spawn_process_group({"ros2", "run", "perception", "evaluation_node"}, pid);
    if (err != 0) {
      evaluation_pid_ = -1;
      return std::string("cannot start evaluation_node: ") + std::strerror(err) + ", not recording";
    }
    evaluation_pid_ = pid;
    RCLCPP_INFO(get_logger(), "evaluation_node started for the recording");
    return "";
  }

  void wait_for_evaluation_node()
  {
    auto deadline = std::chrono::steady_clock::now() + EVALUATION_START_TIMEOUT;
    bool ready = false;
    while (!ready && std::chrono::steady_clock::now() < deadline) {
      {
        std::lock_guard<std::mutex> lk(record_mtx_);
        if (record_state_ != "starting") {return;}
      }
      ready = start_run_client_->wait_for_service(500ms);
    }
    if (ready) {
      start_bag();
      return;
    }
    {
      std::lock_guard<std::mutex> lk(record_mtx_);
      if (record_state_ != "starting") {return;}
      record_state_ = "idle";
    }
    refuse_recording("EvaluationReport", "evaluation_node did not start within " +
      std::to_string(EVALUATION_START_TIMEOUT.count()) + " s, not recording");
  }

  void stop_evaluation_node()
  {
    if (evaluation_pid_ <= 0) {return;}
    kill(-evaluation_pid_, SIGINT);
    int status = 0;
    auto deadline = std::chrono::steady_clock::now() + EVALUATION_STOP_TIMEOUT;
    while (waitpid(evaluation_pid_, &status, WNOHANG) == 0 && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(100ms);
    }
    if (waitpid(evaluation_pid_, &status, WNOHANG) == 0) {
      kill(-evaluation_pid_, SIGKILL);
      waitpid(evaluation_pid_, &status, 0);
    }
    evaluation_pid_ = -1;
  }

  void start_bag()
  {
    std::string error;
    {
      std::lock_guard<std::mutex> lk(record_mtx_);
      if (record_state_ != "idle" && record_state_ != "starting") {return;}
      if (recorder_thread_.joinable()) {recorder_thread_.join();}

      char stamp[16];
      auto now = std::time(nullptr);
      std::strftime(stamp, sizeof(stamp), "%m%d_%H%M", std::localtime(&now));
      std::error_code ec;
      std::filesystem::create_directories(bag_directory_, ec);
      auto path = free_path(bag_directory_, "recording_" + los_tag() + "_" + stamp);

      pid_t pid;
      int err = spawn_process_group({"ros2", "bag", "record", "-o", path.string(),
          "--regex", record_regex_, "--disable-keyboard-controls"}, pid);

      if (err != 0) {
        error = std::string("cannot start ros2 bag record: ") + std::strerror(err);
        record_error_ = error;
        record_state_ = "idle";
      } else {
        recorder_pid_ = pid;
        record_path_ = path;
        record_stamp_ = stamp;
        record_name_ = path.filename().string();
        record_title_.clear();
        record_error_.clear();
        record_start_ = std::chrono::steady_clock::now();
        record_state_ = "recording";
        recorder_thread_ = std::thread([this, pid] {wait_for_recorder(pid);});
        RCLCPP_INFO(get_logger(), "recording bag to %s", path.c_str());
      }
    }
    if (!error.empty()) {
      report_error("BagRecorder", error);
    } else {
      start_evaluation_run();
    }
    broadcast(recording_state());
  }

  void start_evaluation_run()
  {
    if (!start_run_client_->service_is_ready()) {
      report_error("EvaluationReport", "/evaluation/start_run not available, bag recorded without a report");
      return;
    }
    start_run_client_->async_send_request(std::make_shared<std_srvs::srv::Trigger::Request>());
  }

  void stop_recording(
    const std::string & title,
    const follow_anywhere_interfaces::srv::EvaluationFinishRun::Request::SharedPtr & answers)
  {
    using Srv = follow_anywhere_interfaces::srv::EvaluationFinishRun;
    bool evaluation_ready = finish_run_client_->service_is_ready();
    {
      std::lock_guard<std::mutex> lk(record_mtx_);
      if (record_state_ != "recording") {return;}
      record_title_ = clean_title(title);
      report_json_.clear();
      report_markdown_.clear();
      if (evaluation_ready) {
        record_state_ = "finishing";
        record_stop_ = std::chrono::steady_clock::now();
      } else {
        signal_recorder_stop();
      }
    }
    if (evaluation_ready) {
      finish_run_client_->async_send_request(answers, [this](rclcpp::Client<Srv>::SharedFuture f) {
          {
            std::lock_guard<std::mutex> lk(record_mtx_);
            if (record_state_ != "finishing") {return;}
            if (f.get()->success) {
              report_json_ = f.get()->report_json;
              report_markdown_ = f.get()->report_markdown;
            }
            signal_recorder_stop();
          }
          broadcast(recording_state());
        });
    } else {
      report_error("EvaluationReport", "/evaluation/finish_run not available, bag saved without a report");
    }
    broadcast(recording_state());
  }

  void signal_recorder_stop()
  {
    record_state_ = "saving";
    record_stop_ = std::chrono::steady_clock::now();
    kill(-recorder_pid_, SIGINT);
    kill(-recorder_pid_, SIGCONT);
  }

  void wait_for_recorder(pid_t pid)
  {
    int status = 0;
    bool killed = false;
    while (waitpid(pid, &status, WNOHANG) == 0) {
      std::this_thread::sleep_for(100ms);
      bool finish_timed_out = false;
      {
        std::lock_guard<std::mutex> lk(record_mtx_);
        auto waited = std::chrono::steady_clock::now() - record_stop_;
        if (record_state_ == "finishing" && waited > EVALUATION_FINISH_TIMEOUT) {
          signal_recorder_stop();
          finish_timed_out = true;
        } else if (record_state_ == "saving" && waited > RECORDER_STOP_TIMEOUT) {
          kill(-pid, SIGKILL);
          killed = true;
        }
      }
      if (finish_timed_out) {
        report_error("EvaluationReport", "/evaluation/finish_run did not answer within " +
          std::to_string(EVALUATION_FINISH_TIMEOUT.count()) + " s, bag saved without a report");
        broadcast(recording_state());
      }
    }
    std::string error;
    {
      std::lock_guard<std::mutex> lk(record_mtx_);
      if (killed) {
        error = "ros2 bag record did not stop within " +
          std::to_string(RECORDER_STOP_TIMEOUT.count()) + " s and was killed, bag left as " +
          record_name_ + " (repair with ros2 bag reindex)";
      } else if (record_state_ != "saving") {
        error = "ros2 bag record stopped by itself (" + exit_reason(status) +
          "), bag left as " + record_name_;
      } else if (!std::filesystem::exists(record_path_ / "metadata.yaml")) {
        error = "bag was not finalised, no metadata.yaml in " + record_name_;
      } else if (!record_title_.empty()) {
        auto target = free_path(bag_directory_, record_title_ + "_" + los_tag() + "_" + record_stamp_);
        std::error_code ec;
        std::filesystem::rename(record_path_, target, ec);
        if (ec) {
          error = "cannot rename " + record_name_ + ": " + ec.message();
        } else {
          record_name_ = target.filename().string();
        }
      }
      auto bag_folder = std::filesystem::path(bag_directory_) / record_name_;
      if (!report_json_.empty() && std::filesystem::exists(bag_folder)) {
        bool written = write_text_file(bag_folder / "evaluation_report.json", report_json_) &&
          write_text_file(bag_folder / "evaluation_report.md", report_markdown_);
        if (!written && error.empty()) {error = "cannot write the evaluation report into " + record_name_;}
      }
      record_state_ = "idle";
      record_error_ = error;
      recorder_pid_ = -1;
      if (error.empty()) {RCLCPP_INFO(get_logger(), "saved bag %s", record_name_.c_str());}
    }
    if (!error.empty()) {report_error("BagRecorder", error);}
    broadcast(recording_state());
  }

  void report_error(const std::string & area, const std::string & error)
  {
    RCLCPP_ERROR(get_logger(), "%s: %s", area.c_str(), error.c_str());
    std_msgs::msg::String m;
    m.data = area + ": " + error;
    if (rclcpp::ok()) {debug_pub_->publish(m);}
  }

  Payload recording_state()
  {
    std::lock_guard<std::mutex> lk(record_mtx_);
    auto elapsed = record_state_ == "idle" ? 0.0 :
      std::chrono::duration<double>(std::chrono::steady_clock::now() - record_start_).count();
    std::string m = "{\"op\":\"recording\",\"state\":\"" + record_state_ + "\",\"name\":";
    json_escape(m, record_name_);
    m += ",\"elapsed\":" + std::to_string(elapsed) + ",\"error\":";
    json_escape(m, record_error_);
    m += '}';
    return text(std::move(m));
  }

  void broadcast(const Payload & p)
  {
    std::vector<SessionPtr> targets;
    {
      std::lock_guard<std::mutex> lk(mtx_);
      for (auto & [id, w] : sessions_) {
        if (auto s = w.lock()) {targets.push_back(s);}
      }
    }
    for (auto & s : targets) {s->send(p, false, false);}
  }

  // ---------------------------------------------------------- navigation

  void start_navigation()
  {
    std::string error;
    std::thread finished;
    {
      std::lock_guard<std::mutex> lk(navigation_mtx_);
      if (navigation_state_ != "off") {return;}
      finished = std::move(navigation_thread_);
      pid_t pid;
      int err = spawn_process_group({"ros2", "run", "navigation_cpp", "follow_leader_cpp", "--ros-args",
          "-p", los_enabled_ ? "los_enabled:=true" : "los_enabled:=false"}, pid);
      if (err != 0) {
        error = std::string("cannot start navigation: ") + std::strerror(err);
        navigation_error_ = error;
      } else {
        navigation_pid_ = pid;
        navigation_error_.clear();
        navigation_state_ = "on";
        navigation_thread_ = std::thread([this, pid] {wait_for_navigation(pid);});
        RCLCPP_INFO(get_logger(), "navigation started");
      }
    }
    if (finished.joinable()) {finished.join();}
    if (!error.empty()) {report_error("Navigation", error);}
    broadcast(navigation_state());
  }

  void stop_navigation()
  {
    {
      std::lock_guard<std::mutex> lk(navigation_mtx_);
      if (navigation_state_ != "on") {return;}
      signal_navigation_stop();
    }
    broadcast(navigation_state());
  }

  void signal_navigation_stop()
  {
    navigation_state_ = "stopping";
    navigation_stop_ = std::chrono::steady_clock::now();
    kill(-navigation_pid_, SIGINT);
    kill(-navigation_pid_, SIGCONT);
  }

  void wait_for_navigation(pid_t pid)
  {
    int status = 0;
    while (waitpid(pid, &status, WNOHANG) == 0) {
      std::this_thread::sleep_for(100ms);
      std::lock_guard<std::mutex> lk(navigation_mtx_);
      auto waited = std::chrono::steady_clock::now() - navigation_stop_;
      if (navigation_state_ == "stopping" && waited > NAVIGATION_STOP_TIMEOUT) {kill(-pid, SIGKILL);}
    }
    std::string error;
    {
      std::lock_guard<std::mutex> lk(navigation_mtx_);
      if (navigation_state_ != "stopping") {
        error = "navigation stopped by itself (" + exit_reason(status) + ")";
      }
      navigation_state_ = "off";
      navigation_error_ = error;
      navigation_pid_ = -1;
      if (error.empty()) {RCLCPP_INFO(get_logger(), "navigation stopped");}
    }
    if (!error.empty()) {report_error("Navigation", error);}
    broadcast(navigation_state());
  }

  void set_los(bool enabled)
  {
    {
      std::scoped_lock lk(navigation_mtx_, record_mtx_);
      if (navigation_state_ != "off" || record_state_ != "idle") {return;}
      los_enabled_ = enabled;
      RCLCPP_INFO(get_logger(), "LOS %s for the next navigation run", enabled ? "on" : "off");
    }
    broadcast(los_state());
  }

  std::string los_tag()
  {
    return los_enabled_ ? "LOSon" : "LOSoff";
  }

  Payload los_state()
  {
    return text(std::string("{\"op\":\"los\",\"enabled\":") + (los_enabled_ ? "true" : "false") + "}");
  }

  Payload navigation_state()
  {
    std::lock_guard<std::mutex> lk(navigation_mtx_);
    std::string m = "{\"op\":\"navigation\",\"state\":\"" + navigation_state_ + "\",\"error\":";
    json_escape(m, navigation_error_);
    m += '}';
    return text(std::move(m));
  }

  // ------------------------------------------------------- subscriptions

  void subscribe(
    const SessionPtr & s, const std::string & topic, std::optional<double> hz,
    std::optional<std::string> pair)
  {
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = streams_.find(topic);
    if (it == streams_.end()) {
      auto types = get_topic_names_and_types();
      auto t = types.find(topic);
      if (t == types.end() || t->second.empty()) {
        send_error(s, topic, "topic not found");
        return;
      }
      auto st = std::make_shared<Stream>();
      st->topic = topic;
      st->type = t->second.front();
      st->kind = kind_of(st->type);
      try {
        if (st->kind == Kind::Json) {st->json = std::make_unique<MsgToJson>(st->type);}
        std::weak_ptr<Stream> weak = st;
        rclcpp::SubscriptionOptions opts;
        st->group = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        opts.callback_group = st->group;
        st->sub = create_generic_subscription(topic, st->type, rclcpp::SensorDataQoS(),
          [this, weak](std::shared_ptr<const rclcpp::SerializedMessage> m) {
            if (auto sp = weak.lock()) {on_message(*sp, m);}
          }, opts);
      } catch (const std::exception & e) {
        send_error(s, topic, std::string("cannot subscribe: ") + e.what());
        return;
      }
      RCLCPP_INFO(get_logger(), "streaming %s [%s]", topic.c_str(), st->type.c_str());
      it = streams_.emplace(topic, st).first;
    }
    auto & st = *it->second;
    st.clients[s->id()] = s;
    if (hz) {st.hz = *hz;}
    if (pair && (st.kind == Kind::Image || st.kind == Kind::Compressed)) {
      std::lock_guard<std::mutex> plk(st.pair_mtx);
      st.pair = *pair;
      st.held.clear();
    }

    std::string m = "{\"op\":\"subscribed\",\"topic\":";
    json_escape(m, topic);
    m += ",\"type\":";
    json_escape(m, it->second->type);
    m += ",\"kind\":\"";
    m += kind_name(it->second->kind);
    m += "\"}";
    s->send(text(m), false, false);
  }

  void on_message(Stream & st, const std::shared_ptr<const rclcpp::SerializedMessage> & raw)
  {
    {
      std::lock_guard<std::mutex> plk(st.pair_mtx);
      if (!st.pair.empty()) {
        st.held.emplace_back(header_stamp(*raw), raw);
        while (st.held.size() > static_cast<size_t>(pair_buffer_)) {st.held.pop_front();}
        return;
      }
    }

    double hz = st.hz >= 0 ? st.hz : st.kind == Kind::Json ? json_hz_ :
      (st.kind == Kind::Cloud || st.kind == Kind::Scan) ? cloud_hz_ : image_hz_;
    auto now = std::chrono::steady_clock::now();
    if (hz > 0 && now - st.last < std::chrono::duration<double>(1.0 / hz)) {return;}
    st.last = now;

    send_paired_images(st.topic, header_stamp(*raw));
    publish(st, *raw);
  }

  // Images paired to `topic` that have this stamp are sent now, so they reach
  // the browser just before the message they belong to.
  void send_paired_images(const std::string & topic, uint64_t stamp)
  {
    std::vector<std::shared_ptr<Stream>> paired;
    {
      std::lock_guard<std::mutex> lk(mtx_);
      for (auto & [name, st] : streams_) {
        if (st->pair == topic) {paired.push_back(st);}
      }
    }
    for (auto & st : paired) {
      std::shared_ptr<const rclcpp::SerializedMessage> image;
      {
        std::lock_guard<std::mutex> plk(st->pair_mtx);
        auto & held = st->held;
        for (auto it = held.begin(); it != held.end(); ++it) {
          if (it->first == stamp) {
            image = it->second;
            held.erase(held.begin(), std::next(it));
            break;
          }
        }
      }
      if (image) {publish(*st, *image);}
    }
  }

  void publish(Stream & st, const rclcpp::SerializedMessage & raw)
  {
    std::vector<SessionPtr> clients;
    {
      std::lock_guard<std::mutex> lk(mtx_);
      for (auto & [id, w] : st.clients) {
        if (auto s = w.lock()) {clients.push_back(s);}
      }
    }
    if (clients.empty()) {return;}

    Payload out;
    bool is_binary = true;
    try {
      switch (st.kind) {
        case Kind::Image: {
            sensor_msgs::msg::Image img;
            image_ser_.deserialize_message(&raw, &img);
            auto jpg = encode_image(img, img_opt_);
            if (jpg.empty()) {
              warn_once(st, clients, "unsupported image encoding '" + img.encoding + "'");
              return;
            }
            out = binary_frame(1, st.topic, jpg.data(), jpg.size(), header_stamp(raw));
            break;
          }
        case Kind::Compressed: {
            sensor_msgs::msg::CompressedImage img;
            compressed_ser_.deserialize_message(&raw, &img);
            if (img.format.find("compressedDepth") != std::string::npos) {
              warn_once(st, clients, "compressedDepth can't be shown, use the raw depth topic");
              return;
            }
            uint8_t k = img.format.find("png") != std::string::npos ? 2 : 1;
            out = binary_frame(k, st.topic, img.data.data(), img.data.size(), header_stamp(raw));
            break;
          }
        case Kind::Cloud: {
            sensor_msgs::msg::PointCloud2 pc;
            cloud_ser_.deserialize_message(&raw, &pc);
            auto pts = cloud_points(pc, static_cast<size_t>(max_points_));
            if (pts.empty() && pc.width * pc.height > 0) {
              warn_once(st, clients, "cloud has no float32 x/y/z fields");
            }
            if (!cloud_frame_.empty() && !pc.header.frame_id.empty() &&
              pc.header.frame_id != cloud_frame_)
            {
              try {
                auto t = tf_buffer_->lookupTransform(
                  cloud_frame_, pc.header.frame_id, tf2::TimePointZero);
                transform_points(pts, t.transform);
              } catch (const tf2::TransformException & e) {
                warn_once(st, clients, "no TF " + cloud_frame_ + " <- " + pc.header.frame_id +
                  ", drawn in its own frame");
              }
            }
            out = binary_frame(3, st.topic, pts.data(), pts.size() * sizeof(float));
            break;
          }
        case Kind::Scan: {
            sensor_msgs::msg::LaserScan scan;
            scan_ser_.deserialize_message(&raw, &scan);
            auto pts = scan_points(scan);
            out = binary_frame(3, st.topic, pts.data(), pts.size() * sizeof(float));
            break;
          }
        case Kind::Json: {
            std::string m = "{\"op\":\"msg\",\"topic\":";
            json_escape(m, st.topic);
            m += ",\"data\":";
            m += st.json->convert(raw, static_cast<size_t>(max_array_));
            m += '}';
            out = text(std::move(m));
            is_binary = false;
            break;
          }
      }
    } catch (const std::exception & e) {
      warn_once(st, clients, std::string("decode failed: ") + e.what());
      return;
    }
    for (auto & s : clients) {s->send(out, is_binary, true, st.topic);}
  }

  void warn_once(Stream & st, const std::vector<SessionPtr> & clients, const std::string & err)
  {
    if (st.warned) {return;}
    st.warned = true;
    RCLCPP_WARN(get_logger(), "%s: %s", st.topic.c_str(), err.c_str());
    for (auto & s : clients) {send_error(s, st.topic, err);}
  }

  // --------------------------------------------------------- topic list

  void refresh_topics(bool force, const SessionPtr & only = nullptr)
  {
    std::string m = "{\"op\":\"topics\",\"topics\":[";
    bool first = true;
    for (auto & [name, types] : get_topic_names_and_types()) {
      if (name.find("/_") != std::string::npos) {continue;}  // hidden, e.g. /x/_buf_cpu
      if (!first) {m += ',';}
      first = false;
      m += '[';
      json_escape(m, name);
      m += ',';
      json_escape(m, types.empty() ? "" : types.front());
      m += ']';
    }
    m += "]}";

    std::vector<SessionPtr> targets;
    {
      std::lock_guard<std::mutex> lk(mtx_);
      if (!force && m == last_topics_) {return;}
      last_topics_ = m;
      if (only) {
        targets.push_back(only);
      } else {
        for (auto & [id, w] : sessions_) {
          if (auto s = w.lock()) {targets.push_back(s);}
        }
      }
    }
    auto p = text(std::move(m));
    for (auto & s : targets) {s->send(p, false, false);}
  }

  double image_hz_, cloud_hz_, json_hz_;
  std::string cloud_frame_;
  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::unique_ptr<tf2_ros::TransformListener> tf_listener_;
  int64_t max_points_, max_array_, pair_buffer_;
  ImageOptions img_opt_;
  std::vector<std::string> defaults_;

  rclcpp::Serialization<sensor_msgs::msg::Image> image_ser_;
  rclcpp::Serialization<sensor_msgs::msg::CompressedImage> compressed_ser_;
  rclcpp::Serialization<sensor_msgs::msg::PointCloud2> cloud_ser_;
  rclcpp::Serialization<sensor_msgs::msg::LaserScan> scan_ser_;

  std::mutex mtx_;
  std::map<std::string, std::shared_ptr<Stream>> streams_;
  std::map<uint64_t, std::weak_ptr<WsSession>> sessions_;
  std::string last_topics_;
  rclcpp::TimerBase::SharedPtr topics_timer_;
  rclcpp::Client<follow_anywhere_interfaces::srv::PerceptionCalibrateLeader>::SharedPtr
    calibrate_client_;
  rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr clear_client_;
  rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr start_run_client_;
  rclcpp::Client<follow_anywhere_interfaces::srv::EvaluationFinishRun>::SharedPtr finish_run_client_;
  rclcpp::Client<follow_anywhere_interfaces::srv::EvaluationMarkEvent>::SharedPtr mark_event_client_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr debug_pub_;

  std::string bag_directory_, record_regex_;
  std::mutex record_mtx_;
  std::string record_state_ = "idle";
  std::string record_name_, record_title_, record_stamp_, record_error_;
  std::string report_json_, report_markdown_;
  std::filesystem::path record_path_;
  std::chrono::steady_clock::time_point record_start_, record_stop_;
  pid_t recorder_pid_ = -1;
  std::thread recorder_thread_;
  pid_t evaluation_pid_ = -1;
  std::thread evaluation_start_thread_;

  std::mutex navigation_mtx_;
  std::string navigation_state_ = "off";
  std::string navigation_error_;
  std::chrono::steady_clock::time_point navigation_stop_;
  pid_t navigation_pid_ = -1;
  std::thread navigation_thread_;
  std::atomic<bool> los_enabled_{true};

  std::unique_ptr<Server> server_;
};

}  // namespace web_viewer

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<web_viewer::WebViewer>();
  rclcpp::executors::MultiThreadedExecutor exec(rclcpp::ExecutorOptions(), 4);
  exec.add_node(node);
  exec.spin();
  exec.remove_node(node);
  node.reset();
  rclcpp::shutdown();
  return 0;
}
