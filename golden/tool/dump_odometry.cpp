// Stage 6, second half: CPU odometry on a bag, from the messages to the poses.
//
// Everything runs in one thread and in the order of the messages, so that the result does not depend on
// scheduling. The exception are the runs with two threads, which show how much that changes.
#include <chrono>
#include <filesystem>
#include <iostream>
#include <map>

#include <gtsam_points/optimizers/incremental_fixed_lag_smoother_with_fallback.hpp>

#include <glim/odometry/odometry_estimation_cpu.hpp>
#include <glim/preprocess/cloud_preprocessor.hpp>
#include <glim/util/config.hpp>
#include <glim/util/ros_cloud_converter.hpp>
#include <glim/util/time_keeper.hpp>

#include <rclcpp/serialization.hpp>
#include <rosbag2_cpp/reader.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

#include "stack.hpp"

using glim::EstimationFrame;
using glim::PreprocessedFrame;

const std::string ORIGINAL_CONFIG = "/root/ros2_ws/install/glim/share/glim/config";
const std::string CONFIG = "/tmp/config";

struct Case {
  std::string name;
  int num_scans;
  int num_threads = 1;
  std::map<std::string, std::string> strings;
  std::map<std::string, int> ints;
  std::map<std::string, double> doubles;
  std::map<std::string, bool> bools;
  // Time span [begin, end) without IMU data, in scans.
  std::pair<int, int> imu_gap = {-1, -1};
  // Every how many scans the deskewed points are written
  int points_interval = 0;
};

void write_config(const Case& c) {
  std::filesystem::remove_all(CONFIG);
  std::filesystem::copy(ORIGINAL_CONFIG, CONFIG, std::filesystem::copy_options::recursive);

  glim::Config global(ORIGINAL_CONFIG + "/config.json");
  global.override_param<std::string>("global", "config_odometry", "config_odometry_cpu.json");
  global.save(CONFIG + "/config.json");

  glim::Config sensors(ORIGINAL_CONFIG + "/config_sensors.json");
  sensors.override_param<std::vector<double>>("sensors", "T_lidar_imu", {-0.006, 0.012, -0.008, 0.0, 0.0, 0.0, 1.0});
  sensors.save(CONFIG + "/config_sensors.json");

  glim::Config preprocess(ORIGINAL_CONFIG + "/config_preprocess.json");
  preprocess.override_param<int>("preprocess", "num_threads", c.num_threads);
  preprocess.save(CONFIG + "/config_preprocess.json");

  glim::Config odometry(ORIGINAL_CONFIG + "/config_odometry_cpu.json");
  const std::string module = "odometry_estimation";
  odometry.override_param<int>(module, "num_threads", c.num_threads);
  for (const auto& [name, value] : c.strings) odometry.override_param<std::string>(module, name, value);
  for (const auto& [name, value] : c.ints) odometry.override_param<int>(module, name, value);
  for (const auto& [name, value] : c.doubles) odometry.override_param<double>(module, name, value);
  for (const auto& [name, value] : c.bools) odometry.override_param<bool>(module, name, value);
  odometry.save(CONFIG + "/config_odometry_cpu.json");

  // Creates the instance again, which reads config.json.
  glim::GlobalConfig::instance(CONFIG, true);
}

struct States {
  Stack pose, velocity, bias;
  void push(const EstimationFrame& frame) {
    pose.push(frame.T_world_imu.matrix());
    velocity.push(frame.v_world_imu);
    bias.push(frame.imu_bias);
  }
  void save(const std::string& prefix) const {
    pose.save(prefix + "_t_world_imu.npy", {4, 4});
    velocity.save(prefix + "_v_world_imu.npy", {3});
    bias.save(prefix + "_imu_bias.npy", {6});
  }
};

// Looks at the state between the steps of insert_frame.
struct Recorder : public glim::OdometryEstimationCPU {
  using OdometryEstimationCPU::OdometryEstimationCPU;
  States predicted;  // Before the registration
  Stack t_target_imu;

  gtsam::NonlinearFactorGraph create_factors(const int current, const gtsam_points::shared_ptr<gtsam::ImuFactor>& imu_factor, gtsam::Values& new_values) override {
    predicted.push(*frames[current]);
    const auto factors = OdometryEstimationCPU::create_factors(current, imu_factor, new_values);
    t_target_imu.push(last_T_target_imu.matrix());
    return factors;
  }
};

void run(const std::string& bag_path, const std::string& dir, const Case& c) {
  std::filesystem::create_directories(dir + "/config");
  write_config(c);
  for (const std::string file : {"config.json", "config_sensors.json", "config_preprocess.json", "config_odometry_cpu.json"}) {
    std::filesystem::copy_file(CONFIG + "/" + file, dir + "/config/" + file, std::filesystem::copy_options::overwrite_existing);
  }

  glim::TimeKeeper time_keeper;
  glim::CloudPreprocessor preprocessor{glim::CloudPreprocessorParams()};
  Recorder odometry{glim::OdometryEstimationCPUParams()};

  States updated, marginalized;
  Stack pose_cov, vel_cov, bias_cov, points;
  std::vector<int64_t> scan_ids, num_points, marginalized_at, marginalized_ids, points_scan_ids, points_num;
  std::vector<double> stamps, ms;  // [preprocessing, odometry] for each scan
  int fallbacks = 0;

  const auto elapsed = [](const auto& start) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(); };
  std::deque<std::tuple<int, double, PreprocessedFrame::Ptr>> waiting;
  double last_imu_time = -1.0;
  // Like AsyncOdometryEstimation: a scan is processed as soon as the IMU data has caught up.
  const auto process = [&](bool end_of_sequence) {
    while (!waiting.empty() && (end_of_sequence || std::get<2>(waiting.front())->scan_end_time <= last_imu_time)) {
      const auto [scan, preprocess_ms, frame] = waiting.front();
      waiting.pop_front();

      const auto start = std::chrono::steady_clock::now();
      std::vector<EstimationFrame::ConstPtr> old;
      const auto state = odometry.insert_frame(frame, old);
      ms.insert(ms.end(), {preprocess_ms, elapsed(start)});
      if (!state) {
        continue;
      }

      fallbacks += odometry.smoother->fallbackHappened();
      scan_ids.push_back(scan);
      stamps.push_back(frame->stamp);
      num_points.push_back(frame->size());
      updated.push(*state);
      for (const auto& f : old) {
        marginalized_at.push_back(state->id);
        marginalized_ids.push_back(f->id);
        marginalized.push(*f);
      }
      if (state->cov_computed) {
        pose_cov.push(state->pose_cov);
        vel_cov.push(state->vel_cov);
        bias_cov.push(state->bias_cov);
      }
      if (c.points_interval && state->id % c.points_interval == 0) {
        points_scan_ids.push_back(state->id);
        points_num.push_back(state->frame->size());
        for (size_t i = 0; i < state->frame->size(); i++) {
          points.push(state->frame->points[i].head<3>());
        }
      }
    }
  };

  rosbag2_cpp::Reader reader;
  reader.open(bag_path);
  int num_read = 0;
  while (reader.has_next() && int(num_read - waiting.size()) < c.num_scans) {
    const auto message = reader.read_next();
    const rclcpp::SerializedMessage serialized(*message->serialized_data);
    if (message->topic_name == "/os_cloud_node/imu") {
      sensor_msgs::msg::Imu msg;
      rclcpp::Serialization<sensor_msgs::msg::Imu>().deserialize_message(&serialized, &msg);
      const auto &a = msg.linear_acceleration, &w = msg.angular_velocity;
      const double stamp = msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9;
      if (!time_keeper.validate_imu_stamp(stamp)) {
        continue;
      }
      last_imu_time = stamp;
      if (num_read < c.imu_gap.first || num_read >= c.imu_gap.second) {
        odometry.insert_imu(stamp, {a.x, a.y, a.z}, {w.x, w.y, w.z});
      }
    } else if (message->topic_name == "/os_cloud_node/points") {
      sensor_msgs::msg::PointCloud2 msg;
      rclcpp::Serialization<sensor_msgs::msg::PointCloud2>().deserialize_message(&serialized, &msg);
      const auto start = std::chrono::steady_clock::now();
      const auto raw = glim::extract_raw_points(msg);
      if (!time_keeper.process(raw)) {
        throw std::runtime_error("scan with an invalid stamp");
      }
      const auto frame = preprocessor.preprocess(raw);
      const double preprocess_ms = elapsed(start);
      waiting.emplace_back(num_read++, preprocess_ms, frame);
    }
    process(false);
  }
  if (!reader.has_next()) {
    process(true);
  }
  for (const auto& f : odometry.get_remaining_frames()) {
    marginalized_at.push_back(-1);
    marginalized_ids.push_back(f->id);
    marginalized.push(*f);
  }

  const auto save_ints = [&](const std::string& name, const std::vector<int64_t>& v) { save_npy(dir + "/" + name + ".npy", {v.size()}, v); };
  save_ints("scan_ids", scan_ids);
  save_ints("num_points", num_points);
  save_npy(dir + "/stamps.npy", {stamps.size()}, stamps);
  save_npy(dir + "/ms.npy", {ms.size() / 2, 2}, ms);
  odometry.predicted.save(dir + "/predicted");
  odometry.t_target_imu.save(dir + "/t_target_imu.npy", {4, 4});
  updated.save(dir + "/updated");
  save_ints("marginalized_at", marginalized_at);
  save_ints("marginalized_ids", marginalized_ids);
  marginalized.save(dir + "/marginalized");
  if (pose_cov.n) {
    pose_cov.save(dir + "/pose_cov.npy", {6, 6});
    vel_cov.save(dir + "/vel_cov.npy", {3, 3});
    bias_cov.save(dir + "/bias_cov.npy", {6, 6});
  }
  if (points.n) {
    save_ints("points_ids", points_scan_ids);
    save_ints("points_num", points_num);
    points.save(dir + "/points.npy", {3});
  }

  double preprocess_ms = 0.0, odometry_ms = 0.0;
  for (size_t i = ms.size() - 2 * scan_ids.size(); i < ms.size(); i += 2) {
    preprocess_ms += ms[i] / scan_ids.size();
    odometry_ms += ms[i + 1] / scan_ids.size();
  }
  std::cout << c.name << ": " << scan_ids.size() << " frames, first scan " << scan_ids[0] << ", " << fallbacks << " fallbacks, preprocessing " << preprocess_ms << " ms, odometry "
            << odometry_ms << " ms" << std::endl;
}

int main(int argc, char** argv) {
  const std::string out = std::string(argv[2]) + "/odometry/";
  const int all = 1 << 30;
  std::vector<Case> cases;
  {
    // The CPU preset
    Case c{"gicp", all};
    c.points_interval = 100;
    cases.push_back(c);
  }
  {
    Case c{"vgicp", all};
    c.strings["registration_type"] = "VGICP";
    cases.push_back(c);
  }
  {
    // Everything else that the CPU preset offers
    Case c{"options", 90};
    c.strings = {{"registration_type", "VGICP"}, {"initialization_mode", "NAIVE"}};
    c.doubles["initialization_window_size"] = 1.0;
    c.ints["vgicp_voxelmap_levels"] = 2;
    c.bools = {{"fix_imu_bias", true}, {"compute_covs", true}};
    cases.push_back(c);
  }
  {
    // Missing IMU data. A scan without points cannot be tested, because the original aborts.
    Case c{"gaps", 90};
    c.strings["initialization_mode"] = "NAIVE";
    c.doubles["initialization_window_size"] = 1.0;
    c.imu_gap = {40, 43};
    cases.push_back(c);
  }
  {
    Case c{"gicp_2_threads_a", all, 2};
    cases.push_back(c);
    c.name = "gicp_2_threads_b";
    cases.push_back(c);
  }
  // Names of cases can follow, to run only these.
  for (const auto& c : cases) {
    if (argc <= 3 || std::count(argv + 3, argv + argc, c.name)) {
      run("/bag", out + c.name, c);
    }
  }
  return 0;
}
