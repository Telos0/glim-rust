// Stage 8: the whole chain of the CPU preset, from the messages of a bag to the saved map.
//
// The original classes without their Async wrappers, one after the other in one thread, and with
// num_threads = 1. The loop detection of the global mapping has a thread of its own, which is stopped between
// two rounds as in dump_mapping.cpp.
#include <chrono>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <functional>
#include <iostream>

#include <gtsam_points/optimizers/isam2_ext.hpp>
#include <gtsam_points/types/point_cloud_cpu.hpp>

#include <glim/mapping/global_mapping_pose_graph.hpp>
#include <glim/mapping/sub_mapping_passthrough.hpp>
#include <glim/odometry/odometry_estimation_cpu.hpp>
#include <glim/preprocess/cloud_preprocessor.hpp>
#include <glim/util/config.hpp>
#include <glim/util/ros_cloud_converter.hpp>
#include <glim/util/time_keeper.hpp>
#include <spdlog/sinks/sink.h>
#include <spdlog/spdlog.h>

#include <rclcpp/serialization.hpp>
#include <rosbag2_cpp/reader.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

#include "stack.hpp"

using glim::EstimationFrame;

const std::string ORIGINAL_CONFIG = "/root/ros2_ws/install/glim/share/glim/config";
const std::string CONFIG = "/tmp/config";

using Clock = std::chrono::steady_clock;

struct Case {
  std::string name;
  double duration;  // Seconds of the bag, from the first message on
  std::function<void()> change = [] {};
};

template <typename T>
void set(const std::string& file, const std::string& module, const std::string& name, const T& value) {
  glim::Config config(CONFIG + "/" + file + ".json");
  config.override_param<T>(module, name, value);
  config.save(CONFIG + "/" + file + ".json");
}

void write_config(const Case& c) {
  std::filesystem::remove_all(CONFIG);
  std::filesystem::copy(ORIGINAL_CONFIG, CONFIG, std::filesystem::copy_options::recursive);
  set<std::string>("config", "global", "config_odometry", "config_odometry_cpu.json");
  set<std::string>("config", "global", "config_sub_mapping", "config_sub_mapping_passthrough.json");
  set<std::string>("config", "global", "config_global_mapping", "config_global_mapping_pose_graph.json");
  set<std::vector<double>>("config_sensors", "sensors", "T_lidar_imu", {-0.006, 0.012, -0.008, 0.0, 0.0, 0.0, 1.0});
  set<int>("config_preprocess", "preprocess", "num_threads", 1);
  set<int>("config_odometry_cpu", "odometry_estimation", "num_threads", 1);
  // The number of loop candidates in a round is the product of the two.
  set<int>("config_global_mapping_pose_graph", "global_mapping", "num_threads", 1);
  set<int>("config_global_mapping_pose_graph", "global_mapping", "loop_candidate_eval_per_thread", 4);
  c.change();
  // Creates the instance again, which reads config.json.
  glim::GlobalConfig::instance(CONFIG, true);
}

// Makes the loop detection thread stop where it logs that it waits for candidates.
struct Gate : public spdlog::sinks::sink {
  std::mutex mutex;
  std::condition_variable changed;
  int arrived = 0, opened = 0;
  bool finished = false;

  void log(const spdlog::details::log_msg& msg) override {
    if (std::string(msg.payload.data(), msg.payload.size()) == "wait for loop candidates") {
      std::unique_lock<std::mutex> lock(mutex);
      const int round = arrived++;
      changed.notify_all();
      changed.wait(lock, [&] { return finished || opened > round; });
    }
  }
  void flush() override {}
  void set_pattern(const std::string&) override {}
  void set_formatter(std::unique_ptr<spdlog::formatter>) override {}

  void wait_until_idle() {
    std::unique_lock<std::mutex> lock(mutex);
    changed.wait(lock, [&] { return arrived > opened; });
  }
  void run_one_round() {
    {
      std::lock_guard<std::mutex> lock(mutex);
      opened++;
    }
    changed.notify_all();
    wait_until_idle();
  }
  void finish() {
    {
      std::lock_guard<std::mutex> lock(mutex);
      finished = true;
    }
    changed.notify_all();
  }
};

// Adds the time until it goes out of scope.
struct Timer {
  double& seconds;
  const Clock::time_point start = Clock::now();
  ~Timer() { seconds += std::chrono::duration<double>(Clock::now() - start).count(); }
};

double peak_memory_mb() {
  std::ifstream status("/proc/self/status");
  std::string line;
  while (std::getline(status, line)) {
    if (line.rfind("VmHWM:", 0) == 0) return std::stod(line.substr(6)) / 1024.0;
  }
  return 0.0;
}

void run(const std::string& dir, const Case& c) {
  write_config(c);
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  std::filesystem::copy(CONFIG, dir + "/config");

  auto gate = std::make_shared<Gate>();
  spdlog::drop("global");
  auto logger = std::make_shared<spdlog::logger>("global", gate);
  logger->set_level(spdlog::level::debug);
  spdlog::register_logger(logger);

  // From here on like GlimROS, see glim_ros.cpp
  const glim::Config config_ros(glim::GlobalConfig::get_config_path("config_ros"));
  const double imu_time_offset = config_ros.param<double>("glim_ros", "imu_time_offset", 0.0);
  const double points_time_offset = config_ros.param<double>("glim_ros", "points_time_offset", 0.0);
  double acc_scale = config_ros.param<double>("glim_ros", "acc_scale", 0.0);
  const double ang_scale = config_ros.param<double>("glim_ros", "ang_scale", 1.0);

  glim::TimeKeeper time_keeper;
  glim::CloudPreprocessor preprocessor{glim::CloudPreprocessorParams()};
  glim::OdometryEstimationCPU odometry{glim::OdometryEstimationCPUParams()};
  glim::SubMappingPassthrough sub_mapping{glim::SubMappingPassthroughParams()};
  glim::GlobalMappingPoseGraph global_mapping{glim::GlobalMappingPoseGraphParams()};
  gate->wait_until_idle();

  Stack stamps, odom_poses;
  std::vector<double> seconds(5, 0.0);  // [preprocessing, odometry, submapping, global mapping, whole run]
  int num_loop_rounds = 0;

  const auto insert_submaps = [&](const std::vector<glim::SubMap::Ptr>& submaps) {
    Timer timer{seconds[3]};
    for (const auto& submap : submaps) {
      global_mapping.insert_submap(submap);
      if (!global_mapping.loop_candidates.empty()) {
        gate->run_one_round();
        num_loop_rounds++;
      }
    }
  };
  const auto insert_frames = [&](const std::vector<EstimationFrame::ConstPtr>& marginalized) {
    for (const auto& frame : marginalized) {
      stamps.push(frame->stamp);
      odom_poses.push(frame->T_world_imu.matrix());
      std::vector<glim::SubMap::Ptr> submaps;
      {
        Timer timer{seconds[2]};
        sub_mapping.insert_frame(frame);
        submaps = sub_mapping.get_submaps();
      }
      insert_submaps(submaps);
    }
  };

  std::deque<glim::PreprocessedFrame::Ptr> waiting;
  double last_imu_time = 0.0;
  const auto process = [&](bool end_of_sequence) {
    while (!waiting.empty() && (end_of_sequence || waiting.front()->scan_end_time <= last_imu_time)) {
      const auto frame = waiting.front();
      waiting.pop_front();
      std::vector<EstimationFrame::ConstPtr> marginalized;
      {
        Timer timer{seconds[1]};
        odometry.insert_frame(frame, marginalized);
      }
      insert_frames(marginalized);
    }
  };

  {
    Timer whole{seconds[4]};
    rosbag2_cpp::Reader reader;
    reader.open("/bag");
    rcutils_time_point_value_t bag_t0 = 0;
    while (reader.has_next()) {
      const auto message = reader.read_next();
      if (bag_t0 == 0) {
        bag_t0 = message->time_stamp;
      }
      if ((message->time_stamp - bag_t0) / 1e9 > c.duration) {
        break;
      }
      const rclcpp::SerializedMessage serialized(*message->serialized_data);
      if (message->topic_name == "/os_cloud_node/imu") {
        sensor_msgs::msg::Imu msg;
        rclcpp::Serialization<sensor_msgs::msg::Imu>().deserialize_message(&serialized, &msg);
        const Eigen::Vector3d a(msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z);
        const Eigen::Vector3d w(msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z);
        if (std::abs(acc_scale) < 1e-6) {
          const double norm = a.norm();
          acc_scale = norm > 0.8 && norm < 1.2 ? 9.80665 : 1.0;
        }
        const double stamp = msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9 + imu_time_offset;
        if (time_keeper.validate_imu_stamp(stamp)) {
          last_imu_time = stamp;
          Timer timer{seconds[1]};
          odometry.insert_imu(stamp, acc_scale * a, ang_scale * w);
        }
      } else if (message->topic_name == "/os_cloud_node/points") {
        sensor_msgs::msg::PointCloud2 msg;
        rclcpp::Serialization<sensor_msgs::msg::PointCloud2>().deserialize_message(&serialized, &msg);
        Timer timer{seconds[0]};
        const auto raw = glim::extract_raw_points(msg);
        raw->stamp += points_time_offset;
        if (!time_keeper.process(raw)) {
          throw std::runtime_error("scan with an invalid stamp");
        }
        waiting.push_back(preprocessor.preprocess(raw));
      }
      process(false);
    }
    process(true);
    insert_frames(odometry.get_remaining_frames());
    insert_submaps(sub_mapping.submit_end_of_sequence());
  }

  // Calls optimize()
  global_mapping.save(dir + "/map");
  std::filesystem::remove(dir + "/map/graph.bin");
  std::filesystem::remove(dir + "/map/values.bin");

  Stack submap_poses;
  for (const auto& submap : global_mapping.submaps) {
    submap_poses.push(submap->T_world_origin.matrix());
  }
  stamps.save(dir + "/stamps.npy");
  odom_poses.save(dir + "/odom_t_world_imu.npy", {4, 4});
  submap_poses.save(dir + "/submap_t_world_origin.npy", {4, 4});
  // Not in golden/data, because it is another one each time.
  std::cout << c.name << ": " << stamps.n << " frames, " << submap_poses.n << " submaps, " << num_loop_rounds << " rounds of loop detection; seconds: preprocessing " << seconds[0]
            << ", odometry " << seconds[1] << ", submapping " << seconds[2] << ", global mapping " << seconds[3] << ", whole run " << seconds[4] << "; peak memory "
            << peak_memory_mb() << " MB; ";
  std::ifstream load("/proc/loadavg");
  std::string line;
  std::getline(load, line);
  std::cout << "load " << line << std::endl;
  gate->finish();
}

int main(int argc, char** argv) {
  const std::string out = std::string(argv[2]) + "/pipeline/";
  // The peak memory is that of the process, so the long run comes first.
  run(out + "bag", {"bag", 1e9});
  // For the tests that always run: the first part of the bag, with other settings for the input, and with
  // loops although it is short.
  run(out + "short", {"short", 20.0, [] {
                        set<double>("config_ros", "glim_ros", "imu_time_offset", 0.002);
                        set<double>("config_ros", "glim_ros", "points_time_offset", -0.003);
                        set<double>("config_ros", "glim_ros", "acc_scale", 1.001);
                        set<double>("config_ros", "glim_ros", "ang_scale", 0.999);
                        set<int>("config_preprocess", "preprocess", "random_downsample_target", 5000);
                        set<int>("config_preprocess", "preprocess", "k_correspondences", 8);
                        set<int>("config_sub_mapping_passthrough", "sub_mapping", "submap_target_num_points", 5000);
                        set<double>("config_global_mapping_pose_graph", "global_mapping", "min_travel_dist", 2.0);
                      }});
  return 0;
}
