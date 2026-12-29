// Stage 6, second half: GPU odometry on a bag. Like dump_odometry.cpp, but with the GPU preset.
//
// The GPU adds up the voxels in a different order every time, so two runs never agree exactly. The runs over the
// whole bag are done twice to show how much. The short cases also write what happens at each step, so that every
// step can be repeated from the state that it had here.
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <map>

#include <gtsam/inference/Symbol.h>
#include <gtsam_points/cuda/cuda_stream.hpp>
#include <gtsam_points/cuda/nonlinear_factor_set_gpu_create.hpp>
#include <gtsam_points/cuda/nonlinear_factor_set_gpu.hpp>
#include <gtsam_points/factors/integrated_vgicp_factor_gpu.hpp>
#include <gtsam_points/types/gaussian_voxelmap_gpu.hpp>
#include <gtsam_points/optimizers/incremental_fixed_lag_smoother_with_fallback.hpp>
#include <gtsam_points/optimizers/linearization_hook.hpp>

#include <glim/odometry/odometry_estimation_gpu.hpp>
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
  // Points for each scan. The default of GLIM is 10000.
  int num_points = 10000;
  // The original leaves out up to 0.1 % of the points when it builds a voxelmap.
  bool drop_points = true;
  // The original turns off the surface validation in the copies of the factors that ENTROPY looks at.
  bool keep_validation = false;
  bool steps = false;
};

// clone() of the original loses the surface validation.
struct FactorWithValidation : public gtsam_points::IntegratedVGICPFactorGPU {
  using IntegratedVGICPFactorGPU::IntegratedVGICPFactorGPU;
  static gtsam::NonlinearFactor::shared_ptr copy(const gtsam_points::IntegratedVGICPFactorGPU& f) {
    auto copy = f.is_binary ? gtsam::make_shared<FactorWithValidation>(f.keys()[0], f.keys()[1], f.target, f.source)
                            : gtsam::make_shared<FactorWithValidation>(gtsam::Pose3(f.fixed_target_pose.cast<double>().matrix()), f.keys()[0], f.target, f.source);
    copy->set_enable_surface_validation(true);
    return copy;
  }
  gtsam::NonlinearFactor::shared_ptr clone() const override { return copy(*this); }
};

void write_config(const Case& c) {
  std::filesystem::remove_all(CONFIG);
  std::filesystem::copy(ORIGINAL_CONFIG, CONFIG, std::filesystem::copy_options::recursive);

  glim::Config global(ORIGINAL_CONFIG + "/config.json");
  global.override_param<std::string>("global", "config_odometry", "config_odometry_gpu.json");
  global.save(CONFIG + "/config.json");

  glim::Config sensors(ORIGINAL_CONFIG + "/config_sensors.json");
  sensors.override_param<std::vector<double>>("sensors", "T_lidar_imu", {-0.006, 0.012, -0.008, 0.0, 0.0, 0.0, 1.0});
  sensors.save(CONFIG + "/config_sensors.json");

  glim::Config preprocess(ORIGINAL_CONFIG + "/config_preprocess.json");
  preprocess.override_param<int>("preprocess", "num_threads", c.num_threads);
  preprocess.override_param<int>("preprocess", "random_downsample_target", c.num_points);
  preprocess.save(CONFIG + "/config_preprocess.json");

  glim::Config odometry(ORIGINAL_CONFIG + "/config_odometry_gpu.json");
  const std::string module = "odometry_estimation";
  odometry.override_param<int>(module, "num_threads", c.num_threads);
  for (const auto& [name, value] : c.strings) odometry.override_param<std::string>(module, name, value);
  for (const auto& [name, value] : c.ints) odometry.override_param<int>(module, name, value);
  for (const auto& [name, value] : c.doubles) odometry.override_param<double>(module, name, value);
  for (const auto& [name, value] : c.bools) odometry.override_param<bool>(module, name, value);
  odometry.save(CONFIG + "/config_odometry_gpu.json");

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
struct Recorder : public glim::OdometryEstimationGPU {
  using OdometryEstimationGPU::OdometryEstimationGPU;
  bool drop_points = true;
  bool keep_validation = false;
  bool steps = false;

  Stack predicted, points, active_poses, entropy_average, matching_information, other_information;
  std::vector<int64_t> active_num, factor_num, factor_keys, keyframe_num, keyframe_ids;
  std::vector<double> resolutions;

  void create_frame(EstimationFrame::Ptr& frame) override {
    if (steps) {
      predicted.push(frame->T_world_imu.matrix());
      for (size_t i = 0; i < frame->frame->size(); i++) {
        points.push(frame->frame->points[i].head<3>());
      }
    }
    OdometryEstimationGPU::create_frame(frame);
    resolutions.push_back(frame->voxelmaps.front()->voxel_resolution());
    if (!drop_points) {
      for (auto& voxelmap : frame->voxelmaps) {
        auto complete = std::make_shared<gtsam_points::GaussianVoxelMapGPU>(voxelmap->voxel_resolution(), 8192 * 2, 10, 0.0, *stream);
        complete->insert(*frame->frame);
        voxelmap = complete;
      }
    }
  }

  gtsam::NonlinearFactorGraph create_factors(const int current, const gtsam_points::shared_ptr<gtsam::ImuFactor>& imu_factor, gtsam::Values& new_values) override {
    const auto factors = OdometryEstimationGPU::create_factors(current, imu_factor, new_values);
    factor_num.push_back(factors.size());
    for (const auto& factor : factors) {
      // -1 if the pose of the target is fixed
      factor_keys.push_back(factor->size() == 2 ? int64_t(gtsam::Symbol(factor->front()).index()) : -1);
      factor_keys.push_back(gtsam::Symbol(factor->back()).index());
    }
    return factors;
  }

  void update_frames(const int current, const gtsam::NonlinearFactorGraph& new_factors) override {
    gtsam::NonlinearFactorGraph factors, matching, others;
    for (const auto& factor : new_factors) {
      const auto vgicp = dynamic_cast<const gtsam_points::IntegratedVGICPFactorGPU*>(factor.get());
      factors.add(vgicp && keep_validation ? FactorWithValidation::copy(*vgicp) : factor);
      if (vgicp) {
        if (steps) matching.add(FactorWithValidation::copy(*vgicp));
      } else {
        others.add(factor);
      }
    }
    OdometryEstimationGPU::update_frames(current, factors);
    if (steps) {
      // What the factors say about the new pose, those of the scans and the others
      const auto values = smoother->calculateEstimate();
      gtsam_points::NonlinearFactorSetGPU factor_set;
      factor_set.add(matching);
      factor_set.linearize(values);
      const gtsam::Key pose = gtsam::Symbol('x', current);
      const auto information = [&](const gtsam::NonlinearFactorGraph& graph) {
        const auto blocks = graph.linearize(values)->hessianBlockDiagonal();
        return blocks.count(pose) ? gtsam::Matrix(blocks.at(pose)) : gtsam::Matrix(gtsam::Matrix6::Zero());
      };
      matching_information.push(information(matching));
      other_information.push(information(others));
      active_num.push_back(frames.size() - marginalized_cursor);
      for (int i = marginalized_cursor; i < int(frames.size()); i++) {
        active_poses.push(frames[i]->T_world_imu.matrix());
      }
      entropy_average.push(entropy_running_average);
    }
    keyframe_num.push_back(keyframes.size());
    for (const auto& keyframe : keyframes) {
      keyframe_ids.push_back(keyframe->id);
    }
  }
};

void run(const std::string& bag_path, const std::string& dir, const Case& c) {
  std::filesystem::create_directories(dir + "/config");
  write_config(c);
  for (const std::string file : {"config.json", "config_sensors.json", "config_preprocess.json", "config_odometry_gpu.json"}) {
    std::filesystem::copy_file(CONFIG + "/" + file, dir + "/config/" + file, std::filesystem::copy_options::overwrite_existing);
  }

  glim::TimeKeeper time_keeper;
  glim::CloudPreprocessor preprocessor{glim::CloudPreprocessorParams()};
  Recorder odometry{glim::OdometryEstimationGPUParams()};
  odometry.drop_points = c.drop_points;
  odometry.keep_validation = c.keep_validation;
  odometry.steps = c.steps;

  States updated;
  std::vector<int64_t> scan_ids, num_points;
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
      odometry.insert_imu(stamp, {a.x, a.y, a.z}, {w.x, w.y, w.z});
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
  const auto save_ints = [&](const std::string& name, const std::vector<int64_t>& v) { save_npy(dir + "/" + name + ".npy", {v.size()}, v); };
  save_ints("scan_ids", scan_ids);
  save_ints("num_points", num_points);
  save_npy(dir + "/stamps.npy", {stamps.size()}, stamps);
  save_npy(dir + "/ms.npy", {ms.size() / 2, 2}, ms);
  updated.save(dir + "/updated");
  save_npy(dir + "/resolutions.npy", {odometry.resolutions.size()}, odometry.resolutions);
  save_ints("factor_num", odometry.factor_num);
  save_npy(dir + "/factor_keys.npy", {odometry.factor_keys.size() / 2, 2}, odometry.factor_keys);
  save_ints("keyframe_num", odometry.keyframe_num);
  save_ints("keyframe_ids", odometry.keyframe_ids);
  if (c.steps) {
    odometry.predicted.save(dir + "/predicted_t_world_imu.npy", {4, 4});
    odometry.points.save(dir + "/points.npy", {3});
    save_ints("active_num", odometry.active_num);
    odometry.active_poses.save(dir + "/active_t_world_imu.npy", {4, 4});
    odometry.entropy_average.save(dir + "/entropy_average.npy");
    odometry.matching_information.save(dir + "/matching_information.npy", {6, 6});
    odometry.other_information.save(dir + "/other_information.npy", {6, 6});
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
  // As in glim_ros.cpp. Without it the factors are computed one by one.
  gtsam_points::LinearizationHook::register_hook([] { return gtsam_points::create_nonlinear_factor_set_gpu(); });

  const std::string out = std::string(argv[2]) + "/gpu_odometry/";
  const int all = 1 << 30;
  std::vector<Case> cases;
  for (const std::string strategy : {"overlap", "displacement", "entropy"}) {
    std::string upper = strategy;
    std::transform(upper.begin(), upper.end(), upper.begin(), ::toupper);

    // The GPU preset, twice. OVERLAP is its strategy.
    Case c{strategy, all};
    c.strings["keyframe_update_strategy"] = upper;
    for (const std::string repetition : {"_a", "_b"}) {
      c.name = strategy + repetition;
      cases.push_back(c);
    }
    c.name = strategy + "_complete";
    c.drop_points = false;
    c.keep_validation = true;
    cases.push_back(c);

    // Few points, and settings that add and remove many keyframes
    c.name = strategy + "_steps";
    c.num_scans = 150;
    c.num_points = 3000;
    c.steps = true;
    c.strings["initialization_mode"] = "NAIVE";
    c.doubles = {{"keyframe_max_overlap", 0.85}, {"keyframe_min_overlap", 0.3}, {"keyframe_delta_trans", 0.4}, {"keyframe_entropy_thresh", 0.999}};
    c.ints["max_num_keyframes"] = 6;
    cases.push_back(c);

    // Small voxels: old keyframes do not overlap with the new one any more, and are removed for that.
    if (strategy == "displacement") {
      c.name = "displacement_hidden_steps";
      c.doubles["voxel_resolution"] = 0.1;
      c.doubles["voxel_resolution_max"] = 0.1;
      c.ints["voxelmap_levels"] = 1;
      cases.push_back(c);
    }
  }
  // Only for the time: the preset with its number of CPU threads.
  Case timing{"overlap_time", all};
  timing.num_threads = 2;
  cases.push_back(timing);
  // Names of cases can follow, to run only these.
  for (const auto& c : cases) {
    if (argc <= 3 || std::count(argv + 3, argv + argc, c.name)) {
      run("/bag", out + c.name, c);
    }
  }
  return 0;
}
