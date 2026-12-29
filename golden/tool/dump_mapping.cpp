// Stage 7, CPU preset: submapping "passthrough" and global mapping "pose graph" on a bag.
//
// The frames come from the CPU odometry in one thread. The loop detection of the global mapping runs in a
// thread of its own, so the original adds a loop whenever it happens to be ready. Here a gate stops that
// thread between two rounds: it does one round after insert_submap has returned, and the next submap is not
// inserted before that round is over.
#include <chrono>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <functional>
#include <iostream>
#include <numeric>

#include <gtsam/inference/Symbol.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam_points/factors/integrated_gicp_factor.hpp>
#include <gtsam_points/factors/integrated_vgicp_factor.hpp>
#include <gtsam_points/optimizers/isam2_ext.hpp>
#include <gtsam_points/optimizers/levenberg_marquardt_ext.hpp>
#include <gtsam_points/types/gaussian_voxelmap_cpu.hpp>
#include <gtsam_points/types/point_cloud_cpu.hpp>

#include <glim/mapping/global_mapping_pose_graph.hpp>
#include <glim/mapping/sub_mapping_passthrough.hpp>
#include <glim/odometry/odometry_estimation_cpu.hpp>
#include <glim/preprocess/cloud_preprocessor.hpp>
#include <glim/util/config.hpp>
#include <glim/util/ros_cloud_converter.hpp>
#include <glim/util/time_keeper.hpp>
#include <spdlog/sinks/sink.h>

#include <rclcpp/serialization.hpp>
#include <rosbag2_cpp/reader.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

#include "stack.hpp"

using glim::EstimationFrame;
using glim::GlobalMappingPoseGraph;
using glim::SubMap;
using gtsam::symbol_shorthand::X;

const std::string ORIGINAL_CONFIG = "/root/ros2_ws/install/glim/share/glim/config";
const std::string CONFIG = "/tmp/config";
const std::string SUB_MAPPING = "config_sub_mapping_passthrough.json";
const std::string GLOBAL_MAPPING = "config_global_mapping_pose_graph.json";

using Override = std::function<void(glim::Config&)>;

double elapsed_ms(const std::chrono::steady_clock::time_point& start) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

void save_ints(const std::string& path, const std::vector<int64_t>& v, size_t columns = 1) {
  save_npy(path, columns == 1 ? std::vector<size_t>{v.size()} : std::vector<size_t>{v.size() / columns, columns}, v);
}

void write_config() {
  std::filesystem::remove_all(CONFIG);
  std::filesystem::copy(ORIGINAL_CONFIG, CONFIG, std::filesystem::copy_options::recursive);

  glim::Config global(ORIGINAL_CONFIG + "/config.json");
  global.override_param<std::string>("global", "config_odometry", "config_odometry_cpu.json");
  global.override_param<std::string>("global", "config_sub_mapping", SUB_MAPPING);
  global.override_param<std::string>("global", "config_global_mapping", GLOBAL_MAPPING);
  global.save(CONFIG + "/config.json");

  glim::Config sensors(ORIGINAL_CONFIG + "/config_sensors.json");
  sensors.override_param<std::vector<double>>("sensors", "T_lidar_imu", {-0.006, 0.012, -0.008, 0.0, 0.0, 0.0, 1.0});
  sensors.save(CONFIG + "/config_sensors.json");

  glim::Config preprocess(ORIGINAL_CONFIG + "/config_preprocess.json");
  preprocess.override_param<int>("preprocess", "num_threads", 1);
  preprocess.save(CONFIG + "/config_preprocess.json");

  glim::Config odometry(ORIGINAL_CONFIG + "/config_odometry_cpu.json");
  odometry.override_param<int>("odometry_estimation", "num_threads", 1);
  odometry.save(CONFIG + "/config_odometry_cpu.json");

  // Creates the instance again, which reads config.json.
  glim::GlobalConfig::instance(CONFIG, true);
}

// Changes one file of the configuration and keeps a copy in `dir`.
void write_case_config(const std::string& dir, const std::string& file, const Override& change) {
  std::filesystem::create_directories(dir);
  glim::Config config(ORIGINAL_CONFIG + "/" + file);
  change(config);
  config.save(CONFIG + "/" + file);
  config.save(dir + "/" + file);
}

// The odometry frames without their points.
struct Frames {
  std::vector<EstimationFrame::ConstPtr> frames;
  std::vector<int64_t> scan_ids;

  void save(const std::string& dir) const {
    std::filesystem::create_directories(dir);
    Stack stamp, pose, velocity, bias, imu_rate;
    std::vector<int64_t> imu_rate_num;
    for (const auto& f : frames) {
      stamp.push(f->stamp);
      pose.push(f->T_world_imu.matrix());
      velocity.push(f->v_world_imu);
      bias.push(f->imu_bias);
      imu_rate_num.push_back(f->imu_rate_trajectory.cols());
      for (int i = 0; i < f->imu_rate_trajectory.cols(); i++) {
        imu_rate.push(f->imu_rate_trajectory.col(i));
      }
    }
    save_ints(dir + "/scan_ids.npy", scan_ids);
    stamp.save(dir + "/stamps.npy");
    pose.save(dir + "/t_world_imu.npy", {4, 4});
    velocity.save(dir + "/v_world_imu.npy", {3});
    bias.save(dir + "/imu_bias.npy", {6});
    save_ints(dir + "/imu_rate_num.npy", imu_rate_num);
    imu_rate.save(dir + "/imu_rate.npy", {8});
  }
};

void save_cloud(const std::string& prefix, const gtsam_points::PointCloud& cloud) {
  Stack points, normals, covs;
  for (size_t i = 0; i < cloud.size(); i++) {
    points.push(cloud.points[i].head<3>());
    normals.push(cloud.normals[i].head<3>());
    const auto& c = cloud.covs[i];
    covs.push((Eigen::Matrix<double, 6, 1>() << c(0, 0), c(0, 1), c(0, 2), c(1, 1), c(1, 2), c(2, 2)).finished());
  }
  points.save(prefix + "points.npy", {3});
  normals.save(prefix + "normals.npy", {3});
  covs.save(prefix + "covs.npy", {6});
}

struct SubMappingRecorder {
  const std::string name;
  const std::vector<int> clouds;  // Submaps of which the points are written
  glim::SubMappingPassthrough mapping{glim::SubMappingPassthroughParams()};
  std::vector<int64_t> state;  // [keyframes, voxels] after each frame, zero if a submap was created
  std::vector<int64_t> created_at;
  std::vector<SubMap::Ptr> submaps;
  double ms = 0.0;

  void insert(const EstimationFrame::ConstPtr& frame) {
    const auto start = std::chrono::steady_clock::now();
    mapping.insert_frame(frame);
    ms += elapsed_ms(start);
    state.insert(state.end(), {int64_t(mapping.keyframes.size()), int64_t(mapping.voxelmap->num_voxels())});
    for (const auto& submap : mapping.get_submaps()) {
      created_at.push_back(frame->id);
      submaps.push_back(submap);
    }
  }

  void finish(const std::string& dir) {
    for (const auto& submap : mapping.submit_end_of_sequence()) {
      created_at.push_back(-1);
      submaps.push_back(submap);
    }

    std::filesystem::create_directories(dir);
    std::vector<int64_t> num_frames, num_points;
    Stack origin, left, right, sums;
    for (const auto& s : submaps) {
      num_frames.push_back(s->frames.size());
      num_points.push_back(s->frame->size());
      origin.push(s->T_world_origin.matrix());
      left.push(s->T_origin_endpoint_L.matrix());
      right.push(s->T_origin_endpoint_R.matrix());
      Eigen::Matrix<double, 12, 1> sum = Eigen::Matrix<double, 12, 1>::Zero();
      for (size_t i = 0; i < s->frame->size(); i++) {
        const auto& c = s->frame->covs[i];
        sum.head<3>() += s->frame->points[i].head<3>();
        sum.segment<3>(3) += s->frame->normals[i].head<3>();
        sum.tail<6>() += (Eigen::Matrix<double, 6, 1>() << c(0, 0), c(0, 1), c(0, 2), c(1, 1), c(1, 2), c(2, 2)).finished();
      }
      sums.push(sum);
    }
    save_ints(dir + "/state.npy", state, 2);
    save_ints(dir + "/created_at.npy", created_at);
    save_ints(dir + "/num_frames.npy", num_frames);
    save_ints(dir + "/num_points.npy", num_points);
    origin.save(dir + "/t_world_origin.npy", {4, 4});
    left.save(dir + "/t_origin_endpoint_l.npy", {4, 4});
    right.save(dir + "/t_origin_endpoint_r.npy", {4, 4});
    sums.save(dir + "/sums.npy", {12});
    for (int i : clouds) {
      save_cloud(dir + "/" + std::to_string(i) + "_", *submaps.at(i)->frame);
    }
    std::cout << name << ": " << submaps.size() << " submaps, " << ms / (state.size() / 2) << " ms per frame; points:";
    for (const auto n : num_points) std::cout << " " << n;
    std::cout << std::endl;
  }
};

// Makes the loop detection thread stop where it logs that it waits for candidates, and collects the inlier
// fractions, which appear nowhere but in the log.
struct Gate : public spdlog::sinks::sink {
  std::mutex mutex;
  std::condition_variable changed;
  int arrived = 0, opened = 0;
  bool finished = false;
  std::vector<std::array<double, 4>> evaluated;  // [target, source, error, inlier fraction]

  void log(const spdlog::details::log_msg& msg) override {
    const std::string text(msg.payload.data(), msg.payload.size());
    std::unique_lock<std::mutex> lock(mutex);
    std::array<double, 4> e;
    if (std::sscanf(text.c_str(), "target=%lf, source=%lf, error=%lf, inlier_fraction=%lf", &e[0], &e[1], &e[2], &e[3]) == 4) {
      evaluated.push_back(e);
    } else if (text == "wait for loop candidates") {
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

// Copy of evaluate_candidate in global_mapping_pose_graph.cpp. The original throws the pose of rejected
// candidates away.
std::tuple<gtsam::Pose3, double, double> evaluate(const glim::GlobalMappingPoseGraphParams& params, const glim::LoopCandidate& c) {
  gtsam::Values values;
  values.insert(0, gtsam::Pose3(c.init_T_target_source.matrix()));
  const auto optimize = [&](const auto& factor) {
    gtsam::NonlinearFactorGraph graph;
    graph.add(factor);
    gtsam_points::LevenbergMarquardtExtParams lm_params;
    lm_params.setMaxIterations(10);
    values = gtsam_points::LevenbergMarquardtOptimizerExt(graph, values, lm_params).optimize();
    const double error = factor->error(values);
    return std::make_tuple(values.at<gtsam::Pose3>(0), error, factor->inlier_fraction());
  };
  if (params.registration_type == "GICP") {
    auto factor = gtsam::make_shared<gtsam_points::IntegratedGICPFactor>(gtsam::Pose3(), 0, c.target->submap->frame, c.source->subsampled, c.target->tree);
    factor->set_max_correspondence_distance(params.gicp_max_correspondence_dist);
    return optimize(factor);
  }
  return optimize(gtsam::make_shared<gtsam_points::IntegratedVGICPFactor>(gtsam::Pose3(), 0, c.target->voxels, c.source->subsampled));
}

struct GlobalCase {
  std::string name;
  Override change = [](glim::Config&) {};
  // Moves submap i by Exp(i * drift), as if the odometry had drifted. [rotation, translation]
  gtsam::Vector6 drift = gtsam::Vector6::Zero();
  bool save = false;
};

template <typename T>
Override set(const std::string& name, const T& value) {
  return [=](glim::Config& config) { config.override_param<T>("global_mapping", name, value); };
}
Override all_of(const std::vector<Override>& changes) {
  return [=](glim::Config& config) {
    for (const auto& change : changes) change(config);
  };
}

void run_global(const std::string& dir, const GlobalCase& c, const std::vector<SubMap::Ptr>& submaps) {
  write_case_config(dir, GLOBAL_MAPPING, all_of({set<int>("num_threads", 1), set<int>("loop_candidate_eval_per_thread", 4), c.change}));

  auto gate = std::make_shared<Gate>();
  spdlog::drop("global");
  auto logger = std::make_shared<spdlog::logger>("global", gate);
  logger->set_level(spdlog::level::debug);
  spdlog::register_logger(logger);

  Stack drift, init, result, inliers, poses;
  std::vector<int64_t> found, evaluated;  // [step, target, source], [step, target, source, accepted]
  std::vector<glim::LoopCandidate> candidates;
  double insert_ms = 0.0, loops_ms = 0.0;
  const auto push_poses = [&](const GlobalMappingPoseGraph& mapping) {
    for (const auto& submap : mapping.submaps) {
      poses.push(submap->T_world_origin.matrix());
    }
  };

  {
    GlobalMappingPoseGraph mapping{glim::GlobalMappingPoseGraphParams()};
    gate->wait_until_idle();
    for (size_t step = 0; step < submaps.size(); step++) {
      const Eigen::Isometry3d D(gtsam::Pose3::Expmap(double(step) * c.drift).matrix());
      drift.push(D.matrix());
      auto submap = std::make_shared<SubMap>(*submaps[step]);
      submap->id = step;
      submap->T_world_origin = D * submap->T_world_origin;
      for (auto* frames : {&submap->frames, &submap->odom_frames}) {
        for (auto& frame : *frames) {
          auto moved = frame->clone_wo_points();
          moved->set_T_world_sensor(glim::FrameID::IMU, D * frame->T_world_imu);
          frame = moved;
        }
      }

      auto start = std::chrono::steady_clock::now();
      mapping.insert_submap(submap);
      insert_ms += elapsed_ms(start);
      push_poses(mapping);

      if (mapping.loop_candidates.empty()) {
        continue;
      }
      for (const auto& candidate : mapping.loop_candidates.values) {
        found.insert(found.end(), {int64_t(step), candidate.target->submap->id, candidate.source->submap->id});
        init.push(candidate.init_T_target_source.matrix());
        candidates.push_back(candidate);
      }
      const size_t num_evaluated = gate->evaluated.size();
      start = std::chrono::steady_clock::now();
      gate->run_one_round();
      loops_ms += elapsed_ms(start);

      size_t num_accepted = 0;
      for (size_t i = num_evaluated; i < gate->evaluated.size(); i++) {
        const auto [target, source, error, inlier_fraction] = gate->evaluated[i];
        const auto candidate = std::find_if(candidates.begin(), candidates.end(), [&](const auto& c) { return c.target->submap->id == target && c.source->submap->id == source; });
        const auto [pose, error2, inlier_fraction2] = evaluate(mapping.params, *candidate);
        const bool accepted = inlier_fraction >= mapping.params.min_inliear_fraction;
        if (error != error2 || inlier_fraction != inlier_fraction2) {
          throw std::runtime_error("the copy of evaluate_candidate has another result");
        }
        if (accepted) {
          const auto factor = std::dynamic_pointer_cast<gtsam::BetweenFactor<gtsam::Pose3>>(mapping.detected_loops.values.at(num_accepted++));
          if (factor->key<1>() != X(target) || factor->key<2>() != X(source) || !factor->measured().equals(pose, 0.0)) {
            throw std::runtime_error("unexpected loop factor");
          }
        }
        evaluated.insert(evaluated.end(), {int64_t(step), int64_t(target), int64_t(source), accepted});
        inliers.push(inlier_fraction);
        result.push(pose.matrix());
      }
      if (num_accepted != mapping.detected_loops.values.size()) {
        throw std::runtime_error("unexpected number of loop factors");
      }
    }

    // Calls optimize()
    const std::string saved = "/tmp/dump_" + c.name;
    mapping.save(saved);
    push_poses(mapping);
    if (c.save) {
      std::filesystem::remove_all(dir + "/dump");
      std::filesystem::remove(saved + "/graph.bin");
      std::filesystem::remove(saved + "/values.bin");
      std::filesystem::copy(saved, dir + "/dump", std::filesystem::copy_options::recursive);
    }
    std::filesystem::remove_all(saved);
    gate->finish();
  }

  drift.save(dir + "/drift.npy", {4, 4});
  save_ints(dir + "/found.npy", found, 3);
  init.save(dir + "/init_t_target_source.npy", {4, 4});
  save_ints(dir + "/evaluated.npy", evaluated, 4);
  inliers.save(dir + "/inlier_fractions.npy");
  result.save(dir + "/t_target_source.npy", {4, 4});
  poses.save(dir + "/t_world_origin.npy", {4, 4});

  std::cout << c.name << ": " << found.size() / 3 << " candidates, " << insert_ms << " ms insert, " << loops_ms << " ms loops; evaluated:";
  for (size_t i = 0; i < inliers.n; i++) {
    std::cout << " " << evaluated[4 * i + 1] << "-" << evaluated[4 * i + 2] << (evaluated[4 * i + 3] ? "+" : "x") << std::round(inliers.data[i] * 100);
  }
  std::cout << std::endl;
}

int main(int argc, char** argv) {
  const std::string out = std::string(argv[2]) + "/mapping/";
  write_config();
  std::filesystem::create_directories(out + "config");
  for (const auto& file : std::vector<std::string>{"config.json", "config_sensors.json", "config_preprocess.json", SUB_MAPPING, GLOBAL_MAPPING}) {
    std::filesystem::copy_file(CONFIG + "/" + file, out + "config/" + file, std::filesystem::copy_options::overwrite_existing);
  }

  SubMappingRecorder default_mapping{"default submapping", {0, 2}};
  const std::string options_dir = out + "submapping/options";
  write_case_config(options_dir, SUB_MAPPING, [](glim::Config& config) {
    const std::string module = "sub_mapping";
    config.override_param<double>(module, "keyframe_update_interval_rot", 0.05);
    config.override_param<double>(module, "keyframe_update_interval_trans", 0.25);
    config.override_param<int>(module, "max_num_keyframes", 12);
    config.override_param<int>(module, "max_num_voxels", 6000);
    config.override_param<double>(module, "adaptive_max_num_voxels", -1.0);
    config.override_param<double>(module, "submap_voxel_resolution", 1.0);
    config.override_param<double>(module, "min_dist_in_voxel", 0.05);
    config.override_param<int>(module, "max_num_points_in_voxel", 5);
    config.override_param<int>(module, "submap_target_num_points", -1);
  });
  SubMappingRecorder options_mapping{"options submapping", {}};

  // The odometry, see dump_odometry.cpp
  Frames all;
  {
    glim::TimeKeeper time_keeper;
    glim::CloudPreprocessor preprocessor{glim::CloudPreprocessorParams()};
    glim::OdometryEstimationCPU odometry{glim::OdometryEstimationCPUParams()};
    std::deque<std::pair<int, glim::PreprocessedFrame::Ptr>> waiting;
    double last_imu_time = -1.0;
    const auto insert = [&](const std::vector<EstimationFrame::ConstPtr>& marginalized) {
      for (const auto& frame : marginalized) {
        all.frames.push_back(frame->clone_wo_points());
        default_mapping.insert(frame);
        // The first part of the bag is enough for the other parameters.
        if (frame->id < 100) {
          options_mapping.insert(frame);
        }
      }
    };
    const auto process = [&](bool end_of_sequence) {
      while (!waiting.empty() && (end_of_sequence || waiting.front().second->scan_end_time <= last_imu_time)) {
        const auto [scan, frame] = waiting.front();
        waiting.pop_front();
        std::vector<EstimationFrame::ConstPtr> marginalized;
        if (odometry.insert_frame(frame, marginalized)) {
          all.scan_ids.push_back(scan);
        }
        insert(marginalized);
      }
    };
    rosbag2_cpp::Reader reader;
    reader.open("/bag");
    int num_read = 0;
    while (reader.has_next()) {
      const auto message = reader.read_next();
      const rclcpp::SerializedMessage serialized(*message->serialized_data);
      if (message->topic_name == "/os_cloud_node/imu") {
        sensor_msgs::msg::Imu msg;
        rclcpp::Serialization<sensor_msgs::msg::Imu>().deserialize_message(&serialized, &msg);
        const auto &a = msg.linear_acceleration, &w = msg.angular_velocity;
        const double stamp = msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9;
        if (time_keeper.validate_imu_stamp(stamp)) {
          last_imu_time = stamp;
          odometry.insert_imu(stamp, {a.x, a.y, a.z}, {w.x, w.y, w.z});
        }
      } else if (message->topic_name == "/os_cloud_node/points") {
        sensor_msgs::msg::PointCloud2 msg;
        rclcpp::Serialization<sensor_msgs::msg::PointCloud2>().deserialize_message(&serialized, &msg);
        const auto raw = glim::extract_raw_points(msg);
        if (!time_keeper.process(raw)) {
          throw std::runtime_error("scan with an invalid stamp");
        }
        waiting.emplace_back(num_read++, preprocessor.preprocess(raw));
      }
      process(false);
    }
    process(true);
    insert(odometry.get_remaining_frames());
  }
  all.save(out + "frames");
  default_mapping.finish(out + "submapping/default");
  options_mapping.finish(options_dir);
  const auto& submaps = default_mapping.submaps;

  // The drift is that of a bad odometry: at the end 11 degrees and 2 m.
  const gtsam::Vector6 drift = (gtsam::Vector6() << 0.0, 0.0, 0.005, 0.03, -0.04, 0.01).finished();
  for (const GlobalCase& c : {
         GlobalCase{"bag_vgicp"},
         GlobalCase{"bag_gicp", set<std::string>("registration_type", "GICP")},
         GlobalCase{"bag_drift", all_of({set<double>("max_neighbor_dist", 8.0), set<double>("min_inliear_fraction", 0.88)}), drift},
       }) {
    run_global(out + "global/" + c.name, c, submaps);
  }

  // A short sequence for the tests that always run: thinned submaps from the places that the bag visits
  // several times, each with its first, middle and last frame.
  std::mt19937 mt;
  std::vector<SubMap::Ptr> few;
  std::vector<int64_t> few_frames;
  Stack few_poses;
  std::filesystem::create_directories(out + "few");
  for (int i : {0, 1, 2, 10, 18, 19, 20, 21, 22, 29, 35, 36, 37}) {
    auto submap = std::make_shared<SubMap>(*submaps.at(i));
    submap->frame = gtsam_points::random_sampling(submap->frame, 4000.0 / submap->frame->size(), mt);
    submap->frames = {submap->frames.front(), submap->origin_frame(), submap->frames.back()};
    submap->odom_frames = submap->frames;
    for (const auto& frame : submap->frames) few_frames.push_back(frame->id);
    save_cloud(out + "few/" + std::to_string(few.size()) + "_", *submap->frame);
    for (const auto& pose : {submap->T_world_origin, submap->T_origin_endpoint_L, submap->T_origin_endpoint_R}) few_poses.push(pose.matrix());
    few.push_back(submap);
  }
  save_ints(out + "few/frame_ids.npy", few_frames, 3);
  few_poses.save(out + "few/poses.npy", {4, 4});

  const auto small = [](const std::vector<Override>& more) {
    std::vector<Override> changes = {set<double>("min_travel_dist", 20.0), set<int>("subsample_target", 1500)};
    changes.insert(changes.end(), more.begin(), more.end());
    return all_of(changes);
  };
  const gtsam::Vector6 few_drift = 3.0 * drift;
  GlobalCase saved{"few_vgicp", small({})};
  saved.save = true;
  for (const GlobalCase& c : {
         saved,
         GlobalCase{"few_gicp", small({set<std::string>("registration_type", "GICP"), set<int>("subsample_target", -1), set<double>("subsample_rate", 0.3)})},
         GlobalCase{"few_drift", small({set<double>("max_neighbor_dist", 8.0), set<double>("min_inliear_fraction", 0.68), set<double>("isam2_relinearize_thresh", 0.01)}), few_drift},
         GlobalCase{"few_drift_gicp", small({set<std::string>("registration_type", "GICP"), set<double>("gicp_max_correspondence_dist", 0.5), set<double>("min_inliear_fraction", 0.28), set<double>("max_neighbor_dist", 8.0)}), few_drift},
         GlobalCase{"few_buffer", small({set<int>("loop_candidate_eval_per_thread", 1), set<int>("loop_candidate_buffer_size", 3)})},
         GlobalCase{"few_disabled", small({set<bool>("enable_optimization", false)}), few_drift},
       }) {
    run_global(out + "global/" + c.name, c, few);
  }
  return 0;
}
