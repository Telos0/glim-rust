// Stage 7, global mapping with matching cost factors, on a bag.
//
// The input is made once by the CPU odometry and the submapping "passthrough" (6 minutes), and kept in
// global_mapping/submaps. Its points are rounded to f32 before C++ uses them, so that both sides get the same.
// Delete that directory to make it again.
#include <chrono>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <functional>
#include <iostream>
#include <map>
#include <set>

#include <gtsam/inference/Symbol.h>
#include <gtsam/navigation/ImuFactor.h>
#include <gtsam/nonlinear/PriorFactor.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam_points/factors/integrated_vgicp_factor.hpp>
#include <gtsam_points/factors/linear_damping_factor.hpp>
#include <gtsam_points/factors/rotate_vector3_factor.hpp>
#include <gtsam_points/optimizers/isam2_ext.hpp>
#include <gtsam_points/types/gaussian_voxelmap_cpu.hpp>
#include <gtsam_points/types/point_cloud_cpu.hpp>

#include <glim/common/imu_integration.hpp>
#include <glim/mapping/global_mapping.hpp>
#include <glim/mapping/sub_mapping_passthrough.hpp>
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
using glim::GlobalMapping;
using glim::SubMap;
using gtsam::Symbol;
using gtsam::symbol_shorthand::X;

const std::string ORIGINAL_CONFIG = "/root/ros2_ws/install/glim/share/glim/config";
const std::string CONFIG = "/tmp/config";
const std::string GLOBAL_MAPPING = "config_global_mapping.json";

using Override = std::function<void(glim::Config&)>;

void save_ints(const std::string& path, const std::vector<int64_t>& v, size_t columns = 1) {
  save_npy(path, columns == 1 ? std::vector<size_t>{v.size()} : std::vector<size_t>{v.size() / columns, columns}, v);
}

template <typename T>
std::vector<T> load(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) throw std::runtime_error("cannot open " + path);
  const std::vector<char> bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  uint16_t header;
  std::memcpy(&header, &bytes[8], 2);
  std::vector<T> data((bytes.size() - 10 - header) / sizeof(T));
  std::memcpy(data.data(), &bytes[10 + header], data.size() * sizeof(T));
  return data;
}

// The same configuration as dump_mapping.cpp
void write_config() {
  std::filesystem::remove_all(CONFIG);
  std::filesystem::copy(ORIGINAL_CONFIG, CONFIG, std::filesystem::copy_options::recursive);

  glim::Config global(ORIGINAL_CONFIG + "/config.json");
  global.override_param<std::string>("global", "config_odometry", "config_odometry_cpu.json");
  global.override_param<std::string>("global", "config_sub_mapping", "config_sub_mapping_passthrough.json");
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

  glim::GlobalConfig::instance(CONFIG, true);
}

// The points and covariances of a submap as f32
void save_cloud(const std::string& prefix, const gtsam_points::PointCloud& cloud) {
  std::vector<float> points, covs;
  for (size_t i = 0; i < cloud.size(); i++) {
    const auto& p = cloud.points[i];
    const auto& c = cloud.covs[i];
    for (const double x : {p.x(), p.y(), p.z()}) points.push_back(x);
    for (const double x : {c(0, 0), c(0, 1), c(0, 2), c(1, 1), c(1, 2), c(2, 2)}) covs.push_back(x);
  }
  save_npy(prefix + "points.npy", {cloud.size(), 3}, points);
  save_npy(prefix + "covs.npy", {cloud.size(), 6}, covs);
}

// Runs odometry and submapping. Of the frames, only the first, middle and last one of each submap are kept.
void make_submaps(const std::string& dir) {
  std::vector<SubMap::Ptr> submaps;
  Stack imu;
  {
    glim::SubMappingPassthrough mapping{glim::SubMappingPassthroughParams()};
    glim::TimeKeeper time_keeper;
    glim::CloudPreprocessor preprocessor{glim::CloudPreprocessorParams()};
    glim::OdometryEstimationCPU odometry{glim::OdometryEstimationCPUParams()};
    std::deque<glim::PreprocessedFrame::Ptr> waiting;
    double last_imu_time = -1.0;
    const auto insert = [&](const std::vector<EstimationFrame::ConstPtr>& marginalized) {
      for (const auto& frame : marginalized) {
        mapping.insert_frame(frame);
        for (const auto& submap : mapping.get_submaps()) submaps.push_back(submap);
      }
    };
    const auto process = [&](bool end_of_sequence) {
      while (!waiting.empty() && (end_of_sequence || waiting.front()->scan_end_time <= last_imu_time)) {
        std::vector<EstimationFrame::ConstPtr> marginalized;
        odometry.insert_frame(waiting.front(), marginalized);
        waiting.pop_front();
        insert(marginalized);
      }
    };
    rosbag2_cpp::Reader reader;
    reader.open("/bag");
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
          imu.push((Eigen::Matrix<double, 7, 1>() << stamp, a.x, a.y, a.z, w.x, w.y, w.z).finished());
        }
      } else if (message->topic_name == "/os_cloud_node/points") {
        sensor_msgs::msg::PointCloud2 msg;
        rclcpp::Serialization<sensor_msgs::msg::PointCloud2>().deserialize_message(&serialized, &msg);
        const auto raw = glim::extract_raw_points(msg);
        if (!time_keeper.process(raw)) {
          throw std::runtime_error("scan with an invalid stamp");
        }
        waiting.push_back(preprocessor.preprocess(raw));
      }
      process(false);
    }
    process(true);
    insert(odometry.get_remaining_frames());
    for (const auto& submap : mapping.submit_end_of_sequence()) submaps.push_back(submap);
  }

  const std::string partial = dir + ".partial";
  std::filesystem::remove_all(partial);
  std::filesystem::create_directories(partial);
  Stack poses, frame_poses, frames;
  for (size_t i = 0; i < submaps.size(); i++) {
    const auto& submap = submaps[i];
    save_cloud(partial + "/" + std::to_string(i) + "_", *submap->frame);
    for (const auto& pose : {submap->T_world_origin, submap->T_origin_endpoint_L, submap->T_origin_endpoint_R}) poses.push(pose.matrix());
    for (const auto& frame : {submap->frames.front(), submap->origin_frame(), submap->frames.back()}) {
      frame_poses.push(frame->T_world_imu.matrix());
      frames.push((Eigen::Matrix<double, 11, 1>() << double(frame->id), frame->stamp, frame->v_world_imu, frame->imu_bias).finished());
    }
  }
  poses.save(partial + "/poses.npy", {4, 4});
  frame_poses.save(partial + "/frame_poses.npy", {4, 4});
  frames.save(partial + "/frames.npy", {11});
  imu.save(partial + "/imu.npy", {7});
  std::filesystem::rename(partial, dir);
}

std::vector<SubMap::Ptr> load_submaps(const std::string& dir) {
  using Pose = Eigen::Matrix<double, 4, 4, Eigen::RowMajor>;
  const auto poses = load<double>(dir + "/poses.npy"), frame_poses = load<double>(dir + "/frame_poses.npy"), frames = load<double>(dir + "/frames.npy");
  const auto pose = [](const std::vector<double>& data, size_t i) { return Eigen::Isometry3d(Eigen::Matrix4d(Eigen::Map<const Pose>(&data[16 * i]))); };

  std::vector<SubMap::Ptr> submaps;
  for (size_t i = 0; i < poses.size() / 48; i++) {
    auto submap = std::make_shared<SubMap>();
    submap->id = i;
    submap->T_world_origin = pose(poses, 3 * i);
    submap->T_origin_endpoint_L = pose(poses, 3 * i + 1);
    submap->T_origin_endpoint_R = pose(poses, 3 * i + 2);
    for (size_t j = 3 * i; j < 3 * i + 3; j++) {
      auto frame = std::make_shared<EstimationFrame>();
      const double* values = &frames[11 * j];
      frame->id = values[0];
      frame->stamp = values[1];
      frame->T_lidar_imu = Eigen::Translation3d(-0.006, 0.012, -0.008) * Eigen::Isometry3d::Identity();
      frame->frame_id = glim::FrameID::IMU;
      frame->set_T_world_sensor(glim::FrameID::IMU, pose(frame_poses, j));
      frame->v_world_imu = Eigen::Map<const Eigen::Vector3d>(values + 2);
      frame->imu_bias = Eigen::Map<const Eigen::Matrix<double, 6, 1>>(values + 5);
      submap->frames.push_back(frame);
    }
    submap->odom_frames = submap->frames;

    const std::string prefix = dir + "/" + std::to_string(i) + "_";
    const auto p = load<float>(prefix + "points.npy"), c = load<float>(prefix + "covs.npy");
    std::vector<Eigen::Vector4d> points;
    std::vector<Eigen::Matrix4d> covs;
    for (size_t k = 0; k < p.size() / 3; k++) {
      points.emplace_back(p[3 * k], p[3 * k + 1], p[3 * k + 2], 1.0);
      const float* v = &c[6 * k];
      Eigen::Matrix4d cov = Eigen::Matrix4d::Zero();
      cov.topLeftCorner<3, 3>() << v[0], v[1], v[2], v[1], v[3], v[4], v[2], v[4], v[5];
      covs.push_back(cov);
    }
    auto cloud = std::make_shared<gtsam_points::PointCloudCPU>(points);
    cloud->add_covs(covs);
    submap->frame = cloud;
    submaps.push_back(submap);
  }
  return submaps;
}

struct Case {
  std::string name;
  std::string config;  // The preset that `change` starts from
  Override change = [](glim::Config&) {};
  int first = 0, last = 37;  // Submaps
  int num_points = 4000;     // Random points of each submap, or 0 for all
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

struct Recorder {
  Stack poses, between_measured, between_information;
  std::vector<int64_t> num_factors;  // After each step
  std::vector<int64_t> factors;      // [kind, 5 keys], a key is 1000 * letter + number, or 0
  size_t num_seen = 0;

  void push(const GlobalMapping& mapping) {
    for (const auto& submap : mapping.submaps) {
      poses.push(submap->T_world_origin.matrix());
    }
    const auto& graph = mapping.isam2->getFactorsUnsafe();
    num_factors.push_back(graph.size());
    for (; num_seen < graph.size(); num_seen++) {
      push_factor(graph[num_seen]);
    }
  }

  void push_factor(const gtsam::NonlinearFactor::shared_ptr& f) {
    int kind = -1;
    const auto between = std::dynamic_pointer_cast<gtsam::BetweenFactor<gtsam::Pose3>>(f);
    if (std::dynamic_pointer_cast<gtsam_points::LinearDampingFactor>(f)) kind = 0;
    if (between || std::dynamic_pointer_cast<gtsam::BetweenFactor<gtsam::imuBias::ConstantBias>>(f) || std::dynamic_pointer_cast<gtsam::BetweenFactor<gtsam::Vector3>>(f)) kind = 1;
    if (std::dynamic_pointer_cast<gtsam::PriorFactor<gtsam::imuBias::ConstantBias>>(f)) kind = 2;
    if (std::dynamic_pointer_cast<gtsam_points::RotateVector3Factor>(f)) kind = 3;
    if (std::dynamic_pointer_cast<gtsam::ImuFactor>(f)) kind = 4;
    if (std::dynamic_pointer_cast<gtsam_points::IntegratedVGICPFactor>(f)) kind = 5;
    if (kind < 0) throw std::runtime_error("unknown factor");
    factors.push_back(kind);
    for (size_t i = 0; i < 5; i++) {
      factors.push_back(i < f->keys().size() ? 1000 * Symbol(f->keys()[i]).chr() + Symbol(f->keys()[i]).index() : 0);
    }
    if (between) {
      between_measured.push(between->measured().matrix());
      const auto noise = std::dynamic_pointer_cast<gtsam::noiseModel::Gaussian>(between->noiseModel());
      between_information.push(noise->information());
    }
  }
};

void run(const std::string& out, const Case& c, const std::vector<SubMap::Ptr>& submaps, const std::vector<double>& imu) {
  const std::string dir = out + "cases/" + c.name;
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  glim::Config config(ORIGINAL_CONFIG + "/" + c.config);
  config.override_param<std::string>("global_mapping", "registration_error_factor_type", "VGICP");
  c.change(config);
  config.save(CONFIG + "/" + GLOBAL_MAPPING);
  config.save(dir + "/" + GLOBAL_MAPPING);

  std::mt19937 mt;
  Recorder recorder;
  Stack drift;
  std::vector<double> ms;
  const auto timed = [&](const std::function<void()>& f) {
    const auto start = std::chrono::steady_clock::now();
    f();
    ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
  };

  GlobalMapping mapping{glim::GlobalMappingParams()};
  for (size_t i = 0; i < imu.size(); i += 7) {
    mapping.insert_imu(imu[i], Eigen::Vector3d(&imu[i + 1]), Eigen::Vector3d(&imu[i + 4]));
  }
  for (int id = c.first; id <= c.last; id++) {
    const Eigen::Isometry3d D(gtsam::Pose3::Expmap(double(id - c.first) * c.drift).matrix());
    drift.push(D.matrix());
    auto submap = std::make_shared<SubMap>(*submaps.at(id));
    submap->T_world_origin = D * submap->T_world_origin;
    for (auto& frame : submap->frames) {
      auto moved = std::make_shared<EstimationFrame>(*frame);
      moved->set_T_world_sensor(glim::FrameID::IMU, D * frame->T_world_imu);
      moved->v_world_imu = D.linear() * frame->v_world_imu;
      frame = moved;
    }
    submap->odom_frames = submap->frames;
    if (c.num_points) {
      submap->frame = gtsam_points::random_sampling(submap->frame, double(c.num_points) / submap->frame->size(), mt);
    }
    timed([&] { mapping.insert_submap(submap); });
    recorder.push(mapping);
  }
  for (int i = 0; i < 3; i++) {
    timed([&] { mapping.optimize(); });
    recorder.push(mapping);
  }
  timed([&] { mapping.find_overlapping_submaps(mapping.params.min_implicit_loop_overlap); });
  recorder.push(mapping);
  timed([&] { mapping.optimize(); });
  recorder.push(mapping);

  // All variables, the disabled optimizer included
  std::vector<int64_t> keys;
  Stack values;
  const auto estimate = mapping.isam2->calculateEstimate();
  for (const auto& value : estimate) {
    const Symbol key(value.key);
    keys.push_back(1000 * key.chr() + key.index());
    Eigen::Matrix<double, 12, 1> v = Eigen::Matrix<double, 12, 1>::Zero();
    if (key.chr() == 'x' || key.chr() == 'e') {
      const Eigen::Matrix<double, 3, 4, Eigen::RowMajor> m = estimate.at<gtsam::Pose3>(key).matrix().topRows<3>();
      v = Eigen::Map<const Eigen::Matrix<double, 12, 1>>(m.data());
    } else if (key.chr() == 'v') {
      v.head<3>() = estimate.at<gtsam::Vector3>(key);
    } else {
      v.head<6>() = estimate.at<gtsam::imuBias::ConstantBias>(key).vector();
    }
    values.push(v);
  }

  if (c.save) {
    mapping.save("/tmp/saved");  // Calls optimize()
    recorder.push(mapping);
    for (const std::string file : {"graph.txt", "odom_imu.txt", "odom_lidar.txt", "traj_imu.txt", "traj_lidar.txt"}) {
      std::filesystem::copy_file("/tmp/saved/" + file, dir + "/" + file);
    }
    std::filesystem::remove_all("/tmp/saved");
  }

  save_ints(dir + "/submaps.npy", {c.first, c.last, c.num_points});
  drift.save(dir + "/drift.npy", {4, 4});
  recorder.poses.save(dir + "/t_world_origin.npy", {4, 4});
  save_ints(dir + "/num_factors.npy", recorder.num_factors);
  save_ints(dir + "/factors.npy", recorder.factors, 6);
  recorder.between_measured.save(dir + "/between_measured.npy", {4, 4});
  recorder.between_information.save(dir + "/between_information.npy", {6, 6});
  save_ints(dir + "/keys.npy", keys);
  values.save(dir + "/values.npy", {12});

  std::map<int64_t, int> kinds;
  std::set<std::pair<int64_t, int64_t>> dampings;
  int isolated = 0;
  for (size_t i = 0; i < recorder.factors.size(); i += 6) {
    const auto* f = &recorder.factors[i];
    kinds[f[0]]++;
    if (f[0] == 0) dampings.insert({i / 6, f[1]});
    if (f[0] == 1 && f[1] / 1000 == 'x' && f[2] / 1000 == 'x') isolated++;
  }
  const auto relative = [&](const Eigen::Isometry3d& a, const Eigen::Isometry3d& b) { return Eigen::Vector3d((a.inverse() * b).translation()); };
  std::cout << c.name << ": ";
  for (const auto& [kind, n] : kinds) std::cout << "kind " << kind << " x" << n << ", ";
  std::cout << isolated << " between submaps, dampings:";
  for (const auto& [i, key] : dampings) std::cout << " " << i << ":" << key;
  if (c.last - c.first > 36) {
    const auto& s = mapping.submaps;
    const Eigen::Vector3d truth = relative(submaps[1]->T_world_origin, submaps[37]->T_world_origin);
    std::cout << "; submaps 1-37 off by " << (relative(s[1]->T_world_origin, s[37]->T_world_origin) - truth).norm() << " m";
  }
  double total = 0.0;
  for (const double t : ms) total += t;
  std::cout << "; " << total << " ms, longest " << *std::max_element(ms.begin(), ms.end()) << std::endl;
}

int main(int argc, char** argv) {
  // The constructor of GlobalMapping creates CUDA streams even if no factor uses the GPU. Without a device it
  // only prints warnings.
  setenv("CUDA_VISIBLE_DEVICES", "", 1);
  std::cerr.setstate(std::ios::failbit);

  const std::string out = std::string(argv[2]) + "/global_mapping/";
  write_config();
  std::filesystem::create_directories(out + "config");
  for (const std::string file : {"config.json", "config_sensors.json"}) {
    std::filesystem::copy_file(CONFIG + "/" + file, out + "config/" + file, std::filesystem::copy_options::overwrite_existing);
  }
  if (!std::filesystem::exists(out + "submaps")) {
    make_submaps(out + "submaps");
  }
  const auto submaps = load_submaps(out + "submaps");
  const auto imu = load<double>(out + "submaps/imu.npy");

  const std::string GPU = "config_global_mapping_gpu.json", CPU = "config_global_mapping_cpu.json";
  const auto no_imu = set<bool>("enable_imu", false);
  // That of bag_drift in dump_mapping.cpp: at the end 11 degrees and 2 m.
  const gtsam::Vector6 drift = (gtsam::Vector6() << 0.0, 0.0, 0.005, 0.03, -0.04, 0.01).finished();

  Case saved{"gpu_preset", GPU};
  saved.save = true;
  std::vector<Case> cases = {
    saved,
    Case{"gpu_preset_dense", GPU, all_of({}), 0, 9, 0},
    Case{"cpu_preset", CPU, all_of({}), 0, 37, 0},
    Case{"no_imu", GPU, no_imu},
    Case{"small_overlap", GPU, all_of({set<double>("submap_voxel_resolution_max", 0.5), set<int>("submap_voxelmap_levels", 1)})},
    Case{"between_none", GPU, all_of({set<bool>("create_between_factors", true), set<std::string>("between_registration_type", "NONE"), set<double>("max_implicit_loop_distance", 6.0)}), 0, 12},
    Case{"undamped", GPU, all_of({no_imu, set<double>("init_pose_damping_scale", 0.0)}), 0, 12},
    Case{"recovery", GPU, all_of({no_imu, set<double>("randomsampling_rate", 5e-4), set<double>("submap_voxel_resolution", 100.0), set<double>("submap_voxel_resolution_max", 100.0), set<int>("submap_voxelmap_levels", 1)}), 3, 20},
    Case{"drift", GPU, all_of({}), 0, 37, 4000, drift},
    Case{"drift_cpu", CPU, all_of({}), 0, 37, 0, drift},
    Case{"options", GPU, all_of({set<double>("randomsampling_rate", 0.5), set<int>("submap_voxelmap_levels", 3), set<double>("submap_voxelmap_scaling_factor", 1.5), set<double>("submap_voxel_resolution_dmin", 2.0), set<double>("submap_voxel_resolution_dmax", 8.0), set<double>("max_implicit_loop_distance", 15.0), set<double>("min_implicit_loop_overlap", 0.4), set<int>("isam2_relinearize_skip", 2), set<double>("isam2_relinearize_thresh", 0.01)}), 0, 37, 2000, drift},
    Case{"disabled", GPU, set<bool>("enable_optimization", false), 0, 12, 4000, drift},
  };
  // Set by hand to repeat a single case.
  const std::string only = std::getenv("CASE") ? std::getenv("CASE") : "";
  for (const auto& c : cases) {
    if (only.empty() || only == c.name) {
      run(out, c, submaps, imu);
    }
  }
  return 0;
}
