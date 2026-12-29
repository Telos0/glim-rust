// The default submapping (glim::SubMapping) on a bag, state after every frame.
//
// The frames are those of dump_mapping (golden/data/mapping/frames), with their points computed again from the
// bag. So this needs no odometry.
//
// The GPU variant runs without a GPU: sub_mapping.cpp is compiled again here, with CPU classes in place of the
// GPU ones. Everything else in the GPU branches is the original code.
#include <chrono>
#include <climits>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <iostream>

#include <gtsam/inference/Symbol.h>
#include <gtsam/linear/HessianFactor.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/LinearContainerFactor.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam_points/config.hpp>
#include <gtsam_points/cuda/cuda_stream.hpp>
#include <gtsam_points/cuda/stream_temp_buffer_roundrobin.hpp>
#include <gtsam_points/factors/integrated_gicp_factor.hpp>
#include <gtsam_points/factors/integrated_vgicp_factor.hpp>
#include <gtsam_points/factors/integrated_vgicp_factor_gpu.hpp>
#include <gtsam_points/optimizers/levenberg_marquardt_ext.hpp>
#include <gtsam_points/types/gaussian_voxelmap_cpu.hpp>
#include <gtsam_points/types/gaussian_voxelmap_gpu.hpp>
#include <gtsam_points/types/point_cloud_cpu.hpp>
#include <gtsam_points/types/point_cloud_gpu.hpp>

#include <glim/common/cloud_covariance_estimation.hpp>
#include <glim/common/cloud_deskewing.hpp>
#include <glim/common/imu_integration.hpp>
#include <glim/mapping/callbacks.hpp>
#include <glim/mapping/sub_mapping_base.hpp>
#include <glim/preprocess/cloud_preprocessor.hpp>
#include <glim/util/config.hpp>
#include <glim/util/convert_to_string.hpp>
#include <glim/util/ros_cloud_converter.hpp>
#include <glim/util/time_keeper.hpp>
#include <spdlog/spdlog.h>

#include <rclcpp/serialization.hpp>
#include <rosbag2_cpp/reader.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

#include "stack.hpp"

#ifndef GTSAM_POINTS_USE_CUDA
#error "the GPU branches of sub_mapping.cpp would be left out"
#endif

namespace gtsam_points {
struct NoStream {};
struct NoStreams {
  explicit NoStreams(int) {}
  std::pair<int, int> get_stream_buffer() { return {}; }
};
struct CloudInPlaceOfGPU {
  static PointCloudCPU::Ptr clone(const PointCloud& cloud, NoStream&) { return PointCloudCPU::clone(cloud); }
};
struct VoxelMapInPlaceOfGPU : public GaussianVoxelMapCPU {
  VoxelMapInPlaceOfGPU(double resolution, int, int, double, NoStream&) : GaussianVoxelMapCPU(resolution) {}
};
struct FactorInPlaceOfGPU : public IntegratedVGICPFactor {
  FactorInPlaceOfGPU(gtsam::Key target, gtsam::Key source, const GaussianVoxelMap::ConstPtr& map, const PointCloud::ConstPtr& cloud, int, int)
  : IntegratedVGICPFactor(target, source, map, cloud) {}
};
}  // namespace gtsam_points

#define CUDAStream NoStream
#define StreamTempBufferRoundRobin NoStreams
#define PointCloudGPU CloudInPlaceOfGPU
#define GaussianVoxelMapGPU VoxelMapInPlaceOfGPU
#define IntegratedVGICPFactorGPU FactorInPlaceOfGPU
#define SubMappingParams SubMappingParamsNoGPU
#define SubMapping SubMappingNoGPU
#include "/root/ros2_ws/src/glim/src/glim/mapping/sub_mapping.cpp"

using glim::EstimationFrame;
using glim::SubMap;

const std::string ORIGINAL_CONFIG = "/root/ros2_ws/install/glim/share/glim/config";
const std::string FILE_NAME = "config_sub_mapping.json";
const std::string MODULE = "sub_mapping";

void save_ints(const std::string& path, const std::vector<int64_t>& v, size_t columns = 1) {
  save_npy(path, columns == 1 ? std::vector<size_t>{v.size()} : std::vector<size_t>{v.size() / columns, columns}, v);
}

// Reads the data of a file that npy.hpp has written.
template <typename T>
std::vector<T> load(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  std::string header;
  if (!std::getline(ifs, header)) throw std::runtime_error("failed to read " + path);
  const std::string bytes((std::istreambuf_iterator<char>(ifs)), {});
  std::vector<T> data(bytes.size() / sizeof(T));
  std::memcpy(data.data(), bytes.data(), bytes.size());
  return data;
}

// xx xy xz yy yz zz
Eigen::Matrix<double, 6, 1> triangle(const Eigen::Matrix4d& c) {
  return (Eigen::Matrix<double, 6, 1>() << c(0, 0), c(0, 1), c(0, 2), c(1, 1), c(1, 2), c(2, 2)).finished();
}

// Sums over points, normals and covariances
Eigen::Matrix<double, 12, 1> cloud_sums(const gtsam_points::PointCloud& cloud) {
  Eigen::Matrix<double, 12, 1> sum = Eigen::Matrix<double, 12, 1>::Zero();
  for (size_t i = 0; i < cloud.size(); i++) {
    sum.head<3>() += cloud.points[i].head<3>();
    sum.segment<3>(3) += cloud.normals[i].head<3>();
    sum.tail<6>() += triangle(cloud.covs[i]);
  }
  return sum;
}

void save_cloud(const std::string& prefix, const gtsam_points::PointCloud& cloud) {
  Stack points, normals, covs;
  for (size_t i = 0; i < cloud.size(); i++) {
    points.push(cloud.points[i].head<3>());
    normals.push(cloud.normals[i].head<3>());
    covs.push(triangle(cloud.covs[i]));
  }
  points.save(prefix + "points.npy", {3});
  normals.save(prefix + "normals.npy", {3});
  covs.save(prefix + "covs.npy", {6});
}

struct Case {
  std::string name;
  std::string original;  // config_sub_mapping_cpu.json or _gpu.json
  std::function<void(glim::Config&)> change = [](glim::Config&) {};
  int num_frames = INT_MAX;
  std::vector<int> clouds = {};  // Submaps of which the points are written
};

// Writes the configuration of the case and makes it the current one.
void use_config(const std::string& dir, const Case& c) {
  std::filesystem::create_directories(dir);
  glim::Config sub_mapping(ORIGINAL_CONFIG + "/" + c.original);
  c.change(sub_mapping);
  sub_mapping.save(dir + "/" + FILE_NAME);

  glim::Config sensors(ORIGINAL_CONFIG + "/config_sensors.json");
  sensors.override_param<std::vector<double>>("sensors", "T_lidar_imu", {-0.006, 0.012, -0.008, 0.0, 0.0, 0.0, 1.0});
  sensors.save(dir + "/config_sensors.json");

  glim::Config preprocess(ORIGINAL_CONFIG + "/config_preprocess.json");
  preprocess.override_param<int>("preprocess", "num_threads", 1);
  preprocess.save(dir + "/config_preprocess.json");

  glim::Config global(ORIGINAL_CONFIG + "/config.json");
  global.override_param<std::string>("global", "config_sub_mapping", FILE_NAME);
  global.save(dir + "/config.json");
  // Creates the instance again, which reads config.json.
  glim::GlobalConfig::instance(dir, true);
}

struct Recorder {
  const Case c;
  const std::string dir;
  std::unique_ptr<glim::SubMappingNoGPU> mapping;
  double ms = 0.0;

  // After each inserted frame: [frames, keyframes, factors] of the unfinished submap
  std::vector<int64_t> state;
  // Before each inserted frame: overlap of the frame that is waiting with the last keyframe, or -1
  Stack overlap;
  // Cost of the factors that each inserted frame added, at the poses of the odometry
  Stack added_error;
  size_t num_factors = 0;
  // The smoothed trajectories of the frames
  std::vector<int64_t> imu_rate_num;
  Stack imu_rate;
  // Per keyframe: [index within the submap, points, voxels of each level]
  std::vector<int64_t> keyframes;
  Stack keyframe_sums, voxel_sums;  // over the points; over the voxels [mean, covariance] of all levels
  // [submap, iterations, inner iterations, cost, change, lambda, solved]
  Stack optimizer_log;

  std::vector<int64_t> created_at;  // The last inserted frame, or -1 for the end of the sequence
  std::vector<SubMap::Ptr> submaps;

  Recorder(const Case& c, const std::string& out) : c(c), dir(out + c.name) {
    use_config(dir, c);
    mapping = std::make_unique<glim::SubMappingNoGPU>(glim::SubMappingParamsNoGPU());
  }

  void on_keyframe(int index, const EstimationFrame& keyframe) {
    keyframes.insert(keyframes.end(), {index, int64_t(keyframe.frame->size())});
    keyframe_sums.push(cloud_sums(*keyframe.frame));
    Eigen::Matrix<double, 9, 1> sum = Eigen::Matrix<double, 9, 1>::Zero();
    for (const auto& map : keyframe.voxelmaps) {
      const auto voxels = std::dynamic_pointer_cast<gtsam_points::GaussianVoxelMapCPU>(map);
      keyframes.push_back(voxels->num_voxels());
      for (size_t i = 0; i < voxels->num_voxels(); i++) {
        sum.head<3>() += voxels->lookup_voxel(i).mean.head<3>();
        sum.tail<6>() += triangle(voxels->lookup_voxel(i).cov);
      }
    }
    voxel_sums.push(sum);
  }

  void add_submaps(const std::vector<SubMap::Ptr>& created, int64_t id) {
    for (const auto& submap : created) {
      created_at.push_back(id);
      submaps.push_back(submap);
    }
  }

  void insert(const EstimationFrame::ConstPtr& frame) {
    double ratio = -1.0;
    if (!mapping->keyframes.empty()) {
      const auto& waiting = mapping->delayed_input_queue.front();
      const auto& last = mapping->keyframes.back();
      ratio = gtsam_points::overlap_auto(last->voxelmaps.back(), waiting->frame, last->T_world_sensor().inverse() * waiting->T_world_sensor());
    }
    overlap.push(ratio);

    const auto start = std::chrono::steady_clock::now();
    mapping->insert_frame(frame);
    ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    add_submaps(mapping->get_submaps(), frame->id);

    const auto& graph = *mapping->graph;
    state.insert(state.end(), {int64_t(mapping->odom_frames.size()), int64_t(mapping->keyframes.size()), int64_t(graph.size())});
    if (graph.empty()) num_factors = 0;
    double error = 0.0;
    for (; num_factors < graph.size(); num_factors++) {
      error += mapping->params.enable_optimization ? graph.at(num_factors)->error(*mapping->values) : 0.0;
    }
    added_error.push(error);

    if (frame->id > 0) {
      const auto& processed = mapping->odom_frames.empty() ? submaps.back()->odom_frames.back() : mapping->odom_frames.back();
      imu_rate_num.push_back(processed->imu_rate_trajectory.cols());
      for (int i = 0; i < processed->imu_rate_trajectory.cols(); i++) {
        imu_rate.push(processed->imu_rate_trajectory.col(i));
      }
    }
  }

  void finish() {
    add_submaps(mapping->submit_end_of_sequence(), -1);

    std::vector<int64_t> num_frames, num_points;
    Stack origin, left, right, sums, pose, velocity, bias;
    for (const auto& s : submaps) {
      num_frames.push_back(s->frames.size());
      num_points.push_back(s->frame->size());
      origin.push(s->T_world_origin.matrix());
      left.push(s->T_origin_endpoint_L.matrix());
      right.push(s->T_origin_endpoint_R.matrix());
      sums.push(cloud_sums(*s->frame));
      for (const auto& frame : s->frames) {
        pose.push(frame->T_world_imu.matrix());
        velocity.push(frame->v_world_imu);
        bias.push(frame->imu_bias);
      }
    }
    save_ints(dir + "/state.npy", state, 3);
    overlap.save(dir + "/overlap.npy");
    save_ints(dir + "/keyframes.npy", keyframes, 2 + mapping->params.keyframe_voxelmap_levels);
    keyframe_sums.save(dir + "/keyframe_sums.npy", {12});
    voxel_sums.save(dir + "/voxel_sums.npy", {9});
    save_ints(dir + "/created_at.npy", created_at);
    save_ints(dir + "/num_frames.npy", num_frames);
    save_ints(dir + "/num_points.npy", num_points);
    origin.save(dir + "/t_world_origin.npy", {4, 4});
    left.save(dir + "/t_origin_endpoint_l.npy", {4, 4});
    right.save(dir + "/t_origin_endpoint_r.npy", {4, 4});
    sums.save(dir + "/sums.npy", {12});
    if (mapping->params.enable_optimization) {
      added_error.save(dir + "/added_error.npy");
      optimizer_log.save(dir + "/optimizer_log.npy", {7});
      pose.save(dir + "/t_world_imu.npy", {4, 4});
      velocity.save(dir + "/v_world_imu.npy", {3});
      bias.save(dir + "/imu_bias.npy", {6});
    }
    if (c.name == "gpu_default") {
      save_ints(dir + "/imu_rate_num.npy", imu_rate_num);
      imu_rate.save(dir + "/imu_rate.npy", {8});
    }
    for (int i : c.clouds) {
      save_cloud(dir + "/" + std::to_string(i) + "_", *submaps.at(i)->frame);
    }
    std::cout << c.name << ": " << submaps.size() << " submaps, " << keyframe_sums.n << " keyframes, " << ms / overlap.n << " ms per frame; frames/points:";
    for (size_t i = 0; i < submaps.size(); i++) std::cout << " " << num_frames[i] << "/" << num_points[i];
    std::cout << std::endl;
  }
};

// The recorder whose mapping is running, for the callbacks.
Recorder* active = nullptr;

struct Frames {
  std::vector<EstimationFrame::Ptr> frames;
  std::vector<int64_t> scan_ids;

  explicit Frames(const std::string& dir) {
    scan_ids = load<int64_t>(dir + "scan_ids.npy");
    const auto stamps = load<double>(dir + "stamps.npy");
    const auto poses = load<double>(dir + "t_world_imu.npy");
    const auto velocities = load<double>(dir + "v_world_imu.npy");
    const auto biases = load<double>(dir + "imu_bias.npy");
    const auto imu_rate_num = load<int64_t>(dir + "imu_rate_num.npy");
    const auto imu_rate = load<double>(dir + "imu_rate.npy");
    const Eigen::Isometry3d T_lidar_imu(Eigen::Translation3d(-0.006, 0.012, -0.008));
    size_t offset = 0;
    for (size_t i = 0; i < stamps.size(); i++) {
      auto frame = std::make_shared<EstimationFrame>();
      frame->id = i;
      frame->stamp = stamps[i];
      frame->T_lidar_imu = T_lidar_imu;
      frame->frame_id = glim::FrameID::IMU;
      const Eigen::Matrix4d pose = Eigen::Map<const Eigen::Matrix<double, 4, 4, Eigen::RowMajor>>(&poses[16 * i]);
      frame->set_T_world_sensor(glim::FrameID::IMU, Eigen::Isometry3d(pose));
      frame->v_world_imu = Eigen::Map<const Eigen::Vector3d>(&velocities[3 * i]);
      frame->imu_bias = Eigen::Map<const Eigen::Matrix<double, 6, 1>>(&biases[6 * i]);
      frame->imu_rate_trajectory = Eigen::Map<const Eigen::Matrix<double, 8, -1>>(imu_rate.data() + offset, 8, imu_rate_num[i]);
      offset += 8 * imu_rate_num[i];
      frames.push_back(frame);
    }
  }

  // Like OdometryEstimationIMU::insert_frame
  static void add_points(EstimationFrame& frame, const glim::PreprocessedFrame::Ptr& raw) {
    if (frame.stamp != raw->stamp) throw std::runtime_error("wrong scan");
    const Eigen::Isometry3d T_imu_lidar = frame.T_lidar_imu.inverse();
    std::vector<double> times;
    std::vector<Eigen::Isometry3d> poses;
    for (int i = 0; i < frame.imu_rate_trajectory.cols(); i++) {
      const Eigen::Matrix<double, 8, 1> v = frame.imu_rate_trajectory.col(i);
      Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
      pose.translation() = v.segment<3>(1);
      pose.linear() = Eigen::Quaterniond(v[7], v[4], v[5], v[6]).toRotationMatrix();
      times.push_back(v[0]);
      poses.push_back(pose);
    }
    auto points = glim::CloudDeskewing().deskew(T_imu_lidar, times, poses, raw->stamp, raw->times, raw->points);
    for (auto& p : points) p = T_imu_lidar * p;
    std::vector<Eigen::Vector4d> normals;
    std::vector<Eigen::Matrix4d> covs;
    glim::CloudCovarianceEstimation().estimate(points, raw->neighbors, normals, covs);
    auto cloud = std::make_shared<gtsam_points::PointCloudCPU>(points);
    cloud->add_normals(normals);
    cloud->add_covs(covs);
    frame.raw_frame = raw;
    frame.frame = cloud;
  }
};

int main(int argc, char** argv) {
  const std::string out = std::string(argv[2]) + "/sub_mapping/";
  std::filesystem::remove_all(out);

  const auto set = [](const std::string& name, const auto& value) {
    return [=](glim::Config& config) { config.override_param<std::decay_t<decltype(value)>>(MODULE, name, value); };
  };
  const auto optimize = [&](glim::Config& config) {
    set("enable_optimization", true)(config);
    set("keyframe_randomsampling_rate", 0.1)(config);
  };
  const std::string CPU = "config_sub_mapping_cpu.json", GPU = "config_sub_mapping_gpu.json";
  const std::vector<Case> cases = {
    {"gpu_default", GPU, [](glim::Config&) {}, INT_MAX, {0}},
    {"cpu_default", CPU, [](glim::Config&) {}, INT_MAX, {1}},
    // Only the optimization is changed
    {"cpu_optimized_full", CPU, set("enable_optimization", true), 100},
    {"gpu_optimized_full", GPU, set("enable_optimization", true), 100},
    // Fewer points, whole bag
    {"cpu_optimized", CPU, optimize},
    {"gpu_optimized", GPU, [&](glim::Config& config) {
       optimize(config);
       set("create_between_factors", true)(config);
     }},
    // All parameters changed
    {"displacement", GPU, [&](glim::Config& config) {
       optimize(config);
       set("create_between_factors", true)(config);
       set("between_registration_type", std::string("NONE"))(config);
       set("keyframe_update_strategy", std::string("DISPLACEMENT"))(config);
       set("keyframe_update_interval_rot", 0.3)(config);
       set("keyframe_update_interval_trans", 0.7)(config);
       set("max_num_keyframes", 6)(config);
       set("keyframe_voxel_resolution", 0.4)(config);
       set("keyframe_voxelmap_levels", 3)(config);
       set("keyframe_voxelmap_scaling_factor", 1.5)(config);
       set("submap_downsample_resolution", 0.2)(config);
       set("submap_target_num_points", 5000)(config);
     }},
    {"no_imu", GPU, [&](glim::Config& config) {
       optimize(config);
       set("create_between_factors", true)(config);
       set("enable_imu", false)(config);
     }},
    {"no_imu_default", CPU, set("enable_imu", false)},
  };
  std::vector<std::unique_ptr<Recorder>> recorders;
  for (const auto& c : cases) recorders.push_back(std::make_unique<Recorder>(c, out));
  spdlog::set_level(spdlog::level::warn);

  glim::SubMappingCallbacks::on_new_keyframe.add([](int index, const EstimationFrame::ConstPtr& keyframe) { active->on_keyframe(index, *keyframe); });
  glim::SubMappingCallbacks::on_optimization_status.add([](const gtsam_points::LevenbergMarquardtOptimizationStatus& s, const gtsam::Values&) {
    active->optimizer_log.push(
      (Eigen::Matrix<double, 7, 1>() << active->submaps.size(), s.iterations, s.total_inner_iterations, s.error, s.cost_change, s.lambda, s.solve_success).finished());
  });

  Frames all(std::string(argv[2]) + "/mapping/frames/");
  glim::TimeKeeper time_keeper;
  glim::CloudPreprocessor preprocessor{glim::CloudPreprocessorParams()};
  rosbag2_cpp::Reader reader;
  reader.open("/bag");
  int num_read = 0;
  size_t next = 0;
  while (reader.has_next() && next < all.frames.size()) {
    const auto message = reader.read_next();
    const rclcpp::SerializedMessage serialized(*message->serialized_data);
    if (message->topic_name == "/os_cloud_node/imu") {
      sensor_msgs::msg::Imu msg;
      rclcpp::Serialization<sensor_msgs::msg::Imu>().deserialize_message(&serialized, &msg);
      const auto &a = msg.linear_acceleration, &w = msg.angular_velocity;
      const double stamp = msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9;
      if (time_keeper.validate_imu_stamp(stamp)) {
        for (auto& r : recorders) r->mapping->insert_imu(stamp, {a.x, a.y, a.z}, {w.x, w.y, w.z});
      }
    } else if (message->topic_name == "/os_cloud_node/points") {
      sensor_msgs::msg::PointCloud2 msg;
      rclcpp::Serialization<sensor_msgs::msg::PointCloud2>().deserialize_message(&serialized, &msg);
      const auto raw = glim::extract_raw_points(msg);
      if (!time_keeper.process(raw)) throw std::runtime_error("scan with an invalid stamp");
      // Also before the odometry starts, for the sake of the random numbers.
      const auto scan = preprocessor.preprocess(raw);
      if (num_read++ == all.scan_ids[next]) {
        auto frame = all.frames[next++];
        Frames::add_points(*frame, scan);
        for (auto& r : recorders) {
          active = r.get();
          if (frame->id < r->c.num_frames) r->insert(frame);
        }
        // The submappings hold back the current frame, but are done with the one before.
        if (frame->id > 0) {
          all.frames[frame->id - 1]->raw_frame = nullptr;
          all.frames[frame->id - 1]->frame = nullptr;
        }
      }
    }
  }
  if (next != all.frames.size()) throw std::runtime_error("the bag has fewer frames");
  for (auto& r : recorders) {
    active = r.get();
    r->finish();
  }
  return 0;
}
