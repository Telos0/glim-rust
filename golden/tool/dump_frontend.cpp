// Stage 6, first half: TimeKeeper, preprocessing, iVox, GICP and the initial state estimation.
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <random>

#include <gtsam/geometry/Pose3.h>
#include <gtsam/linear/HessianFactor.h>
#include <gtsam/nonlinear/Values.h>

#include <gtsam_points/ann/ivox.hpp>
#include <gtsam_points/ann/kdtree.hpp>
#include <gtsam_points/factors/integrated_gicp_factor.hpp>
#include <gtsam_points/types/point_cloud_cpu.hpp>
#include <gtsam_points/util/read_points.hpp>

#include <glim/common/cloud_covariance_estimation.hpp>
#include <glim/odometry/callbacks.hpp>
#include <glim/odometry/initial_state_estimation.hpp>
#include <glim/odometry/robust_initial_state_estimation.hpp>
#include <glim/preprocess/cloud_preprocessor.hpp>
#include <glim/util/config.hpp>
#include <glim/util/ros_cloud_converter.hpp>
#include <glim/util/time_keeper.hpp>

#include <rclcpp/serialization.hpp>
#include <rosbag2_cpp/reader.hpp>
#include <sensor_msgs/msg/imu.hpp>

// The factor classes of the linear system are only defined in this source file.
#include <glim_src/odometry/robust_initial_state_estimation_estimate.cpp>

#include "stack.hpp"

using gtsam::Pose3;
using gtsam::Rot3;
using gtsam::Vector3;
using gtsam::Vector6;
using Points = std::vector<Eigen::Vector4d>;

const double NaN = std::numeric_limits<double>::quiet_NaN();
const std::string ORIGINAL_CONFIG = "/root/ros2_ws/install/glim/share/glim/config";
const std::string CONFIG = "/tmp/config";

std::mt19937 mt(6);
std::uniform_real_distribution<> u(-1.0, 1.0);
Vector6 rand6(double rot, double trans) {
  Vector6 xi = Vector6::NullaryExpr([&] { return u(mt); });
  xi.head<3>() *= rot;
  xi.tail<3>() *= trans;
  return xi;
}

// The classes read their parameters from JSON files. This writes a copy of one with some values changed.
template <typename T>
void set_config(const std::string& file, const std::string& module, const std::map<std::string, T>& values, bool reset = true) {
  glim::Config config((reset ? ORIGINAL_CONFIG : CONFIG) + "/" + file);
  for (const auto& [name, value] : values) {
    config.override_param<T>(module, name, value);
  }
  config.save(CONFIG + "/" + file);
}

template <typename T>
std::vector<int64_t> to_i64(const std::vector<T>& v) {
  return std::vector<int64_t>(v.begin(), v.end());
}
void save_ints(const std::string& path, const std::vector<int64_t>& v) {
  save_npy(path, {v.size()}, v);
}
void save_doubles(const std::string& path, const std::vector<double>& v) {
  save_npy(path, {v.size()}, v);
}
void save_points(const std::string& path, const Points& points) {
  Stack s;
  for (const auto& p : points) {
    s.push(p.head<3>());
  }
  s.save(path, {3});
}

// ---------------------------------------------------------------------------------------------- time

struct TimeScenario {
  bool autoconf = true, prefer_frame_time = false, relative = true;
  double scale = 1.0;
  struct Cloud {
    double stamp;
    int num_points;
    std::vector<double> times;
  };
  std::vector<Cloud> clouds;
};

void dump_time(const std::string& dir) {
  std::filesystem::create_directories(dir);
  // Per-point times of a 0.1 s scan. Not sorted, like those of a multi-line LiDAR.
  const auto scan = [](int n, double offset, double scale) {
    std::vector<double> times(n);
    for (int i = 0; i < n; i++) {
      times[i] = (offset + 0.1 * ((i * 7) % n) / n) * scale;
    }
    return times;
  };

  std::map<std::string, TimeScenario> scenarios;
  const double t0 = 1.65e9;
  for (int i = 0; i < 5; i++) {
    const double t = t0 + 0.1 * i;
    scenarios["relative"].clouds.push_back({t, 20, scan(20, 0.0, 1.0)});
    scenarios["relative_late_start"].clouds.push_back({t, 20, scan(20, 0.01, 1.0)});
    scenarios["absolute"].clouds.push_back({t + 0.1, 20, scan(20, t, 1.0)});
    scenarios["absolute_prefer_frame"].clouds.push_back({t + 0.1, 20, scan(20, t, 1.0)});
    scenarios["livox_nanoseconds"].clouds.push_back({t + 0.1, 20, scan(20, t, 1e9)});
    scenarios["negative"].clouds.push_back({t + 0.1, 20, scan(20, -0.1, 1.0)});
    scenarios["negative_prefer_frame"].clouds.push_back({t + 0.1, 20, scan(20, -0.1, 1.0)});
    scenarios["manual_relative_nanoseconds"].clouds.push_back({t + 0.1, 20, scan(20, -0.1, 1e9)});
    scenarios["manual_absolute_microseconds"].clouds.push_back({t + 0.1, 20, scan(20, t, 1e6)});
    // Taken for absolute seconds, because the largest value is not below 1.
    scenarios["relative_nanoseconds"].clouds.push_back({t, 20, scan(20, 0.0, 1e9)});
    // The convention is decided by the first cloud and kept.
    scenarios["convention_changes"].clouds.push_back({t, 20, scan(20, i < 2 ? 0.0 : t, 1.0)});
  }
  scenarios["absolute_prefer_frame"].prefer_frame_time = true;
  scenarios["negative_prefer_frame"].prefer_frame_time = true;
  scenarios["manual_relative_nanoseconds"].autoconf = false;
  scenarios["manual_relative_nanoseconds"].scale = 1e-9;
  scenarios["manual_absolute_microseconds"].autoconf = false;
  scenarios["manual_absolute_microseconds"].relative = false;
  scenarios["manual_absolute_microseconds"].scale = 1e-6;

  // Stamps that go back, repeat and jump.
  for (double t : {0.0, 0.1, 0.05, 0.1, 0.2, 1.9, 2.0, 1.0, 2.1}) {
    scenarios["rewind"].clouds.push_back({t0 + t, 20, scan(20, 0.0, 1.0)});
    scenarios["missing_rewind"].clouds.push_back({t0 + t, 20, {}});
  }
  // A negative stamp counts as "no scan yet" for the next one.
  for (double t : {-5.0, -6.0, 1.0, 2.0}) {
    scenarios["negative_stamp"].clouds.push_back({t, 20, scan(20, 0.0, 1.0)});
  }
  for (int i = 0; i < 12; i++) {
    scenarios["missing"].clouds.push_back({t0 + 0.1 * i + 0.01 * u(mt), 20, {}});
  }
  // Wrong number of times: padded with zeros or cut, but not converted.
  for (int n : {20, 15, 25, 0, 20}) {
    scenarios["wrong_count"].clouds.push_back({t0 + 0.1 * n, 20, scan(n, t0, 1.0)});
  }
  // Scan durations outside of [0.01, 1] are rejected, but only until the estimate is frozen after 1000 scans.
  for (int i = 0; i < 1005; i++) {
    scenarios["missing_200hz"].clouds.push_back({t0 + 0.005 * i, 4, {}});
    scenarios["missing_10hz_1005_scans"].clouds.push_back({t0 + 0.1 * i + (i % 7) * 1e-3, 4, {}});
  }

  for (const auto& [name, scenario] : scenarios) {
    set_config<bool>(
      "config_sensors.json",
      "sensors",
      {{"autoconf_perpoint_times", scenario.autoconf},
       {"autoconf_prefer_frame_time", scenario.prefer_frame_time},
       {"perpoint_relative_time", scenario.relative}});
    set_config<double>("config_sensors.json", "sensors", {{"perpoint_time_scale", scenario.scale}}, false);
    glim::TimeKeeper keeper;

    std::vector<int64_t> num_points, num_times, valid;
    std::vector<double> stamps, times, stamps_out, times_out;
    for (const auto& cloud : scenario.clouds) {
      auto raw = std::make_shared<glim::RawPoints>();
      raw->stamp = cloud.stamp;
      raw->times = cloud.times;
      raw->points.resize(cloud.num_points, Eigen::Vector4d::UnitW());
      num_points.push_back(cloud.num_points);
      num_times.push_back(cloud.times.size());
      stamps.push_back(cloud.stamp);
      times.insert(times.end(), cloud.times.begin(), cloud.times.end());
      valid.push_back(keeper.process(raw));
      stamps_out.push_back(raw->stamp);
      times_out.insert(times_out.end(), raw->times.begin(), raw->times.end());
    }
    const std::string d = dir + "/" + name;
    std::filesystem::create_directories(d);
    save_npy<double>(d + "/autoconf_prefer_relative_scale.npy", {4}, {double(scenario.autoconf), double(scenario.prefer_frame_time), double(scenario.relative), scenario.scale});
    save_ints(d + "/num_points.npy", num_points);
    save_ints(d + "/num_times.npy", num_times);
    save_doubles(d + "/stamps.npy", stamps);
    save_doubles(d + "/times.npy", times);
    save_ints(d + "/valid.npy", valid);
    save_doubles(d + "/stamps_out.npy", stamps_out);
    save_doubles(d + "/times_out.npy", times_out);
  }

  set_config<bool>("config_sensors.json", "sensors", {});
  glim::TimeKeeper keeper;
  std::vector<double> stamps;
  std::vector<int64_t> valid;
  for (double t : {10.0, 10.01, 10.01, 10.0, 10.02, 10.5, 10.4, 10.6, 0.0, 10.7}) {
    stamps.push_back(t);
    valid.push_back(keeper.validate_imu_stamp(t));
  }
  save_doubles(dir + "/imu_stamps.npy", stamps);
  save_ints(dir + "/imu_valid.npy", valid);
}

// ----------------------------------------------------------------------------------------------- bag

struct Bag {
  std::vector<Eigen::Matrix<double, 7, 1>> imu;
  std::map<int, glim::RawPoints::Ptr> scans;
};

// Reads the IMU data up to one second after the last wanted scan, and the wanted scans.
Bag read_bag(const std::string& path, const std::vector<std::pair<int, int>>& ranges) {
  Bag bag;
  rosbag2_cpp::Reader reader;
  reader.open(path);
  int scan = 0, last = 0;
  for (const auto& [begin, end] : ranges) {
    last = std::max(last, end);
  }
  while (reader.has_next() && scan < last + 10) {
    const auto message = reader.read_next();
    const rclcpp::SerializedMessage serialized(*message->serialized_data);
    if (message->topic_name == "/os_cloud_node/imu") {
      sensor_msgs::msg::Imu msg;
      rclcpp::Serialization<sensor_msgs::msg::Imu>().deserialize_message(&serialized, &msg);
      const auto &a = msg.linear_acceleration, &w = msg.angular_velocity;
      bag.imu.emplace_back();
      bag.imu.back() << msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9, a.x, a.y, a.z, w.x, w.y, w.z;
    } else if (message->topic_name == "/os_cloud_node/points") {
      if (std::any_of(ranges.begin(), ranges.end(), [&](const auto& r) { return r.first <= scan && scan < r.second; })) {
        sensor_msgs::msg::PointCloud2 msg;
        rclcpp::Serialization<sensor_msgs::msg::PointCloud2>().deserialize_message(&serialized, &msg);
        bag.scans[scan] = glim::extract_raw_points(msg);
      }
      scan++;
    }
  }
  return bag;
}

// ---------------------------------------------------------------------------------------- preprocess

void dump_preprocess(const std::string& dir, const Bag& bag) {
  std::vector<glim::RawPoints::Ptr> scans = {bag.scans.at(0), bag.scans.at(1)};
  const auto add_synthetic = [&](const Points& points) {
    auto raw = std::make_shared<glim::RawPoints>();
    raw->stamp = 100.0 + scans.size();
    raw->points = points;
    for (size_t i = 0; i < points.size(); i++) {
      raw->times.push_back(0.1 * ((i * 37) % points.size()) / points.size());
    }
    scans.push_back(raw);
  };
  // Invalid points, points at the limits of the distance filter, coordinates that do not fit into 21 bits.
  Points odd;
  for (int i = 0; i < 400; i++) {
    odd.emplace_back(10.0 * u(mt), 10.0 * u(mt), 2.0 * u(mt), 1.0);
  }
  const double inf = std::numeric_limits<double>::infinity();
  int slot = 0;
  for (const auto& p : std::vector<Eigen::Vector3d>{
         {NaN, NaN, NaN},
         {1.0, NaN, 2.0},
         {inf, 0.0, 1.0},
         {1.0, -inf, 1.0},
         {3e6, 1.0, 1.0},
         {1.0, -3e6, 1.0},
         {1e12, 0.0, 0.0},
         {-1e12, 0.0, 0.0},
         {0.5, 0.0, 0.0},
         {0.0, 0.0, 0.0},
         {0.0, 100.0, 0.0},
         {0.0, 99.999, 0.0},
         {1.0, 1.0, 1.0},
         {-1.0, 1.0, -1.0}}) {
    odd[slot].head<3>() = p;
    slot += 27;
  }
  add_synthetic(odd);
  // All points in one voxel, where randomgrid_sampling divides by a voxel count of zero.
  Points one_voxel;
  for (int i = 0; i < 300; i++) {
    one_voxel.emplace_back(2.75 + 0.2 * u(mt), 2.75 + 0.2 * u(mt), 2.75 + 0.2 * u(mt), 1.0);
  }
  add_synthetic(one_voxel);
  // Fewer points than neighbors.
  add_synthetic({{2, 0, 0, 1}, {0, 3, 0, 1}, {0, 0, 4, 1}, {2, 2, 2, 1}, {5, 0, 1, 1}});

  for (size_t i = 0; i < scans.size(); i++) {
    const std::string d = dir + "/scans/" + std::to_string(i);
    std::filesystem::create_directories(d);
    // The intensity is the index of the point, which shows where the output came from.
    for (int j = 0; j < scans[i]->size(); j++) {
      scans[i]->intensities.push_back(j);
    }
    save_points(d + "/points.npy", scans[i]->points);
    save_doubles(d + "/times.npy", scans[i]->times);
    save_doubles(d + "/stamp.npy", {scans[i]->stamp});
  }

  std::map<std::string, glim::CloudPreprocessorParams> cases;
  glim::CloudPreprocessorParams params;
  // With more threads the random sampling depends on the scheduling.
  params.num_threads = 1;
  cases["default"] = params;
  {
    auto& p = cases["rate"] = params;
    p.downsample_target = 0;
    p.downsample_rate = 0.1;
    p.downsample_resolution = 0.5;
  }
  {
    auto& p = cases["voxelgrid"] = params;
    p.use_random_grid_downsampling = false;
    p.downsample_resolution = 0.5;
  }
  {
    auto& p = cases["no_sampling"] = params;
    p.downsample_target = 30000;
    p.distance_near_thresh = 2.0;
    p.distance_far_thresh = 8.0;
  }
  {
    auto& p = cases["outlier_removal"] = params;
    p.enable_outlier_removal = true;
    p.outlier_std_mul_factor = 1.0;
    p.k_correspondences = 5;
  }
  {
    auto& p = cases["crop_lidar"] = params;
    p.enable_cropbox_filter = true;
    p.crop_bbox_frame = "lidar";
    p.crop_bbox_min << -3.0, -8.0, -1.0;
    p.crop_bbox_max << 5.0, 6.0, 1.5;
    p.global_shutter = true;
  }
  {
    auto& p = cases["crop_imu"] = params;
    p.enable_cropbox_filter = true;
    p.crop_bbox_frame = "imu";
    p.crop_bbox_min << -3.0, -8.0, -1.0;
    p.crop_bbox_max << 5.0, 6.0, 1.5;
    p.T_imu_lidar = Eigen::Isometry3d(Pose3(Rot3::RzRyRx(0.3, -0.2, 1.0), Vector3(1.0, 0.5, -0.3)).matrix());
  }
  for (const auto& [name, p] : cases) {
    const std::string d = dir + "/" + name;
    std::filesystem::create_directories(d);
    save_npy<double>(
      d + "/params.npy",
      {13},
      {p.distance_near_thresh,
       p.distance_far_thresh,
       double(p.global_shutter),
       double(p.use_random_grid_downsampling),
       p.downsample_resolution,
       double(p.downsample_target),
       p.downsample_rate,
       double(p.enable_outlier_removal),
       double(p.outlier_removal_k),
       p.outlier_std_mul_factor,
       double(p.enable_cropbox_filter),
       double(p.crop_bbox_frame == "imu"),
       double(p.k_correspondences)});
    if (p.enable_cropbox_filter) {
      Stack box, T;
      box.push(p.crop_bbox_min);
      box.push(p.crop_bbox_max);
      box.save(d + "/crop_box.npy", {3});
      T.push(p.crop_bbox_frame == "imu" ? p.T_imu_lidar.matrix() : Eigen::Matrix4d::Identity());
      T.save(d + "/t_imu_lidar.npy", {4, 4});
    }

    // One object for all scans, since the random number generator carries over.
    glim::CloudPreprocessor preprocessor(p);
    for (size_t i = 0; i < scans.size(); i++) {
      if (p.enable_outlier_removal && scans[i]->size() < p.outlier_removal_k) {
        continue;  // C++ reads out of bounds
      }
      const auto frame = preprocessor.preprocess(scans[i]);
      const std::string s = d + "/" + std::to_string(i);
      std::filesystem::create_directories(s);
      save_npy<double>(s + "/stamp_scan_end.npy", {2}, {frame->stamp, frame->scan_end_time});
      save_points(s + "/points.npy", frame->points);
      save_doubles(s + "/times.npy", frame->times);
      save_doubles(s + "/intensities.npy", frame->intensities);
      save_npy(s + "/neighbors.npy", {size_t(frame->size()), size_t(frame->k_neighbors)}, to_i64(frame->neighbors));
      std::cout << name << " " << i << ": " << scans[i]->size() << " -> " << frame->size() << std::endl;
    }
  }
}

// ------------------------------------------------------------------------------------ iVox and GICP

// Exposes the voxels in their order.
struct IVoxAccess : public gtsam_points::iVox {
  using IncrementalVoxelMap::IncrementalVoxelMap;
  const auto& voxel_list() const { return flat_voxels; }
};

std::vector<gtsam_points::PointCloudCPU::Ptr> read_kitti(const std::string& input) {
  std::vector<gtsam_points::PointCloudCPU::Ptr> frames;
  for (int f = 0; f < 5; f++) {
    Points points;
    for (const auto& p : gtsam_points::read_points(input + "/00000" + std::to_string(f) + "/points.bin")) {
      points.emplace_back(p[0], p[1], p[2], 1.0);
    }
    // The same as in dump_golden, so the tests load these points and covariances from frames/.
    gtsam_points::KdTree tree(points.data(), points.size());
    std::vector<int> neighbors;
    for (const auto& pt : points) {
      std::vector<size_t> indices(10);
      std::vector<double> sq_dists(10);
      tree.knn_search(pt.data(), 10, indices.data(), sq_dists.data());
      neighbors.insert(neighbors.end(), indices.begin(), indices.end());
    }
    frames.push_back(std::make_shared<gtsam_points::PointCloudCPU>(points));
    frames.back()->add_covs(glim::CloudCovarianceEstimation(1).estimate(points, neighbors));
  }
  return frames;
}

void dump_ivox(const std::string& dir, const std::vector<gtsam_points::PointCloudCPU::Ptr>& frames) {
  // [resolution, min distance, LRU horizon, neighbor voxels]. GLIM changes nothing else.
  const std::vector<std::vector<double>> settings = {
    {1.0, 0.1, 10, 7},   // initial state estimation
    {1.0, 0.1, 100, 1},  // CPU odometry
    {0.5, 0.25, 3, 7},
    {2.0, 0.05, 5, 1},
  };
  const int num_inserts = 25;

  std::filesystem::create_directories(dir);
  std::vector<gtsam_points::PointCloudCPU::Ptr> inserted;
  Stack T;
  for (int i = 0; i < num_inserts; i++) {
    // Every 5th point, from a sensor that drives away at 4 m per scan.
    std::vector<int> indices;
    for (size_t j = 0; j < frames[i % 5]->size(); j += 5) {
      indices.push_back(j);
    }
    const Pose3 pose(Rot3::RzRyRx(0.01 * u(mt), 0.01 * u(mt), 0.03 * i), Vector3(4.0 * i, 0.05 * i * i, 0.1 * u(mt)));
    T.push(pose.matrix());
    inserted.push_back(gtsam_points::transform(gtsam_points::sample(frames[i % 5], indices), Eigen::Isometry3d(pose.matrix())));
  }
  T.save(dir + "/poses.npy", {4, 4});

  for (size_t c = 0; c < settings.size(); c++) {
    const auto& s = settings[c];
    IVoxAccess ivox(s[0]);
    ivox.voxel_insertion_setting().set_min_dist_in_cell(s[1]);
    ivox.set_lru_horizon(s[2]);
    ivox.set_neighbor_voxel_mode(s[3]);

    const std::string d = dir + "/" + std::to_string(c);
    std::filesystem::create_directories(d);
    save_npy(d + "/settings.npy", {4}, s);
    std::vector<int64_t> num_voxels;
    for (int i = 0; i < num_inserts; i++) {
      ivox.insert(*inserted[i]);
      num_voxels.push_back(ivox.num_voxels());
    }
    save_ints(d + "/num_voxels.npy", num_voxels);

    std::vector<int64_t> coords, lru, sizes;
    for (const auto& voxel : ivox.voxel_list()) {
      coords.insert(coords.end(), voxel->first.coord.data(), voxel->first.coord.data() + 3);
      lru.push_back(voxel->first.lru);
      sizes.push_back(voxel->second.size());
    }
    save_npy(d + "/coords.npy", {sizes.size(), 3}, coords);
    save_ints(d + "/lru.npy", lru);
    save_ints(d + "/num_points.npy", sizes);
    save_points(d + "/points.npy", ivox.voxel_points());
    Stack covs;
    for (const auto& cov : ivox.voxel_covs()) {
      covs.push(cov.topLeftCorner<3, 3>());
    }
    covs.save(d + "/covs.npy", {3, 3});

    // Search around the last scan, half of the queries moved off the points.
    const int k = 5;
    Points queries;
    std::vector<int64_t> found, indices;
    Stack sq_dists;
    for (size_t i = 0; i < inserted.back()->size(); i += 4) {
      Eigen::Vector4d q = inserted.back()->points[i];
      if (i % 8) {
        q.head<3>() += 0.5 * Vector3(u(mt), u(mt), u(mt));
      }
      queries.push_back(q);
      std::vector<size_t> k_indices(k);
      std::vector<double> k_sq_dists(k);
      found.push_back(ivox.knn_search(q.data(), k, k_indices.data(), k_sq_dists.data(), 1.0));
      // Unused slots: index -1, distance 1.0
      indices.insert(indices.end(), k_indices.begin(), k_indices.end());
      sq_dists.push(Eigen::Map<const Eigen::VectorXd>(k_sq_dists.data(), k));
    }
    save_points(d + "/queries.npy", queries);
    save_ints(d + "/knn_num_found.npy", found);
    save_npy(d + "/knn_indices.npy", {found.size(), k}, indices);
    sq_dists.save(d + "/knn_sq_dists.npy", {k});
    std::cout << "ivox " << c << ": " << ivox.num_voxels() << " voxels" << std::endl;
  }
}

void dump_gicp(const std::string& dir, const std::vector<gtsam_points::PointCloudCPU::Ptr>& frames, const std::string& input) {
  std::vector<Pose3> poses;
  std::ifstream ifs(input + "/graph.txt");
  for (int i = 0; i < 5; i++) {
    std::string token;
    double x, y, z, qx, qy, qz, qw;
    ifs >> token >> x >> y >> z >> qx >> qy >> qz >> qw;
    poses.emplace_back(Rot3(Eigen::Quaterniond(qw, qx, qy, qz).normalized()), Vector3(x, y, z));
  }

  std::vector<int64_t> cases, inliers;
  Stack T, T_eval, H_tt, H_ts, H_ss, b_t, b_s, error, eval_error, max_distance;
  // As in the initial state estimation and in the CPU odometry.
  for (const auto& [neighbor_voxels, distance] : std::vector<std::pair<int, double>>{{7, 1.0}, {1, 2.0}}) {
    for (int t = 0; t < 5; t++) {
      auto ivox = std::make_shared<gtsam_points::iVox>(1.0);
      ivox->set_neighbor_voxel_mode(neighbor_voxels);
      ivox->insert(*frames[t]);
      for (int s : {(t + 1) % 5, (t + 3) % 5}) {
        for (double noise : {0.0, 0.02, 0.1}) {
          gtsam::Values values, eval_values;
          values.insert(0, Pose3());
          values.insert(1, poses[t].between(poses[s]) * Pose3::Expmap(rand6(noise, noise)));
          eval_values.insert(0, Pose3());
          eval_values.insert(1, values.at<Pose3>(1) * Pose3::Expmap(rand6(0.01, 0.01)));

          gtsam_points::IntegratedGICPFactor_<gtsam_points::iVox, gtsam_points::PointCloud> factor(0, 1, ivox, frames[s], ivox);
          factor.set_max_correspondence_distance(distance);
          const auto h = std::dynamic_pointer_cast<gtsam::HessianFactor>(factor.linearize(values));
          const gtsam::Matrix G = h->information();
          const gtsam::Vector g = h->linearTerm();

          for (int64_t v : {neighbor_voxels, t, s}) {
            cases.push_back(v);
          }
          max_distance.push(distance);
          T.push(values.at<Pose3>(1).matrix());
          T_eval.push(eval_values.at<Pose3>(1).matrix());
          H_tt.push(G.block<6, 6>(0, 0));
          H_ts.push(G.block<6, 6>(0, 6));
          H_ss.push(G.block<6, 6>(6, 6));
          b_t.push(-g.segment<6>(0));
          b_s.push(-g.segment<6>(6));
          error.push(h->constantTerm());
          inliers.push_back(std::lround(factor.inlier_fraction() * frames[s]->size()));
          eval_error.push(factor.error(eval_values));
        }
      }
    }
  }
  std::filesystem::create_directories(dir);
  save_npy(dir + "/neighbor_voxels_target_source.npy", {inliers.size(), 3}, cases);
  max_distance.save(dir + "/max_distance.npy");
  T.save(dir + "/pose.npy", {4, 4});
  T_eval.save(dir + "/eval_pose.npy", {4, 4});
  H_tt.save(dir + "/h_tt.npy", {6, 6});
  H_ts.save(dir + "/h_ts.npy", {6, 6});
  H_ss.save(dir + "/h_ss.npy", {6, 6});
  b_t.save(dir + "/b_t.npy", {6});
  b_s.save(dir + "/b_s.npy", {6});
  error.save(dir + "/error.npy");
  save_ints(dir + "/num_inliers.npy", inliers);
  eval_error.save(dir + "/eval_error.npy");
  std::cout << "dumped " << inliers.size() << " GICP cases" << std::endl;
}

// ------------------------------------------------------------------------------------- initial state

void save_state(const std::string& dir, const glim::EstimationFrame& state) {
  Stack T, v, b;
  T.push(state.T_world_imu.matrix());
  v.push(state.v_world_imu);
  b.push(state.imu_bias);
  T.save(dir + "/t_world_imu.npy", {4, 4});
  v.save(dir + "/v_world_imu.npy", {3});
  b.save(dir + "/imu_bias.npy", {6});
  save_doubles(dir + "/state_stamp.npy", {state.stamp});
}

void dump_naive(const std::string& dir, const Bag& bag) {
  const Eigen::Isometry3d T_lidar_imu(Pose3(Rot3(), Vector3(-0.006, 0.012, -0.008)).matrix());
  const Vector6 imu_bias = (Vector6() << 0.1, 0.2, 0.3, 0.01, 0.02, 0.03).finished();

  std::map<std::string, std::pair<double, std::vector<Eigen::Matrix<double, 7, 1>>>> cases;
  cases["bag_1s"] = {1.0, {bag.imu.begin(), bag.imu.begin() + 250}};
  cases["bag_3s"] = {3.0, {bag.imu.begin(), bag.imu.begin() + 400}};
  const auto constant = [](const Vector3& acc, int n) {
    std::vector<Eigen::Matrix<double, 7, 1>> imu(n);
    for (int i = 0; i < n; i++) {
      imu[i] << 50.0 + 0.01 * i, acc, Vector3::Zero();
    }
    return imu;
  };
  // Tilts below acos(0.999) = 2.56 degrees are ignored.
  for (double degrees : {1.0, 2.5, 2.6, 45.0, 120.0, 179.9}) {
    const Vector3 acc = Rot3::Expmap(Vector3(0.6, 0.8, 0.0) * degrees * M_PI / 180.0) * Vector3(0, 0, 9.81);
    cases["tilt_" + std::to_string(int(10 * degrees))] = {1.0, constant(acc, 110)};
  }
  // Exactly upside down: the rotation axis is zero.
  cases["upside_down"] = {1.0, constant(Vector3(0, 0, -9.81), 110)};
  cases["free_fall"] = {1.0, constant(Vector3(0, 0, 0.01), 200)};

  for (const auto& [name, value] : cases) {
    const auto& [window, imu] = value;
    const std::string d = dir + "/" + name;
    std::filesystem::create_directories(d);
    set_config<double>("config_odometry_gpu.json", "odometry_estimation", {{"initialization_window_size", window}});
    glim::NaiveInitialStateEstimation estimation(T_lidar_imu, imu_bias);

    // The number of samples after which the estimate is available, or -1.
    int64_t num_samples = -1;
    Stack imu_;
    for (size_t i = 0; i < imu.size(); i++) {
      imu_.push(imu[i]);
      estimation.insert_imu(imu[i][0], imu[i].segment<3>(1), imu[i].tail<3>());
      if (num_samples < 0 && estimation.initial_pose()) {
        num_samples = i + 1;
      }
    }
    imu_.save(d + "/imu.npy", {7});
    save_doubles(d + "/window.npy", {window});
    save_ints(d + "/num_samples.npy", {num_samples});
    if (num_samples > 0) {
      save_state(d, *estimation.initial_pose());
    }
  }

  // A given state. The rotation is slightly off and gets normalized.
  Eigen::Isometry3d T(Pose3(Rot3::RzRyRx(0.3, 0.2, 2.0), Vector3(1, 2, 3)).matrix());
  T.linear() *= 1.001;
  glim::NaiveInitialStateEstimation estimation(T_lidar_imu, imu_bias);
  estimation.set_init_state(T, Vector3(0.4, 0.5, 0.6));
  const std::string d = dir + "/given";
  std::filesystem::create_directories(d);
  Stack T_;
  T_.push(T.matrix());
  T_.save(d + "/given_t_world_imu.npy", {4, 4});
  save_state(d, *estimation.initial_pose());
}

void save_linear_solution(const std::string& dir, const gtsam::Values& values, int num_frames) {
  std::filesystem::create_directories(dir);
  Stack g, b, v;
  g.push(values.at<gtsam::Vector3>(gtsam::Symbol('g', 0)));
  b.push(values.at<gtsam::Vector3>(gtsam::Symbol('b', 0)));
  for (int i = 0; i < num_frames; i++) {
    v.push(values.at<gtsam::Vector3>(gtsam::Symbol('v', i)));
  }
  g.save(dir + "/gravity.npy", {3});
  b.save(dir + "/acc_bias.npy", {3});
  v.save(dir + "/velocities.npy", {3});
}

// The steps of RobustInitialStateEstimation::initial_pose. Needs -fno-access-control.
void dump_robust_steps(const std::string& dir, glim::RobustInitialStateEstimation& estimation) {
  const Vector3 gyro_bias = estimation.estimate_gyro_bias();
  Stack bias;
  bias.push(gyro_bias);
  bias.save(dir + "/gyro_bias.npy", {3});

  const auto& Ts = estimation.Ts_odom_lidar;
  const gtsam::Values constrained = estimation.estimate_linear_system(gyro_bias);
  save_linear_solution(dir + "/constrained", constrained, Ts.size());

  // GLIM does not return the solution without the constraint |g| = 9.81, so build the same graph again.
  using gtsam::noiseModel::Isotropic;
  const gtsam::Symbol G('g', 0), B('b', 0);
  gtsam::NonlinearFactorGraph graph;
  gtsam::Values values;
  values.insert(B, gtsam::Vector3(0, 0, 0));
  values.insert(G, gtsam::Vector3(0, 0, 0));
  values.insert(gtsam::Symbol('v', 0), gtsam::Vector3(0, 0, 0));
  graph.emplace_shared<gtsam::PriorFactor<gtsam::Vector3>>(B, gtsam::Vector3::Zero(), Isotropic::Sigma(3, 0.01));
  for (size_t i = 1; i < Ts.size(); i++) {
    const gtsam::Symbol V0('v', i - 1), V1('v', i);
    values.insert(V1, gtsam::Vector3(0, 0, 0));
    const Eigen::Isometry3d T0 = Ts[i - 1].second * estimation.T_lidar_imu, T1 = Ts[i].second * estimation.T_lidar_imu;
    const double dt = Ts[i].first - Ts[i - 1].first;
    int num_integrated = 0;
    estimation.imu_integration->integrate_imu(Ts[i - 1].first, Ts[i].first, gtsam::imuBias::ConstantBias(Vector3::Zero(), gyro_bias), &num_integrated);
    const auto pim = estimation.imu_integration->integrated_measurements();
    const Rot3 R0(T0.linear());
    graph.emplace_shared<glim::LinearPositionFactor>(G, B, V0, T1.translation(), T0.translation(), R0, pim, dt, Isotropic::Sigma(3, 1.0));
    graph.emplace_shared<glim::LinearVelocityFactor>(G, B, V0, V1, R0, pim, dt, Isotropic::Sigma(3, 1e-3));
  }
  values = gtsam::LevenbergMarquardtOptimizer(graph, values, gtsam::LevenbergMarquardtParams()).optimize();
  save_linear_solution(dir + "/unconstrained", values, Ts.size());

  // Continuing like GLIM has to give exactly its result, or the graph above is not the same.
  graph.emplace_shared<glim::VectorNormFactor>(G, 9.81, Isotropic::Sigma(1, 1e-3));
  values = gtsam::LevenbergMarquardtOptimizer(graph, values, gtsam::LevenbergMarquardtParams()).optimize();
  for (const auto& key : constrained.keys()) {
    if (values.at<gtsam::Vector3>(key) != constrained.at<gtsam::Vector3>(key)) {
      throw std::runtime_error("the rebuilt linear system differs from GLIM's");
    }
  }
}

void dump_robust(const std::string& dir, const Bag& bag, int begin, int end, double window, const Rot3& R_mount) {
  std::filesystem::create_directories(dir);
  // Turns the LiDAR, not the IMU, by R_mount: the same drive with another way to mount the sensor.
  const Pose3 T_lidar_imu = Pose3(R_mount, Vector3::Zero()) * Pose3(Rot3(), Vector3(-0.006, 0.012, -0.008));
  set_config<double>("config_odometry_gpu.json", "odometry_estimation", {{"initialization_window_size", window}});
  set_config<int>("config_odometry_gpu.json", "odometry_estimation", {{"num_threads", 1}}, false);

  glim::CloudPreprocessorParams params;
  params.num_threads = 1;
  glim::CloudPreprocessor preprocessor(params);
  glim::TimeKeeper time_keeper;
  glim::RobustInitialStateEstimation estimation(Eigen::Isometry3d(T_lidar_imu.matrix()));

  Stack odom, imu, T_li;
  T_li.push(T_lidar_imu.matrix());
  const int callback = glim::IMUStateInitializationCallbacks::on_updated.add([&](const auto&, const Eigen::Isometry3d& T) { odom.push(T.matrix()); });

  const double first_stamp = bag.scans.at(begin)->stamp;
  size_t cursor = 0;
  std::vector<int64_t> num_points, num_imu;
  std::vector<double> stamps, scan_ends, times;
  Points points;
  glim::EstimationFrame::ConstPtr state;
  for (int i = begin; i < end && !state; i++) {
    auto raw = std::make_shared<glim::RawPoints>(*bag.scans.at(i));
    for (auto& p : raw->points) {
      p.head<3>() = R_mount * Vector3(p.head<3>());
    }
    time_keeper.process(raw);
    const auto frame = preprocessor.preprocess(raw);

    // Like AsyncOdometryEstimation: a scan is processed as soon as the IMU data has caught up.
    for (; cursor < bag.imu.size() && (cursor == 0 || bag.imu[cursor - 1][0] < frame->scan_end_time); cursor++) {
      if (bag.imu[cursor][0] > first_stamp - 0.1) {
        imu.push(bag.imu[cursor]);
        estimation.insert_imu(bag.imu[cursor][0], bag.imu[cursor].segment<3>(1), bag.imu[cursor].tail<3>());
      }
    }
    estimation.insert_frame(frame);
    state = estimation.initial_pose();

    num_imu.push_back(imu.n);
    num_points.push_back(frame->size());
    stamps.push_back(frame->stamp);
    scan_ends.push_back(frame->scan_end_time);
    times.insert(times.end(), frame->times.begin(), frame->times.end());
    points.insert(points.end(), frame->points.begin(), frame->points.end());
  }
  glim::IMUStateInitializationCallbacks::on_updated.remove(callback);
  if (!state) {
    throw std::runtime_error("no initial state: " + dir);
  }

  T_li.save(dir + "/t_lidar_imu.npy", {4, 4});
  save_doubles(dir + "/window.npy", {window});
  imu.save(dir + "/imu.npy", {7});
  save_ints(dir + "/num_imu.npy", num_imu);
  save_ints(dir + "/num_points.npy", num_points);
  save_doubles(dir + "/stamps.npy", stamps);
  save_doubles(dir + "/scan_end_times.npy", scan_ends);
  save_doubles(dir + "/times.npy", times);
  save_points(dir + "/points.npy", points);
  odom.save(dir + "/t_odom_lidar.npy", {4, 4});
  dump_robust_steps(dir, estimation);
  save_state(dir, *state);
  std::cout << dir << ": " << num_points.size() << " frames, bias " << state->imu_bias.transpose() << ", v " << state->v_world_imu.transpose() << std::endl;
}

int main(int argc, char** argv) {
  const std::string input = argv[1];
  const std::string out = std::string(argv[2]) + "/frontend";
  std::filesystem::copy(ORIGINAL_CONFIG, CONFIG, std::filesystem::copy_options::recursive);
  glim::GlobalConfig::instance(CONFIG);

  dump_time(out + "/time");

  const Bag bag = read_bag("/bag", {{0, 35}, {300, 312}, {600, 607}});
  dump_preprocess(out + "/preprocess", bag);

  const auto frames = read_kitti(input);
  dump_ivox(out + "/ivox", frames);
  dump_gicp(out + "/gicp", frames, input);

  dump_naive(out + "/naive", bag);
  // The windows of the CPU and the GPU preset, and one that is too short for the required 6 scans.
  dump_robust(out + "/robust/0", bag, 0, 35, 3.0, Rot3());
  dump_robust(out + "/robust/1", bag, 300, 312, 1.0, Rot3::RzRyRx(0.4, -0.6, 2.0));
  dump_robust(out + "/robust/2", bag, 600, 607, 0.25, Rot3());
  return 0;
}
