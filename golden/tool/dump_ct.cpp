// Stage 6: LiDAR-only continuous-time odometry, the factor and the whole class on a bag.
#include <chrono>
#include <filesystem>
#include <iostream>
#include <map>
#include <random>
#include <set>

#include <gtsam/geometry/Pose3.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/linear/HessianFactor.h>
#include <gtsam_points/ann/ivox.hpp>
#include <gtsam_points/factors/integrated_ct_gicp_factor.hpp>
#include <gtsam_points/optimizers/incremental_fixed_lag_smoother_with_fallback.hpp>
#include <gtsam_points/types/point_cloud_cpu.hpp>

#include <glim/common/cloud_covariance_estimation.hpp>
#include <glim/odometry/callbacks.hpp>
#include <glim/odometry/odometry_estimation_ct.hpp>
#include <glim/preprocess/cloud_preprocessor.hpp>
#include <glim/util/config.hpp>
#include <glim/util/ros_cloud_converter.hpp>
#include <glim/util/time_keeper.hpp>

#include <rclcpp/serialization.hpp>
#include <rosbag2_cpp/reader.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

#include "stack.hpp"

using glim::EstimationFrame;
using glim::PreprocessedFrame;
using gtsam::Pose3;
using gtsam::symbol_shorthand::X;
using gtsam::symbol_shorthand::Y;

const std::string ORIGINAL_CONFIG = "/root/ros2_ws/install/glim/share/glim/config";
const std::string CONFIG = "/tmp/config";

void write_config(int preprocess_threads, int odometry_threads, bool compute_covs) {
  std::filesystem::remove_all(CONFIG);
  std::filesystem::copy(ORIGINAL_CONFIG, CONFIG, std::filesystem::copy_options::recursive);

  glim::Config global(ORIGINAL_CONFIG + "/config.json");
  global.override_param<std::string>("global", "config_odometry", "config_odometry_ct.json");
  global.save(CONFIG + "/config.json");

  glim::Config preprocess(ORIGINAL_CONFIG + "/config_preprocess.json");
  preprocess.override_param<int>("preprocess", "num_threads", preprocess_threads);
  preprocess.save(CONFIG + "/config_preprocess.json");

  glim::Config odometry(ORIGINAL_CONFIG + "/config_odometry_ct.json");
  odometry.override_param<int>("odometry_estimation", "num_threads", odometry_threads);
  odometry.override_param<bool>("odometry_estimation", "compute_covs", compute_covs);
  odometry.save(CONFIG + "/config_odometry_ct.json");

  // Creates the instance again, which reads config.json.
  glim::GlobalConfig::instance(CONFIG, true);
}

void save_ints(const std::string& path, const std::vector<int64_t>& v) {
  save_npy(path, {v.size()}, v);
}

double elapsed_ms(const std::chrono::steady_clock::time_point& start) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

// Preprocesses the scans of the bag and passes them to `visit` until it returns false.
void for_each_scan(const std::string& bag_path, const std::function<bool(int, const PreprocessedFrame::Ptr&, double)>& visit) {
  glim::TimeKeeper time_keeper;
  glim::CloudPreprocessor preprocessor{glim::CloudPreprocessorParams()};
  rosbag2_cpp::Reader reader;
  reader.open(bag_path);
  for (int scan = 0; reader.has_next();) {
    const auto message = reader.read_next();
    if (message->topic_name != "/os_cloud_node/points") {
      continue;
    }
    const rclcpp::SerializedMessage serialized(*message->serialized_data);
    sensor_msgs::msg::PointCloud2 msg;
    rclcpp::Serialization<sensor_msgs::msg::PointCloud2>().deserialize_message(&serialized, &msg);
    const auto start = std::chrono::steady_clock::now();
    const auto raw = glim::extract_raw_points(msg);
    if (!time_keeper.process(raw)) {
      throw std::runtime_error("scan with an invalid stamp");
    }
    const auto frame = preprocessor.preprocess(raw);
    if (!visit(scan++, frame, elapsed_ms(start))) {
      return;
    }
  }
}

// One odometry and everything that is recorded about it.
struct Run {
  std::string dir;
  // Scans after which the points are written
  std::set<int> points_at;
  // Write the input, too.
  bool save_scans;

  glim::OdometryEstimationCT odometry{glim::OdometryEstimationCTParams()};
  Pose3 registered_begin, registered_end;  // Result of the registration, before the smoother
  int callback_id;

  Stack stamps, ms, begin, end, velocity, updated_begin, updated_end;
  Stack marginalized_begin, marginalized_velocity, pose_cov;
  Stack points, normals, covs, scan_points, scan_times;
  std::vector<int64_t> scan_ids, num_points, marginalized_at, marginalized_ids, points_ids, points_num;
  int fallbacks = 0;

  Run(const std::string& dir, const std::set<int>& points_at, bool save_scans) : dir(dir), points_at(points_at), save_scans(save_scans) {
    std::filesystem::create_directories(dir + "/config");
    for (const std::string file : {"config.json", "config_preprocess.json", "config_odometry_ct.json"}) {
      std::filesystem::copy_file(CONFIG + "/" + file, dir + "/config/" + file, std::filesystem::copy_options::overwrite_existing);
    }
    callback_id = glim::OdometryEstimationCallbacks::on_smoother_update.add([this](auto& smoother, auto&, gtsam::Values& new_values, auto&) {
      if (&smoother == odometry.smoother.get()) {
        const int current = odometry.frames.size() - 1;
        registered_begin = new_values.at<Pose3>(X(current));
        registered_end = new_values.at<Pose3>(Y(current));
      }
    });
  }
  ~Run() { glim::OdometryEstimationCallbacks::on_smoother_update.remove(callback_id); }

  void insert(int scan, const PreprocessedFrame::Ptr& frame, double preprocess_ms) {
    const auto start = std::chrono::steady_clock::now();
    std::vector<EstimationFrame::ConstPtr> old;
    const auto state = odometry.insert_frame(frame, old);
    const double odometry_ms = elapsed_ms(start);
    ms.push(Eigen::Vector2d(preprocess_ms, odometry_ms));

    scan_ids.push_back(scan);
    stamps.push(frame->stamp);
    num_points.push_back(frame->size());
    begin.push(registered_begin.matrix());
    end.push(registered_end.matrix());
    velocity.push(state->v_world_imu);
    updated_begin.push(state->T_world_lidar.matrix());
    updated_end.push(odometry.smoother->calculateEstimate<Pose3>(Y(state->id)).matrix());
    fallbacks += odometry.smoother->fallbackHappened();
    for (const auto& f : old) {
      marginalized_at.push_back(state->id);
      marginalized_ids.push_back(f->id);
      marginalized_begin.push(f->T_world_lidar.matrix());
      marginalized_velocity.push(f->v_world_imu);
    }
    if (state->cov_computed) {
      pose_cov.push(state->pose_cov);
    }
    if (points_at.count(scan)) {
      points_ids.push_back(state->id);
      points_num.push_back(state->frame->size());
      for (size_t i = 0; i < state->frame->size(); i++) {
        points.push(state->frame->points[i].head<3>());
        normals.push(state->frame->normals[i].head<3>());
        covs.push(state->frame->covs[i].block<3, 3>(0, 0));
      }
    }
    if (save_scans) {
      for (int i = 0; i < frame->size(); i++) {
        scan_points.push(frame->points[i].head<3>());
        scan_times.push(frame->times[i]);
      }
    }
  }

  void save() const {
    const auto file = [&](const std::string& name) { return dir + "/" + name + ".npy"; };
    save_ints(file("scan_ids"), scan_ids);
    save_ints(file("num_points"), num_points);
    stamps.save(file("stamps"));
    ms.save(file("ms"), {2});
    begin.save(file("t_world_begin"), {4, 4});
    end.save(file("t_world_end"), {4, 4});
    velocity.save(file("velocity"), {3});
    updated_begin.save(file("updated_begin"), {4, 4});
    updated_end.save(file("updated_end"), {4, 4});
    save_ints(file("marginalized_at"), marginalized_at);
    save_ints(file("marginalized_ids"), marginalized_ids);
    marginalized_begin.save(file("marginalized_begin"), {4, 4});
    marginalized_velocity.save(file("marginalized_velocity"), {3});
    if (pose_cov.n) {
      pose_cov.save(file("pose_cov"), {6, 6});
    }
    if (points.n) {
      save_ints(file("points_ids"), points_ids);
      save_ints(file("points_num"), points_num);
      points.save(file("points"), {3});
      normals.save(file("normals"), {3});
      covs.save(file("covs"), {3, 3});
    }
    if (save_scans) {
      scan_points.save(file("scan_points"), {3});
      scan_times.save(file("scan_times"));
    }
    Eigen::Vector2d mean = Eigen::Map<const Eigen::Matrix<double, 2, -1>>(ms.data.data(), 2, ms.n).rowwise().mean();
    std::cout << dir << ": " << scan_ids.size() << " scans, " << fallbacks << " fallbacks, preprocessing " << mean[0] << " ms, odometry " << mean[1] << " ms" << std::endl;
  }
};

// The factor between the next scan and a map of the last three, at several pairs of poses. `run` is an
// odometry that has processed that scan as well and provides the poses around which they lie.
void dump_factor(const std::string& dir, const Run& run, const PreprocessedFrame::Ptr& scan) {
  std::filesystem::create_directories(dir);
  const glim::CloudCovarianceEstimation covariance_estimation(1);
  const auto to_cloud = [](const std::vector<Eigen::Vector4d>& points, const std::vector<Eigen::Matrix4d>& covs) {
    auto cloud = std::make_shared<gtsam_points::PointCloudCPU>(points);
    cloud->add_covs(covs);
    return cloud;
  };

  const auto target = std::make_shared<gtsam_points::iVox>(1.0);
  target->voxel_insertion_setting().set_min_dist_in_cell(0.1);
  target->set_lru_horizon(200);
  target->set_neighbor_voxel_mode(1);
  Stack target_points, target_covs;
  std::vector<int64_t> target_num;
  const auto& frames = run.odometry.frames;
  for (size_t i = frames.size() - 4; i < frames.size() - 1; i++) {
    const Eigen::Isometry3d pose = frames[i]->T_world_sensor();
    std::vector<Eigen::Vector4d> points;
    std::vector<Eigen::Matrix4d> covs;
    for (size_t j = 0; j < frames[i]->frame->size(); j++) {
      points.push_back(pose * frames[i]->frame->points[j]);
      covs.push_back(pose.matrix() * frames[i]->frame->covs[j] * pose.matrix().transpose());
      target_points.push(points.back().head<3>());
      target_covs.push(covs.back().block<3, 3>(0, 0));
    }
    target_num.push_back(points.size());
    target->insert(*to_cloud(points, covs));
  }
  save_ints(dir + "/target_num.npy", target_num);
  target_points.save(dir + "/target_points.npy", {3});
  target_covs.save(dir + "/target_covs.npy", {3, 3});

  const auto source = to_cloud(scan->points, covariance_estimation.estimate(scan->points, scan->neighbors));
  source->add_times(scan->times);
  Stack source_points, source_covs, source_times;
  for (int i = 0; i < scan->size(); i++) {
    source_points.push(source->points[i].head<3>());
    source_covs.push(source->covs[i].block<3, 3>(0, 0));
    source_times.push(source->times[i]);
  }
  source_points.save(dir + "/source_points.npy", {3});
  source_covs.save(dir + "/source_covs.npy", {3, 3});
  source_times.save(dir + "/source_times.npy");

  std::mt19937 mt(1);
  const auto random_pose = [&](double rot, double trans) {
    std::normal_distribution<> normal;
    gtsam::Vector6 xi;
    for (int i = 0; i < 6; i++) {
      xi[i] = normal(mt) * (i < 3 ? rot : trans);
    }
    return Pose3::Expmap(xi);
  };
  const Pose3 begin = run.registered_begin, end = run.registered_end;
  std::vector<std::pair<Pose3, Pose3>> cases = {{begin, end}, {begin, begin}, {Pose3(), Pose3()}, {begin, begin * random_pose(1e-8, 1e-8)}, {begin, begin * random_pose(1e-4, 1e-4)}};
  for (int i = 0; i < 6; i++) {
    cases.emplace_back(begin * random_pose(0.02, 0.1), end * random_pose(0.02, 0.1));
  }
  for (int i = 0; i < 4; i++) {
    cases.emplace_back(begin * random_pose(0.3, 0.5), end * random_pose(0.3, 0.5));
  }

  Stack t_begin, t_end, eval_begin, eval_end, h, g, error, eval_error, deskewed;
  std::vector<int64_t> num_correspondences;
  for (const auto& [t0, t1] : cases) {
    gtsam_points::IntegratedCT_GICPFactor_<gtsam_points::iVox, gtsam_points::PointCloud> factor(X(0), Y(0), target, source, target);
    factor.set_num_threads(1);
    factor.set_max_correspondence_distance(2.0);
    gtsam::Values values, eval_values;
    values.insert(X(0), t0);
    values.insert(Y(0), t1);
    eval_values.insert(X(0), t0 * random_pose(0.01, 0.05));
    eval_values.insert(Y(0), t1 * random_pose(0.01, 0.05));

    const auto linearized = std::dynamic_pointer_cast<gtsam::HessianFactor>(factor.linearize(values));
    t_begin.push(t0.matrix());
    t_end.push(t1.matrix());
    eval_begin.push(eval_values.at<Pose3>(X(0)).matrix());
    eval_end.push(eval_values.at<Pose3>(Y(0)).matrix());
    h.push(linearized->information());
    g.push(gtsam::Vector(linearized->linearTerm()));
    error.push(linearized->constantTerm());
    eval_error.push(factor.error(eval_values));
    num_correspondences.push_back(std::count_if(factor.correspondences.begin(), factor.correspondences.end(), [](long c) { return c >= 0; }));
    const auto points = factor.deskewed_source_points(values, true);
    // Every 10th point is enough: they only depend on the time.
    for (size_t i = 0; i < points.size(); i += 10) {
      deskewed.push(points[i].head<3>());
    }
  }
  t_begin.save(dir + "/t_begin.npy", {4, 4});
  t_end.save(dir + "/t_end.npy", {4, 4});
  eval_begin.save(dir + "/eval_begin.npy", {4, 4});
  eval_end.save(dir + "/eval_end.npy", {4, 4});
  h.save(dir + "/h.npy", {12, 12});
  g.save(dir + "/g.npy", {12});
  error.save(dir + "/error.npy");
  eval_error.save(dir + "/eval_error.npy");
  save_ints(dir + "/num_correspondences.npy", num_correspondences);
  deskewed.save(dir + "/deskewed.npy", {3});
}

int main(int argc, char** argv) {
  const std::string out = std::string(argv[2]) + "/ct/";
  // Names can follow, to do only these.
  const auto selected = [&](const std::string& name) { return argc <= 3 || std::count(argv + 3, argv + argc, name); };

  if (selected("short")) {
    write_config(1, 1, false);
    Run start(out + "start", {0, 1, 29}, true);
    // With a gap that is longer than the time window, and covariances
    write_config(1, 1, true);
    Run gap(out + "gap", {322}, true);
    for_each_scan("/bag", [&](int scan, const PreprocessedFrame::Ptr& frame, double ms) {
      if (scan < 30) {
        start.insert(scan, frame, ms);
      }
      if ((scan >= 300 && scan < 312) || (scan >= 322 && scan < 334)) {
        gap.insert(scan, frame, ms);
      }
      if (scan == 29) {
        dump_factor(out + "factor/0", start, frame);
      }
      if (scan == 311) {
        dump_factor(out + "factor/1", gap, frame);
      }
      return scan < 333;
    });
    start.save();
    gap.save();
  }

  // The whole bag, with different numbers of threads for the preprocessing and the odometry
  const std::map<std::string, std::pair<int, int>> runs = {{"full", {1, 1}}, {"full_odometry_2_threads", {1, 2}}, {"full_2_threads", {2, 2}}, {"full_4_threads", {4, 4}}};
  for (const auto& [name, threads] : runs) {
    if (selected(name)) {
      write_config(threads.first, threads.second, false);
      Run run(out + name, {}, false);
      for_each_scan("/bag", [&](int scan, const PreprocessedFrame::Ptr& frame, double ms) {
        run.insert(scan, frame, ms);
        return true;
      });
      run.save();
    }
  }
  return 0;
}
