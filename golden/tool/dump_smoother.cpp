// Stage 5: ISAM2Ext, IncrementalFixedLagSmootherExt and the smoother with fallback, one record per update.
#include <filesystem>
#include <iostream>
#include <random>

#include <gtsam/geometry/Pose3.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/navigation/ImuFactor.h>
#include <gtsam/nonlinear/PriorFactor.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PoseTranslationPrior.h>

#include <gtsam_points/factors/linear_damping_factor.hpp>
#include <gtsam_points/optimizers/incremental_fixed_lag_smoother_ext.hpp>
#include <gtsam_points/optimizers/incremental_fixed_lag_smoother_with_fallback.hpp>
#include <gtsam_points/optimizers/isam2_ext.hpp>

#include "stack.hpp"

using namespace gtsam;
using Bias = imuBias::ConstantBias;
using symbol_shorthand::B;
using symbol_shorthand::V;
using symbol_shorthand::X;

std::mt19937 mt(6);
std::uniform_real_distribution<> u(-1.0, 1.0);
Vector3 rand3(double scale) {
  return scale * Vector3(Vector3::NullaryExpr([&] { return u(mt); }));
}
Vector6 rand6(double rot, double trans) {
  return (Vector6() << rand3(rot), rand3(trans)).finished();
}

void save_ints(const std::string& path, const std::vector<int64_t>& v) {
  save_npy(path, {v.size()}, v);
}

// One entry per update. Entries of different length are concatenated, with offsets.
struct Log {
  std::vector<int64_t> keys, key_offsets{0};
  std::vector<double> theta, estimate, delta;
  std::vector<int64_t> value_offsets{0}, delta_offsets{0};
  // cliques sorted by their first frontal key: number of frontals, number of parents, keys
  std::vector<int64_t> cliques, clique_offsets{0};
  std::vector<int64_t> stats;

  static void push_value(std::vector<double>& out, const Value& value) {
    const auto append = [&](const Matrix& m) {
      for (int r = 0; r < m.rows(); r++) {
        for (int c = 0; c < m.cols(); c++) {
          out.push_back(m(r, c));
        }
      }
    };
    if (const auto* pose = dynamic_cast<const GenericValue<Pose3>*>(&value)) {
      append(pose->value().matrix());
    } else if (const auto* bias = dynamic_cast<const GenericValue<Bias>*>(&value)) {
      append(bias->value().vector());
    } else {
      append(value.cast<Vector3>());
    }
  }

  void push_values(const Values& linearization_point, const VectorValues& d, const Values& estimate_) {
    for (const Key key : linearization_point.keys()) {
      keys.push_back(key);
      push_value(theta, linearization_point.at(key));
      push_value(estimate, estimate_.at(key));
      const Vector& v = d.at(key);
      delta.insert(delta.end(), v.data(), v.data() + v.size());
    }
    key_offsets.push_back(keys.size());
    value_offsets.push_back(theta.size());
    delta_offsets.push_back(delta.size());
  }

  void push_tree(const gtsam_points::ISAM2Ext& isam) {
    std::map<Key, std::vector<int64_t>> sorted;
    for (const auto& [key, clique] : isam.nodes()) {
      const auto& c = *clique->conditional();
      if (key != c.front()) {
        continue;
      }
      auto& entry = sorted[key];
      entry = {int64_t(c.nrFrontals()), int64_t(c.nrParents())};
      entry.insert(entry.end(), c.begin(), c.end());
    }
    for (const auto& [_, entry] : sorted) {
      cliques.insert(cliques.end(), entry.begin(), entry.end());
    }
    clique_offsets.push_back(cliques.size());
  }

  void save(const std::string& prefix) const {
    save_ints(prefix + "_keys.npy", keys);
    save_ints(prefix + "_key_offsets.npy", key_offsets);
    save_npy(prefix + "_theta.npy", {theta.size()}, theta);
    save_npy(prefix + "_estimate.npy", {estimate.size()}, estimate);
    save_ints(prefix + "_value_offsets.npy", value_offsets);
    save_npy(prefix + "_delta.npy", {delta.size()}, delta);
    save_ints(prefix + "_delta_offsets.npy", delta_offsets);
    if (clique_offsets.size() > 1) {
      save_ints(prefix + "_cliques.npy", cliques);
      save_ints(prefix + "_clique_offsets.npy", clique_offsets);
    }
    const size_t n = key_offsets.size() - 1;
    save_npy(prefix + "_stats.npy", {n, stats.size() / n}, stats);
  }
};

void push_result(Log& log, const ISAM2Result& r) {
  for (const size_t v : {r.variablesRelinearized, r.variablesReeliminated, r.factorsRecalculated, r.cliques}) {
    log.stats.push_back(v);
  }
}

// ---------- ISAM2Ext on a pose graph with loops ----------

void dump_isam2(const std::string& dir) {
  std::filesystem::create_directories(dir);
  constexpr int n = 60;
  std::vector<Pose3> truth;
  for (int i = 0; i < n; i++) {
    const double a = 4.0 * M_PI * i / n;  // two laps
    truth.emplace_back(Rot3::Yaw(a + M_PI / 2) * Rot3::Expmap(rand3(0.1)), Vector3(10 * std::cos(a), 10 * std::sin(a), 0.05 * i));
  }

  struct Edge {
    int step, i, j, robust;
    Pose3 z;
  };
  std::vector<Edge> edges;
  std::vector<int64_t> new_key;  // key added by each update, or -1
  Values initial;
  Pose3 T = truth[0];
  for (int i = 0; i < n; i++) {
    const int step = new_key.size();
    new_key.push_back(i);
    if (i > 0) {
      const Pose3 z = truth[i - 1].between(truth[i]) * Pose3::Expmap(rand6(0.02, 0.05));
      T = T * z;
      edges.push_back({step, i - 1, i, 0, z});
    }
    initial.insert(i, T);
    if (i >= n / 2 && i % 4 == 0) {
      const double scale = i % 16 == 0 ? 1.0 : 0.01;  // some loops are outliers
      edges.push_back({step, i - n / 2, i, 1, truth[i - n / 2].between(truth[i]) * Pose3::Expmap(rand6(scale, 5 * scale))});
    }
    if (i % 5 == 4) {
      new_key.push_back(-1);  // update without input
    }
    if (i % 20 == 19) {  // a factor between known variables
      edges.push_back({int(new_key.size()), i - 15, i - 3, 0, truth[i - 15].between(truth[i - 3]) * Pose3::Expmap(rand6(0.02, 0.05))});
      new_key.push_back(-1);
    }
  }

  std::vector<int64_t> edge_ints;
  Stack edge_z, initial_;
  for (const auto& e : edges) {
    edge_ints.insert(edge_ints.end(), {e.step, e.i, e.j, e.robust});
    edge_z.push(e.z.matrix());
  }
  for (int i = 0; i < n; i++) {
    initial_.push(initial.at<Pose3>(i).matrix());
  }
  save_npy(dir + "/edges.npy", {edges.size(), 4}, edge_ints);
  edge_z.save(dir + "/edge_z.npy", {4, 4});
  initial_.save(dir + "/initial_poses.npy", {4, 4});
  save_ints(dir + "/new_key.npy", new_key);

  const auto odom = noiseModel::Isotropic::Precision(6, 1e4);
  const auto robust = noiseModel::Robust::Create(noiseModel::mEstimator::Huber::Create(1.0), noiseModel::Isotropic::Precision(6, 1e2));
  const std::vector<std::tuple<std::string, double, int>> configs = {{"glim", 0.1, 1}, {"thresh0", 0.0, 1}, {"skip10", 0.1, 10}};
  for (const auto& [name, threshold, skip] : configs) {
    ISAM2Params params;
    params.relinearizeSkip = skip;
    params.setRelinearizeThreshold(threshold);
    gtsam_points::ISAM2Ext isam(params);
    Log log;
    for (size_t step = 0; step < new_key.size(); step++) {
      NonlinearFactorGraph graph;
      Values values;
      if (step == 0) {
        graph.emplace_shared<gtsam_points::LinearDampingFactor>(0, 6, 1e10);
      }
      if (new_key[step] >= 0) {
        values.insert(new_key[step], initial.at<Pose3>(new_key[step]));
      }
      for (const auto& e : edges) {
        if (e.step == int(step)) {
          graph.emplace_shared<BetweenFactor<Pose3>>(e.i, e.j, e.z, e.robust ? SharedNoiseModel(robust) : SharedNoiseModel(odom));
        }
      }
      push_result(log, isam.update(graph, values));
      log.push_tree(isam);
      const VectorValues& delta = isam.getDelta();
      log.push_values(isam.getLinearizationPoint(), delta, isam.calculateEstimate());
    }
    log.save(dir + "/" + name);
    Stack best, covs;
    const Values best_ = isam.calculateBestEstimate();
    for (int i = 0; i < n; i++) {
      best.push(best_.at<Pose3>(i).matrix());
      covs.push(isam.marginalCovariance(i));
    }
    best.save(dir + "/" + name + "_best_estimate.npy", {4, 4});
    covs.save(dir + "/" + name + "_marginal_covariances.npy", {6, 6});
  }
}

// ---------- LiDAR-inertial odometry graph with a fixed lag ----------

constexpr double dt_imu = 0.01, dt_frame = 0.1, lag = 2.0;
constexpr int steps_per_frame = 10, num_frames = 70, keyframe_interval = 5;
constexpr int broken_frame = 29;  // only in the fallback scenario

struct FactorSink {
  NonlinearFactorGraph graph;
  // Pose measurements: frame, i (-1: prior), j. One row of z per measurement.
  std::vector<int64_t> pose_ints;
  Stack z;
  void pose(int frame, int i, int j, const Pose3& m, const SharedNoiseModel& noise) {
    if (i < 0) {
      graph.emplace_shared<PriorFactor<Pose3>>(X(j), m, noise);
    } else {
      graph.emplace_shared<BetweenFactor<Pose3>>(X(i), X(j), m, noise);
    }
    pose_ints.insert(pose_ints.end(), {frame, i, j});
    z.push(m.matrix());
  }
};


template <class Smoother>
void dump_odometry(const std::string& dir, bool broken) {
  std::filesystem::create_directories(dir);
  constexpr bool has_tree = std::is_same_v<Smoother, gtsam_points::IncrementalFixedLagSmootherExt>;
  mt.seed(7);

  const auto imu_params = PreintegrationParams::MakeSharedU(9.81);
  const double acc_noise = 0.05, gyro_noise = 0.02, int_noise = 0.001;
  imu_params->accelerometerCovariance = Matrix3::Identity() * acc_noise * acc_noise;
  imu_params->gyroscopeCovariance = Matrix3::Identity() * gyro_noise * gyro_noise;
  imu_params->integrationCovariance = Matrix3::Identity() * int_noise * int_noise;

  // The true motion is the exact integral of the noise-free samples.
  const Bias true_bias(Vector3(0.1, -0.05, 0.08), Vector3(0.01, -0.02, 0.015));
  std::vector<Vector3> acc, gyro;
  std::vector<NavState> truth{NavState(Rot3::Yaw(0.3), Point3(1, 2, 0.5), Vector3(1.0, 0.3, 0.0))};
  Stack imu;
  for (int k = 0; k + 1 < num_frames; k++) {
    PreintegratedImuMeasurements pim(imu_params);
    for (int s = 0; s < steps_per_frame; s++) {
      const double t = (k * steps_per_frame + s) * dt_imu;
      const Vector3 w(0.3 * std::sin(5 * t), 0.2 * std::cos(4 * t), 0.5);
      const Vector3 a(0.5 * std::sin(2 * t), 0.4, 9.81 + 0.5 * std::cos(9 * t));
      pim.integrateMeasurement(a, w, dt_imu);
      acc.push_back(a + true_bias.accelerometer() + rand3(0.05));
      gyro.push_back(w + true_bias.gyroscope() + rand3(0.01));
      imu.push((Vector6() << acc.back(), gyro.back()).finished());
    }
    truth.push_back(pim.predict(truth.back(), Bias()));
  }
  imu.save(dir + "/imu.npy", {6});

  ISAM2Params params;
  params.findUnusedFactorSlots = true;
  params.relinearizeSkip = 1;
  params.setRelinearizeThreshold(0.1);
  Smoother smoother(lag, params);

  const auto registration = noiseModel::Isotropic::Precision(6, 1e4);
  const auto bias_noise = noiseModel::Diagonal::Sigmas((Vector6() << Vector3::Constant(1e-2), Vector3::Constant(1e-3)).finished());
  Log log;
  FactorSink all;
  Stack initial_poses, initial_velocities, bias_hats, pose_covs, velocity_covs, bias_covs;
  std::vector<int64_t> frames;
  int last = -1;
  for (int k = 0; k < num_frames; k++) {
    if (broken && k == broken_frame) {
      continue;
    }
    FactorSink sink;
    Values values;
    FixedLagSmoother::KeyTimestampMap stamps;
    const double stamp = k * dt_frame;
    stamps[X(k)] = stamps[V(k)] = stamps[B(k)] = stamp;

    NavState predicted(truth[0].pose() * Pose3::Expmap(rand6(0.02, 0.1)), truth[0].velocity() + rand3(0.1));
    Bias bias;
    if (last >= 0) {
      const NavState state(
        smoother.template calculateEstimate<Pose3>(X(last)),
        smoother.template calculateEstimate<Vector3>(V(last)));
      bias = smoother.template calculateEstimate<Bias>(B(last));
      PreintegratedImuMeasurements pim(imu_params, bias);
      for (int s = last * steps_per_frame; s < k * steps_per_frame; s++) {
        pim.integrateMeasurement(acc[s], gyro[s], dt_imu);
      }
      predicted = pim.predict(state, bias);
      sink.graph.emplace_shared<BetweenFactor<Bias>>(B(last), B(k), Bias(), bias_noise);
      sink.graph.emplace_shared<ImuFactor>(X(last), V(last), X(k), V(k), B(last), pim);
      const auto measure = [&](int i) {
        return truth[i].pose().between(truth[k].pose()) * Pose3::Expmap(rand6(0.005, 0.02));
      };
      for (int i = k - 1; i >= std::max(0, k - 2); i--) {
        if (!(broken && i == broken_frame)) {
          sink.pose(k, i, k, measure(i), registration);
        }
      }
      for (int i = (k - 3) / keyframe_interval * keyframe_interval, c = 0; k >= 3 && i >= 0 && c < 6; i -= keyframe_interval, c++) {
        // Keyframes that left the window are constant, as in OdometryEstimationGPU.
        if (stamp - i * dt_frame > lag - 0.15) {
          sink.pose(k, -1, k, truth[i].pose() * measure(i), registration);
        } else {
          sink.pose(k, i, k, measure(i), registration);
        }
      }
    } else {
      sink.graph.emplace_shared<gtsam_points::LinearDampingFactor>(X(0), 6, 1e10);
      sink.graph.emplace_shared<PriorFactor<Vector3>>(V(0), predicted.velocity(), noiseModel::Isotropic::Precision(3, 1.0));
      sink.graph.emplace_shared<gtsam_points::LinearDampingFactor>(B(0), 6, 1e6);
    }
    values.insert(X(k), predicted.pose());
    values.insert(V(k), Vector3(predicted.velocity()));
    values.insert(B(k), bias);
    initial_poses.push(predicted.pose().matrix());
    initial_velocities.push(predicted.velocity());
    bias_hats.push(bias.vector());

    if (broken && last == broken_frame - 1) {
      // A pose without any constraint on its rotation and without a link to the rest: elimination fails.
      values.insert(X(broken_frame), truth[broken_frame].pose());
      stamps[X(broken_frame)] = broken_frame * dt_frame;
      sink.graph.emplace_shared<PoseTranslationPrior<Pose3>>(X(broken_frame), truth[broken_frame].pose().translation(), noiseModel::Isotropic::Precision(3, 1e4));
      Stack s;
      s.push(truth[broken_frame].pose().matrix());
      s.save(dir + "/broken_pose.npy", {4, 4});
    }

    all.pose_ints.insert(all.pose_ints.end(), sink.pose_ints.begin(), sink.pose_ints.end());
    all.z.data.insert(all.z.data.end(), sink.z.data.begin(), sink.z.data.end());
    all.z.n += sink.z.n;

    // GLIM updates twice per frame: with the new factors, then without input.
    for (int update = 0; update < 2; update++) {
      if (update == 0) {
        smoother.update(sink.graph, values, stamps);
      } else {
        smoother.update();
      }
      if constexpr (has_tree) {
        push_result(log, smoother.getISAM2Result());
        log.push_tree(smoother.getISAM2());
      } else {
        log.stats.push_back(smoother.fallbackHappened());
      }
      log.stats.push_back(smoother.getFactors().size());
      log.stats.push_back(smoother.getFactors().nrFactors());
      // Every variable is read one by one, which also refreshes the values that the fallback restarts from.
      const Values theta = smoother.getLinearizationPoint();
      Values estimate;
      for (const Key key : theta.keys()) {
        switch (Symbol(key).chr()) {
          case 'x':
            estimate.insert(key, smoother.template calculateEstimate<Pose3>(key));
            break;
          case 'v':
            estimate.insert(key, smoother.template calculateEstimate<Vector3>(key));
            break;
          default:
            estimate.insert(key, smoother.template calculateEstimate<Bias>(key));
        }
      }
      log.push_values(theta, smoother.getDelta(), estimate);
    }
    pose_covs.push(smoother.marginalCovariance(X(k)));
    velocity_covs.push(smoother.marginalCovariance(V(k)));
    bias_covs.push(smoother.marginalCovariance(B(k)));
    frames.push_back(k);
    last = k;
  }

  save_ints(dir + "/frames.npy", frames);
  initial_poses.save(dir + "/initial_poses.npy", {4, 4});
  initial_velocities.save(dir + "/initial_velocities.npy", {3});
  bias_hats.save(dir + "/initial_biases.npy", {6});
  save_npy(dir + "/pose_factors.npy", {all.pose_ints.size() / 3, 3}, all.pose_ints);
  all.z.save(dir + "/pose_factor_z.npy", {4, 4});
  pose_covs.save(dir + "/pose_covariances.npy", {6, 6});
  velocity_covs.save(dir + "/velocity_covariances.npy", {3, 3});
  bias_covs.save(dir + "/bias_covariances.npy", {6, 6});
  Stack truth_;
  for (const auto& s : truth) {
    truth_.push(s.pose().matrix());
  }
  truth_.save(dir + "/true_poses.npy", {4, 4});
  log.save(dir + "/log");
}

int main(int argc, char** argv) {
  const std::string out = std::string(argv[2]) + "/smoother";
  dump_isam2(out + "/isam2");
  dump_odometry<gtsam_points::IncrementalFixedLagSmootherExt>(out + "/fixed_lag", false);
  dump_odometry<gtsam_points::IncrementalFixedLagSmootherExtWithFallback>(out + "/fallback", true);
  std::cout << "dumped smoother data" << std::endl;
  return 0;
}
