// Stage 4: noise models, basic factors, CCOLAMD orderings, elimination and Levenberg-Marquardt.
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <set>

#include <gtsam/geometry/Pose3.h>
#include <gtsam/inference/Ordering.h>
#include <gtsam/linear/GaussianBayesNet.h>
#include <gtsam/linear/GaussianFactorGraph.h>
#include <gtsam/linear/HessianFactor.h>
#include <gtsam/linear/JacobianFactor.h>
#include <gtsam/navigation/ImuBias.h>
#include <gtsam/nonlinear/LinearContainerFactor.h>
#include <gtsam/nonlinear/Marginals.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/PriorFactor.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PoseTranslationPrior.h>
#include <gtsam/symbolic/SymbolicFactorGraph.h>

#include <gtsam_points/factors/integrated_vgicp_factor.hpp>
#include <gtsam_points/factors/linear_damping_factor.hpp>
#include <gtsam_points/factors/rotate_vector3_factor.hpp>
#include <gtsam_points/features/covariance_estimation.hpp>
#include <gtsam_points/optimizers/levenberg_marquardt_ext.hpp>
#include <gtsam_points/types/gaussian_voxelmap_cpu.hpp>
#include <gtsam_points/types/point_cloud_cpu.hpp>
#include <gtsam_points/util/read_points.hpp>

#include <glim/common/cloud_covariance_estimation.hpp>
#include <gtsam_points/ann/kdtree.hpp>

#include "stack.hpp"

using namespace gtsam;
using Bias = imuBias::ConstantBias;

std::mt19937 mt(4);
std::uniform_real_distribution<> u(-1.0, 1.0);
Vector3 rand3(double scale) {
  return scale * Vector3(Vector3::NullaryExpr([&] { return u(mt); }));
}
Vector6 rand6(double rot, double trans) {
  return (Vector6() << rand3(rot), rand3(trans)).finished();
}
Pose3 rand_pose() {
  return Pose3(Rot3::Expmap(rand3(1.5)), rand3(10.0));
}
Matrix rand_information(int n) {
  const Matrix A = Matrix::NullaryExpr(n, n, [&] { return u(mt); });
  return A * A.transpose() * 10.0 + Matrix::Identity(n, n);
}

void one(const std::string& path, double v) {
  Stack s;
  s.push(v);
  s.save(path);
}

// Whitening of an error e and a Jacobian A for every noise model used by GLIM.
void dump_noise(const std::string& dir) {
  std::filesystem::create_directories(dir);
  const Matrix info = rand_information(6);
  const Vector sigmas = (Vector(6) << 0.1, 0.2, 0.3, 1.0, 2.0, 3.0).finished();
  Stack info_, sigmas_;
  info_.push(info);
  sigmas_.push(sigmas);
  info_.save(dir + "/information.npy", {6, 6});
  sigmas_.save(dir + "/sigmas.npy", {6});

  const std::vector<std::pair<std::string, SharedNoiseModel>> models = {
    {"isotropic_precision_1e3", noiseModel::Isotropic::Precision(6, 1e3)},
    {"isotropic_sigma_0.1", noiseModel::Isotropic::Sigma(6, 0.1)},
    {"diagonal_sigmas", noiseModel::Diagonal::Sigmas(sigmas)},
    {"gaussian_information", noiseModel::Gaussian::Information(info)},
    {"gaussian_covariance", noiseModel::Gaussian::Covariance(info.inverse())},
    {"huber_1.0_isotropic_precision_4", noiseModel::Robust::Create(noiseModel::mEstimator::Huber::Create(1.0), noiseModel::Isotropic::Precision(6, 4.0))},
  };
  // Small and large errors so that both branches of the Huber kernel are taken.
  std::vector<Vector> es;
  std::vector<Matrix> As;
  Stack e_, A_;
  for (int i = 0; i < 20; i++) {
    es.push_back(rand6(1.0, 1.0) * (i % 2 ? 0.05 : 2.0));
    As.push_back(Matrix::NullaryExpr(6, 6, [&] { return u(mt); }));
    e_.push(es.back());
    A_.push(As.back());
  }
  e_.save(dir + "/e.npy", {6});
  A_.save(dir + "/a.npy", {6, 6});
  for (const auto& [name, model] : models) {
    Stack whitened, loss, WA, Wb;
    for (size_t i = 0; i < es.size(); i++) {
      whitened.push(model->unweightedWhiten(es[i]));
      loss.push(model->loss(model->squaredMahalanobisDistance(es[i])));
      std::vector<Matrix> A = {As[i]};
      Vector b = es[i];
      model->WhitenSystem(A, b);
      WA.push(A[0]);
      Wb.push(b);
    }
    whitened.save(dir + "/" + name + "_whitened.npy", {6});
    loss.save(dir + "/" + name + "_loss.npy");
    WA.save(dir + "/" + name + "_system_a.npy", {6, 6});
    Wb.save(dir + "/" + name + "_system_b.npy", {6});
  }
}

// Error and augmented Jacobian [A1 A2 b] of each factor type at random values.
void dump_factors(const std::string& dir) {
  std::filesystem::create_directories(dir);
  constexpr int N = 20;
  const auto noise3 = noiseModel::Isotropic::Precision(3, 100.0);
  const auto noise6 = noiseModel::Diagonal::Sigmas((Vector(6) << 0.1, 0.2, 0.3, 1.0, 2.0, 3.0).finished());

  Stack x1, x2, z, v1, v2, zv, b1, b2, zb;
  std::map<std::string, std::pair<Stack, Stack>> results;
  std::map<std::string, std::vector<size_t>> dims;
  for (int i = 0; i < N; i++) {
    Values values;
    const Pose3 X1 = rand_pose(), X2 = rand_pose();
    // Half of the measurements are close to the truth, the other half far off.
    const Pose3 Z = X1.between(X2) * Pose3::Expmap(rand6(i % 2 ? 0.01 : 1.0, i % 2 ? 0.05 : 1.0));
    const Vector3 V1 = rand3(5.0), V2 = rand3(5.0), ZV = rand3(5.0);
    const Bias B1(rand6(0.1, 0.1)), B2(rand6(0.1, 0.1)), ZB(rand6(0.1, 0.1));
    values.insert(0, X1);
    values.insert(1, X2);
    values.insert(2, V1);
    values.insert(3, V2);
    values.insert(4, B1);
    values.insert(5, B2);
    x1.push(X1.matrix());
    x2.push(X2.matrix());
    z.push(Z.matrix());
    v1.push(V1);
    v2.push(V2);
    zv.push(ZV);
    b1.push(B1.vector());
    b2.push(B2.vector());
    zb.push(ZB.vector());

    const auto eval = [&](const std::string& name, const NonlinearFactor& factor) {
      const Matrix Ab = factor.linearize(values)->augmentedJacobian();
      results[name].first.push(factor.error(values));
      results[name].second.push(Ab);
      dims[name] = {size_t(Ab.rows()), size_t(Ab.cols())};
    };
    eval("prior_pose", PriorFactor<Pose3>(0, Z, noise6));
    eval("prior_vector3", PriorFactor<Vector3>(2, ZV, noise3));
    eval("prior_bias", PriorFactor<Bias>(4, ZB, noise6));
    eval("between_pose", BetweenFactor<Pose3>(0, 1, Z, noise6));
    eval("between_vector3", BetweenFactor<Vector3>(2, 3, ZV, noise3));
    eval("between_bias", BetweenFactor<Bias>(4, 5, ZB, noise6));
    eval("pose_translation_prior", PoseTranslationPrior<Pose3>(0, ZV, noise3));
    eval("rotate_vector3", gtsam_points::RotateVector3Factor(0, 3, ZV, noise3));
    eval(
      "between_pose_huber",
      BetweenFactor<Pose3>(0, 1, Z, noiseModel::Robust::Create(noiseModel::mEstimator::Huber::Create(1.0), noise6)));
  }
  x1.save(dir + "/x1.npy", {4, 4});
  x2.save(dir + "/x2.npy", {4, 4});
  z.save(dir + "/z_pose.npy", {4, 4});
  v1.save(dir + "/v1.npy", {3});
  v2.save(dir + "/v2.npy", {3});
  zv.save(dir + "/z_vector3.npy", {3});
  b1.save(dir + "/b1.npy", {6});
  b2.save(dir + "/b2.npy", {6});
  zb.save(dir + "/z_bias.npy", {6});
  for (auto& [name, r] : results) {
    r.first.save(dir + "/" + name + "_error.npy");
    r.second.save(dir + "/" + name + "_augmented_jacobian.npy", dims[name]);
  }

  // LinearContainerFactor: a Hessian factor moved away from its linearization point.
  Stack G_, g_, f_, T0, T1, errors, info, damping_error, damping_info;
  for (int i = 0; i < N; i++) {
    const Matrix G = rand_information(6);
    const Vector g = rand6(3.0, 3.0);
    const double f = 5.0 + u(mt);
    const Pose3 lin = rand_pose(), now = lin * Pose3::Expmap(rand6(0.2, 0.5));
    Values lin_values, values;
    lin_values.insert(0, lin);
    values.insert(0, now);
    const LinearContainerFactor factor(HessianFactor(0, G, g, f), lin_values);
    G_.push(G);
    g_.push(g);
    f_.push(f);
    T0.push(lin.matrix());
    T1.push(now.matrix());
    errors.push(factor.error(values));
    info.push(factor.linearize(values)->augmentedInformation());
    const gtsam_points::LinearDampingFactor damping(0, 6, 1e4);
    damping_error.push(damping.error(values));
    damping_info.push(damping.linearize(values)->augmentedInformation());
  }
  G_.save(dir + "/container_hessian.npy", {6, 6});
  g_.save(dir + "/container_gradient.npy", {6});
  f_.save(dir + "/container_constant.npy");
  T0.save(dir + "/container_linearization_point.npy", {4, 4});
  T1.save(dir + "/container_values.npy", {4, 4});
  errors.save(dir + "/container_error.npy");
  info.save(dir + "/container_augmented_information.npy", {7, 7});
  damping_error.save(dir + "/damping_1e4_error.npy");
  damping_info.save(dir + "/damping_1e4_augmented_information.npy", {7, 7});
}

// Graphs are stored as a flat list of keys plus offsets (factor i = keys[offsets[i]..offsets[i+1]]).
void dump_orderings(const std::string& dir) {
  std::vector<int64_t> graph_factors{0}, offsets{0}, keys, graph_vars{0}, groups_, colamd, constrained;
  for (int g = 0; g < 60; g++) {
    const int n = g < 20 ? 3 + g : 20 + 12 * (g - 20);
    SymbolicFactorGraph graph;
    const auto add = [&](std::set<int> factor) {
      graph.push_back(gtsam::make_shared<SymbolicFactor>(SymbolicFactor::FromKeys(KeyVector(factor.begin(), factor.end()))));
      keys.insert(keys.end(), factor.begin(), factor.end());
      offsets.push_back(keys.size());
    };
    std::uniform_int_distribution<> pick(0, n - 1);
    add({0});
    for (int i = 1; i < n; i++) {
      add({i - 1, i});
    }
    for (int i = 0; i < n / 2; i++) {
      std::set<int> factor;
      const int arity = 2 + i % 4;
      while (int(factor.size()) < std::min(arity, n)) {
        factor.insert(pick(mt));
      }
      add(factor);
    }
    // Three constraint groups: 0 (first), 1, 2 (last), as in fixed-lag smoothing.
    FastMap<Key, int> groups;
    for (int i = 0; i < n; i++) {
      groups[i] = i < n / 5 ? 0 : (i >= n - 3 ? 2 : 1);
      groups_.push_back(groups[i]);
    }
    const VariableIndex index(graph);
    for (Key k : Ordering::Colamd(index)) {
      colamd.push_back(k);
    }
    for (Key k : Ordering::ColamdConstrained(index, groups)) {
      constrained.push_back(k);
    }
    graph_factors.push_back(offsets.size() - 1);
    graph_vars.push_back(colamd.size());
  }
  std::filesystem::create_directories(dir);
  const auto save = [&](const std::string& name, const std::vector<int64_t>& v) { save_npy(dir + "/" + name + ".npy", {v.size()}, v); };
  save("graph_factor_offsets", graph_factors);
  save("factor_key_offsets", offsets);
  save("keys", keys);
  save("graph_variable_offsets", graph_vars);
  save("groups", groups_);
  save("colamd", colamd);
  save("colamd_constrained", constrained);
}

// LM iterations as seen by the status callback, one row per tried lambda.
Values optimize(const NonlinearFactorGraph& graph, const Values& initial, gtsam_points::LevenbergMarquardtExtParams params, const std::string& prefix) {
  Stack log;
  params.callback = [&](const gtsam_points::LevenbergMarquardtOptimizationStatus& s, const Values&) {
    Eigen::Matrix<double, 6, 1> row;
    row << s.iterations, s.total_inner_iterations, s.error, s.cost_change, s.lambda, s.solve_success;
    log.push(row);
  };
  gtsam_points::LevenbergMarquardtOptimizerExt optimizer(graph, initial, params);
  const Values result = optimizer.optimize();
  log.save(prefix + "_log.npy", {6});
  one(prefix + "_final_error.npy", graph.error(result));
  return result;
}

void save_poses(const std::string& path, const Values& values, const std::vector<Key>& keys) {
  Stack s;
  for (Key k : keys) {
    s.push(values.at<Pose3>(k).matrix());
  }
  s.save(path, {4, 4});
}

void save_vectors(const std::string& path, const Values& values, const std::vector<Key>& keys) {
  Stack s;
  for (Key k : keys) {
    s.push(values.at<Vector3>(k));
  }
  s.save(path, {3});
}

// Pose graph: poses 0..n-1 and velocities 100..100+n-1.
void dump_pose_graph(const std::string& dir) {
  std::filesystem::create_directories(dir);
  constexpr int n = 40;
  std::vector<Key> pose_keys, vel_keys;
  std::vector<Pose3> truth;
  std::vector<Vector3> local_v;
  for (int i = 0; i < n; i++) {
    const double a = 4.0 * M_PI * i / n;  // two laps
    truth.emplace_back(Rot3::Yaw(a + M_PI / 2) * Rot3::Expmap(rand3(0.1)), Vector3(10 * std::cos(a), 10 * std::sin(a), 0.1 * i));
    local_v.push_back(Vector3(3, 0, 0) + rand3(0.2));
    pose_keys.push_back(i);
    vel_keys.push_back(100 + i);
  }

  NonlinearFactorGraph graph;
  Values initial;
  Stack between_z, local_v_;
  std::vector<Pose3> measured;
  std::vector<int64_t> between_i, between_j, between_robust;
  const auto odom_noise = noiseModel::Isotropic::Precision(6, 1e4);
  const auto robust = noiseModel::Robust::Create(noiseModel::mEstimator::Huber::Create(1.0), noiseModel::Isotropic::Precision(6, 1e2));
  graph.emplace_shared<gtsam_points::LinearDampingFactor>(0, 6, 1e10);
  const auto add_between = [&](int i, int j, const Pose3& z, bool is_robust) {
    if (is_robust) {
      graph.emplace_shared<BetweenFactor<Pose3>>(i, j, z, robust);
    } else {
      graph.emplace_shared<BetweenFactor<Pose3>>(i, j, z, odom_noise);
    }
    between_i.push_back(i);
    between_j.push_back(j);
    between_robust.push_back(is_robust);
    between_z.push(z.matrix());
    measured.push_back(z);
  };
  for (int i = 1; i < n; i++) {
    add_between(i - 1, i, truth[i - 1].between(truth[i]) * Pose3::Expmap(rand6(0.01, 0.02)), false);
  }
  for (int i = 0; i + n / 2 < n; i += 3) {
    // Every fourth loop is an outlier.
    const double scale = i % 4 == 0 ? 1.0 : 0.01;
    add_between(i, i + n / 2, truth[i].between(truth[i + n / 2]) * Pose3::Expmap(rand6(scale, 5 * scale)), true);
  }
  Pose3 T = truth[0];
  for (int i = 0; i < n; i++) {
    if (i > 0) {
      T = T * measured[i - 1];
    }
    initial.insert(i, T * Pose3::Expmap(rand6(0.05, 0.3)));
    initial.insert(100 + i, rand3(1.0));
    graph.emplace_shared<gtsam_points::RotateVector3Factor>(i, 100 + i, local_v[i], noiseModel::Isotropic::Precision(3, 1e3));
    local_v_.push(local_v[i]);
    if (i > 0) {
      graph.emplace_shared<BetweenFactor<Vector3>>(100 + i - 1, 100 + i, Vector3::Zero(), noiseModel::Isotropic::Precision(3, 1.0));
    }
  }
  save_npy(dir + "/between_i.npy", {between_i.size()}, between_i);
  save_npy(dir + "/between_j.npy", {between_j.size()}, between_j);
  save_npy(dir + "/between_robust.npy", {between_robust.size()}, between_robust);
  between_z.save(dir + "/between_z.npy", {4, 4});
  local_v_.save(dir + "/local_velocity.npy", {3});
  save_poses(dir + "/initial_poses.npy", initial, pose_keys);
  save_vectors(dir + "/initial_velocities.npy", initial, vel_keys);

  // Linear system at the initial values. Columns follow increasing keys (6 per pose, then 3 per velocity).
  const auto linear = graph.linearize(initial);
  const Ordering ordering = Ordering::Colamd(graph);
  std::vector<int64_t> ordering_(ordering.begin(), ordering.end());
  save_npy(dir + "/ordering_colamd.npy", {ordering_.size()}, ordering_);
  const auto [H, b] = linear->hessian();
  Stack H_, b_, d_seq, d_multi;
  H_.push(H);
  b_.push(b);
  H_.save(dir + "/hessian.npy", {size_t(H.rows()), size_t(H.cols())});
  b_.save(dir + "/hessian_rhs.npy", {size_t(b.size())});
  one(dir + "/initial_error.npy", graph.error(initial));

  // The gauge is fixed by the damping factor, so the system can be solved directly.
  const auto bayes_net = linear->eliminateSequential(ordering);
  d_seq.push(bayes_net->optimize().vector());
  d_multi.push(linear->eliminateMultifrontal(ordering)->optimize().vector());
  d_seq.save(dir + "/delta_sequential.npy", {size_t(b.size())});
  d_multi.save(dir + "/delta_multifrontal.npy", {size_t(b.size())});
  one(dir + "/bayes_net_log_determinant.npy", bayes_net->logDeterminant());

  // Conditionals in elimination order: [R S d] flattened, parents given as keys.
  std::vector<int64_t> parents, parent_offsets{0}, matrix_offsets{0};
  std::vector<double> matrices;
  for (const auto& c : *bayes_net) {
    for (auto it = c->beginParents(); it != c->endParents(); ++it) {
      parents.push_back(*it);
    }
    parent_offsets.push_back(parents.size());
    const Matrix Ab = c->augmentedJacobian();
    for (int r = 0; r < Ab.rows(); r++) {
      for (int k = 0; k < Ab.cols(); k++) {
        matrices.push_back(Ab(r, k));
      }
    }
    matrix_offsets.push_back(matrices.size());
  }
  save_npy(dir + "/conditional_parents.npy", {parents.size()}, parents);
  save_npy(dir + "/conditional_parent_offsets.npy", {parent_offsets.size()}, parent_offsets);
  save_npy(dir + "/conditional_matrices.npy", {matrices.size()}, matrices);
  save_npy(dir + "/conditional_matrix_offsets.npy", {matrix_offsets.size()}, matrix_offsets);

  gtsam_points::LevenbergMarquardtExtParams params;
  Values result = optimize(graph, initial, params, dir + "/lm_default");
  save_poses(dir + "/lm_default_poses.npy", result, pose_keys);
  save_vectors(dir + "/lm_default_velocities.npy", result, vel_keys);
  const Marginals marginals(graph, result);
  Stack covs;
  for (Key k : pose_keys) {
    covs.push(marginals.marginalCovariance(k));
  }
  covs.save(dir + "/marginal_covariances.npy", {6, 6});

  params.setDiagonalDamping(true);
  result = optimize(graph, initial, params, dir + "/lm_diagonal");
  save_poses(dir + "/lm_diagonal_poses.npy", result, pose_keys);

  params = gtsam_points::LevenbergMarquardtExtParams();
  params.setlambdaInitial(1e3);
  params.setMaxIterations(10);
  result = optimize(graph, initial, params, dir + "/lm_lambda1e3_iter10");
  save_poses(dir + "/lm_lambda1e3_iter10_poses.npy", result, pose_keys);

  // A bad initial guess, so that LM also has to reject steps. Uses its own generator to leave the other data unchanged.
  std::mt19937 far_mt(5);
  Values far = initial;
  for (Key k : pose_keys) {
    const Vector6 noise = Vector6::NullaryExpr([&] { return u(far_mt); });
    far.update(k, initial.at<Pose3>(k) * Pose3::Expmap((Vector6() << 2.0 * noise.head<3>(), 20.0 * noise.tail<3>()).finished()));
  }
  save_poses(dir + "/far_initial_poses.npy", far, pose_keys);
  result = optimize(graph, far, gtsam_points::LevenbergMarquardtExtParams(), dir + "/lm_far");
  save_poses(dir + "/lm_far_poses.npy", result, pose_keys);
}

// Registration of the five KITTI submaps with VGICP factors between all pairs (voxel resolution 1.0).
void dump_registration(const std::string& dir, const std::string& input) {
  std::filesystem::create_directories(dir);
  std::ifstream ifs(input + "/graph.txt");
  std::vector<gtsam_points::PointCloudCPU::Ptr> frames;
  std::vector<gtsam_points::GaussianVoxelMapCPU::Ptr> voxelmaps;
  Values initial;
  std::vector<Key> keys;
  for (int f = 0; f < 5; f++) {
    std::string token;
    double x, y, z, qx, qy, qz, qw;
    ifs >> token >> x >> y >> z >> qx >> qy >> qz >> qw;
    const Pose3 T(Rot3(Eigen::Quaterniond(qw, qx, qy, qz).normalized()), Vector3(x, y, z));
    initial.insert(f, f == 0 ? T : Pose3(T * Pose3::Expmap(rand6(0.05, 0.2))));
    keys.push_back(f);

    char name[16];
    std::snprintf(name, sizeof(name), "%06d", f);
    std::vector<Eigen::Vector4d> points;
    for (const auto& p : gtsam_points::read_points(input + "/" + name + "/points.bin")) {
      points.emplace_back(p[0], p[1], p[2], 1.0);
    }
    gtsam_points::KdTree tree(points.data(), points.size());
    std::vector<int> neighbors;
    for (const auto& pt : points) {
      std::vector<size_t> indices(10);
      std::vector<double> sq_dists(10);
      tree.knn_search(pt.data(), 10, indices.data(), sq_dists.data());
      neighbors.insert(neighbors.end(), indices.begin(), indices.end());
    }
    auto frame = std::make_shared<gtsam_points::PointCloudCPU>(points);
    frame->add_covs(glim::CloudCovarianceEstimation(1).estimate(points, neighbors));
    frames.push_back(frame);
    voxelmaps.push_back(std::make_shared<gtsam_points::GaussianVoxelMapCPU>(1.0));
    voxelmaps.back()->insert(*frame);
  }

  NonlinearFactorGraph graph;
  graph.emplace_shared<PriorFactor<Pose3>>(0, initial.at<Pose3>(0), noiseModel::Isotropic::Precision(6, 1e6));
  for (int i = 0; i < 5; i++) {
    for (int j = i + 1; j < 5; j++) {
      auto factor = gtsam::make_shared<gtsam_points::IntegratedVGICPFactor>(i, j, voxelmaps[i], frames[j]);
      factor->set_num_threads(1);
      graph.add(factor);
    }
  }
  save_poses(dir + "/initial_poses.npy", initial, keys);
  save_poses(dir + "/lm_default_poses.npy", optimize(graph, initial, gtsam_points::LevenbergMarquardtExtParams(), dir + "/lm_default"), keys);
}

int main(int argc, char** argv) {
  const std::string out = std::string(argv[2]) + "/graph";
  dump_noise(out + "/noise");
  dump_factors(out + "/factors");
  dump_orderings(out + "/ordering");
  dump_pose_graph(out + "/pose_graph");
  dump_registration(out + "/registration", argv[1]);
  std::cout << "dumped graph data" << std::endl;
  return 0;
}
