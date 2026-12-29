// Dumps intermediate results of the C++ GLIM stack so that the Rust port can be compared with them.
// Every matrix is stored in row-major order. See ../README.md for the list of files.
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>

#include <gtsam/geometry/Pose3.h>
#include <gtsam/linear/HessianFactor.h>
#include <gtsam/nonlinear/Values.h>

#include <glim/common/cloud_covariance_estimation.hpp>
#include <gtsam_points/ann/kdtree.hpp>
#include <gtsam_points/cuda/nonlinear_factor_set_gpu.hpp>
#include <gtsam_points/factors/integrated_vgicp_factor.hpp>
#include <gtsam_points/factors/integrated_vgicp_factor_gpu.hpp>
#include <gtsam_points/features/covariance_estimation.hpp>
#include <gtsam_points/types/gaussian_voxelmap_cpu.hpp>
#include <gtsam_points/types/gaussian_voxelmap_gpu.hpp>
#include <gtsam_points/types/point_cloud_cpu.hpp>
#include <gtsam_points/types/point_cloud_gpu.hpp>
#include <gtsam_points/util/read_points.hpp>

#include "stack.hpp"

using gtsam::Pose3;
using gtsam::Rot3;
using gtsam::Vector3;
using gtsam::Vector6;

constexpr int NUM_FRAMES = 5;
constexpr int K = 10;

// Exposes the voxel coordinates in their insertion order.
struct VoxelMapAccess : public gtsam_points::GaussianVoxelMapCPU {
  using GaussianVoxelMapCPU::GaussianVoxelMapCPU;
  const auto& voxel_list() const { return flat_voxels; }
};

void dump_lie(const std::string& dir) {
  std::filesystem::create_directories(dir);
  std::mt19937 mt(1);
  std::uniform_real_distribution<> u(-1.0, 1.0);

  std::vector<Vector6> xis;
  const auto rand6 = [&] { return Vector6(Vector6::NullaryExpr([&] { return u(mt); })); };
  for (int i = 0; i < 100; i++) {
    xis.push_back(rand6());
  }
  // Small angles, around the thresholds where the implementation switches to a Taylor expansion.
  for (double angle : {0.0, 1e-12, 1e-9, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1}) {
    for (int i = 0; i < 5; i++) {
      Vector6 xi = rand6();
      xi.head<3>() = xi.head<3>().normalized() * angle;
      xis.push_back(xi);
    }
  }
  // Angles close to pi.
  for (double d : {1e-1, 1e-2, 1e-3, 1e-5, 1e-7}) {
    for (int i = 0; i < 5; i++) {
      Vector6 xi = rand6();
      xi.head<3>() = xi.head<3>().normalized() * (M_PI - d);
      xis.push_back(xi);
    }
  }

  Stack xi_, exp_T, exp_J, log_xi, log_J, adj, rot_exp, rot_exp_J, rot_log, rot_log_J, quat;
  for (const auto& xi : xis) {
    gtsam::Matrix6 Je, Jl;
    gtsam::Matrix3 Jre, Jrl;
    const Pose3 T = Pose3::Expmap(xi, Je);
    const Rot3 R = Rot3::Expmap(xi.head<3>(), Jre);
    xi_.push(xi);
    exp_T.push(T.matrix());
    exp_J.push(Je);
    log_xi.push(Pose3::Logmap(T, Jl));
    log_J.push(Jl);
    adj.push(T.AdjointMap());
    rot_exp.push(R.matrix());
    rot_exp_J.push(Jre);
    rot_log.push(Rot3::Logmap(R, Jrl));
    rot_log_J.push(Jrl);
    const Eigen::Quaterniond q = R.toQuaternion();
    quat.push(Eigen::Vector4d(q.x(), q.y(), q.z(), q.w()));
  }
  xi_.save(dir + "/xi.npy", {6});
  exp_T.save(dir + "/pose_exp.npy", {4, 4});
  exp_J.save(dir + "/pose_exp_jacobian.npy", {6, 6});
  log_xi.save(dir + "/pose_log.npy", {6});
  log_J.save(dir + "/pose_log_jacobian.npy", {6, 6});
  adj.save(dir + "/pose_adjoint.npy", {6, 6});
  rot_exp.save(dir + "/rot_exp.npy", {3, 3});
  rot_exp_J.save(dir + "/rot_exp_jacobian.npy", {3, 3});
  rot_log.save(dir + "/rot_log.npy", {3});
  rot_log_J.save(dir + "/rot_log_jacobian.npy", {3, 3});
  quat.save(dir + "/rot_quaternion_xyzw.npy", {4});

  // Binary operations between consecutive poses, with their Jacobians.
  Stack comp, comp_J1, comp_J2, btw, btw_J1, btw_J2, inv, inv_J, pts, from, from_Jp, from_Jx, to, to_Jp, to_Jx, local, retract;
  for (size_t i = 0; i < xis.size(); i++) {
    const Pose3 A = Pose3::Expmap(xis[i]);
    const Pose3 B = Pose3::Expmap(xis[(i + 1) % xis.size()]);
    gtsam::Matrix6 J1, J2;
    Eigen::Matrix<double, 3, 6> Jp;
    gtsam::Matrix3 Jx;
    comp.push(A.compose(B, J1, J2).matrix());
    comp_J1.push(J1);
    comp_J2.push(J2);
    btw.push(A.between(B, J1, J2).matrix());
    btw_J1.push(J1);
    btw_J2.push(J2);
    inv.push(A.inverse(J1).matrix());
    inv_J.push(J1);
    const Vector3 p(10.0 * u(mt), 10.0 * u(mt), 10.0 * u(mt));
    pts.push(p);
    from.push(A.transformFrom(p, Jp, Jx));
    from_Jp.push(Jp);
    from_Jx.push(Jx);
    to.push(A.transformTo(p, Jp, Jx));
    to_Jp.push(Jp);
    to_Jx.push(Jx);
    local.push(A.localCoordinates(B));
    retract.push(A.retract(xis[(i + 1) % xis.size()]).matrix());
  }
  comp.save(dir + "/compose.npy", {4, 4});
  comp_J1.save(dir + "/compose_j1.npy", {6, 6});
  comp_J2.save(dir + "/compose_j2.npy", {6, 6});
  btw.save(dir + "/between.npy", {4, 4});
  btw_J1.save(dir + "/between_j1.npy", {6, 6});
  btw_J2.save(dir + "/between_j2.npy", {6, 6});
  inv.save(dir + "/inverse.npy", {4, 4});
  inv_J.save(dir + "/inverse_jacobian.npy", {6, 6});
  pts.save(dir + "/points.npy", {3});
  from.save(dir + "/transform_from.npy", {3});
  from_Jp.save(dir + "/transform_from_jpose.npy", {3, 6});
  from_Jx.save(dir + "/transform_from_jpoint.npy", {3, 3});
  to.save(dir + "/transform_to.npy", {3});
  to_Jp.save(dir + "/transform_to_jpose.npy", {3, 6});
  to_Jx.save(dir + "/transform_to_jpoint.npy", {3, 3});
  local.save(dir + "/local_coordinates.npy", {6});
  retract.save(dir + "/retract.npy", {4, 4});
}

void dump_voxelmap(const std::string& dir, const VoxelMapAccess& voxelmap) {
  std::filesystem::create_directories(dir);
  std::vector<int64_t> coords, counts;
  Stack means, covs;
  for (const auto& voxel : voxelmap.voxel_list()) {
    for (int i = 0; i < 3; i++) {
      coords.push_back(voxel->first.coord[i]);
    }
    counts.push_back(voxel->second.num_points);
    means.push(voxel->second.mean.head<3>());
    covs.push(voxel->second.cov.topLeftCorner<3, 3>());
  }
  save_npy(dir + "/coords.npy", {counts.size(), 3}, coords);
  save_npy(dir + "/num_points.npy", {counts.size()}, counts);
  means.save(dir + "/means.npy", {3});
  covs.save(dir + "/covs.npy", {3, 3});
}

// One linearization per row, plus the error at a second pose with the correspondences kept fixed.
struct VGICPRecords {
  Stack H_tt, H_ts, H_ss, b_t, b_s, error, inliers, eval_error;

  void push(const gtsam::GaussianFactor::shared_ptr& gaussian, double num_inliers, double eval) {
    const auto h = std::dynamic_pointer_cast<gtsam::HessianFactor>(gaussian);
    const gtsam::Matrix G = h->information();
    const gtsam::Vector g = h->linearTerm();
    H_tt.push(G.block<6, 6>(0, 0));
    H_ts.push(G.block<6, 6>(0, 6));
    H_ss.push(G.block<6, 6>(6, 6));
    // HessianFactor stores g = -b
    b_t.push(-g.segment<6>(0));
    b_s.push(-g.segment<6>(6));
    error.push(h->constantTerm());
    inliers.push(num_inliers);
    eval_error.push(eval);
  }

  void save(const std::string& dir) const {
    std::filesystem::create_directories(dir);
    H_tt.save(dir + "/h_tt.npy", {6, 6});
    H_ts.save(dir + "/h_ts.npy", {6, 6});
    H_ss.save(dir + "/h_ss.npy", {6, 6});
    b_t.save(dir + "/b_t.npy", {6});
    b_s.save(dir + "/b_s.npy", {6});
    error.save(dir + "/error.npy");
    inliers.save(dir + "/num_inliers.npy");
    eval_error.save(dir + "/eval_error.npy");
  }
};

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: dump_golden <kitti_07_dump> <output dir>" << std::endl;
    return 1;
  }
  const std::string input = argv[1];
  const std::string out = argv[2];

  dump_lie(out + "/lie");

  std::vector<Pose3> poses;
  std::ifstream ifs(input + "/graph.txt");
  Stack poses_;
  for (int i = 0; i < NUM_FRAMES; i++) {
    std::string token;
    double x, y, z, qx, qy, qz, qw;
    ifs >> token >> x >> y >> z >> qx >> qy >> qz >> qw;
    poses.emplace_back(Rot3(Eigen::Quaterniond(qw, qx, qy, qz).normalized()), Vector3(x, y, z));
    poses_.push(poses.back().matrix());
  }
  if (!ifs) {
    std::cerr << "failed to read " << input << "/graph.txt" << std::endl;
    return 1;
  }
  std::filesystem::create_directories(out + "/vgicp");
  poses_.save(out + "/vgicp/poses.npy", {4, 4});

  const std::vector<double> resolutions = {0.5, 1.0};
  std::vector<gtsam_points::PointCloudGPU::Ptr> frames;
  std::vector<std::vector<std::shared_ptr<VoxelMapAccess>>> voxelmaps(resolutions.size());
  std::vector<std::vector<gtsam_points::GaussianVoxelMapGPU::Ptr>> voxelmaps_gpu(resolutions.size());

  for (int f = 0; f < NUM_FRAMES; f++) {
    char name[16];
    std::snprintf(name, sizeof(name), "%06d", f);
    const std::string dir = out + "/frames/" + name;
    std::filesystem::create_directories(dir);

    std::vector<Eigen::Vector4d> points;
    Stack points_;
    for (const auto& p : gtsam_points::read_points(input + "/" + name + "/points.bin")) {
      points.emplace_back(p[0], p[1], p[2], 1.0);
      points_.push(points.back().head<3>());
    }
    points_.save(dir + "/points.npy", {3});

    gtsam_points::KdTree tree(points.data(), points.size());
    std::vector<int> neighbors;
    std::vector<int64_t> neighbors_;
    Stack sq_dists_;
    for (const auto& pt : points) {
      std::vector<size_t> indices(K);
      std::vector<double> sq_dists(K);
      if (tree.knn_search(pt.data(), K, indices.data(), sq_dists.data()) != K) {
        std::cerr << "fewer than " << K << " neighbors" << std::endl;
        return 1;
      }
      neighbors.insert(neighbors.end(), indices.begin(), indices.end());
      neighbors_.insert(neighbors_.end(), indices.begin(), indices.end());
      sq_dists_.push(Eigen::Map<const Eigen::VectorXd>(sq_dists.data(), K));
    }
    save_npy(dir + "/knn_indices.npy", {points.size(), K}, neighbors_);
    sq_dists_.save(dir + "/knn_sq_dists.npy", {K});

    std::vector<Eigen::Vector4d> normals;
    std::vector<Eigen::Matrix4d> covs;
    glim::CloudCovarianceEstimation(1).estimate(points, neighbors, normals, covs);
    Stack normals_, covs_;
    for (size_t i = 0; i < points.size(); i++) {
      normals_.push(normals[i].head<3>());
      covs_.push(covs[i].topLeftCorner<3, 3>());
    }
    normals_.save(dir + "/normals.npy", {3});
    covs_.save(dir + "/covs.npy", {3, 3});

    gtsam_points::PointCloudCPU cpu(points);
    cpu.add_normals(normals);
    cpu.add_covs(covs);
    frames.push_back(gtsam_points::PointCloudGPU::clone(cpu));

    for (size_t r = 0; r < resolutions.size(); r++) {
      auto voxelmap = std::make_shared<VoxelMapAccess>(resolutions[r]);
      voxelmap->insert(*frames.back());
      voxelmaps[r].push_back(voxelmap);
      dump_voxelmap(dir + "/voxelmap_" + (r == 0 ? "0.5" : "1.0"), *voxelmap);

      auto voxelmap_gpu = std::make_shared<gtsam_points::GaussianVoxelMapGPU>(resolutions[r]);
      voxelmap_gpu->insert(*frames.back());
      voxelmaps_gpu[r].push_back(voxelmap_gpu);
    }
  }

  // Every ordered pair of frames x every resolution x three noise levels.
  std::mt19937 mt(2);
  std::uniform_real_distribution<> u(-1.0, 1.0);
  std::vector<int64_t> targets, sources;
  Stack res_, T_target, T_source, T_target_eval, T_source_eval, overlap, overlap_gpu;
  VGICPRecords cpu, gpu, gpu_surface;

  for (size_t r = 0; r < resolutions.size(); r++) {
    for (int t = 0; t < NUM_FRAMES; t++) {
      for (int s = 0; s < NUM_FRAMES; s++) {
        if (t == s) {
          continue;
        }
        for (double noise : {0.0, 0.02, 0.1}) {
          const auto perturb = [&](const Pose3& T, double scale) {
            return T * Pose3::Expmap(scale * Vector6(Vector6::NullaryExpr([&] { return u(mt); })));
          };
          gtsam::Values values, eval_values;
          values.insert(0, perturb(poses[t], noise));
          values.insert(1, perturb(poses[s], noise));
          eval_values.insert(0, perturb(values.at<Pose3>(0), 0.01));
          eval_values.insert(1, perturb(values.at<Pose3>(1), 0.01));

          targets.push_back(t);
          sources.push_back(s);
          res_.push(resolutions[r]);
          T_target.push(values.at<Pose3>(0).matrix());
          T_source.push(values.at<Pose3>(1).matrix());
          T_target_eval.push(eval_values.at<Pose3>(0).matrix());
          T_source_eval.push(eval_values.at<Pose3>(1).matrix());

          const Eigen::Isometry3d delta((values.at<Pose3>(0).inverse() * values.at<Pose3>(1)).matrix());
          overlap.push(gtsam_points::overlap(voxelmaps[r][t], frames[s], delta));
          overlap_gpu.push(gtsam_points::overlap_gpu(voxelmaps_gpu[r][t], frames[s], delta));

          {
            gtsam_points::IntegratedVGICPFactor factor(0, 1, voxelmaps[r][t], frames[s]);
            const auto linearized = factor.linearize(values);
            cpu.push(linearized, factor.num_inliers(), factor.error(eval_values));
          }
          for (bool surface_validation : {false, true}) {
            auto factor = gtsam::make_shared<gtsam_points::IntegratedVGICPFactorGPU>(0, 1, voxelmaps_gpu[r][t], frames[s]);
            factor->set_enable_surface_validation(surface_validation);
            gtsam_points::NonlinearFactorSetGPU set;
            set.add(factor);
            set.linearize(values);
            const auto linearized = factor->linearize(values);
            const double num_inliers = factor->num_inliers();
            set.error(eval_values);
            (surface_validation ? gpu_surface : gpu).push(linearized, num_inliers, factor->error(eval_values));
          }
        }
      }
    }
  }

  const std::string dir = out + "/vgicp";
  save_npy(dir + "/target.npy", {targets.size()}, targets);
  save_npy(dir + "/source.npy", {sources.size()}, sources);
  res_.save(dir + "/resolution.npy");
  T_target.save(dir + "/t_target.npy", {4, 4});
  T_source.save(dir + "/t_source.npy", {4, 4});
  T_target_eval.save(dir + "/t_target_eval.npy", {4, 4});
  T_source_eval.save(dir + "/t_source_eval.npy", {4, 4});
  overlap.save(dir + "/overlap.npy");
  overlap_gpu.save(dir + "/overlap_gpu.npy");
  cpu.save(dir + "/cpu");
  gpu.save(dir + "/gpu");
  gpu_surface.save(dir + "/gpu_surface");
  std::cout << "dumped " << targets.size() << " VGICP cases" << std::endl;
  return 0;
}
