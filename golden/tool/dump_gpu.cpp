// Dumps what dump_golden does not cover of the GPU code: voxelmaps without dropped points, unary factors, surface
// validation, poses far from the origin, one batch for all factors, and the overlap with several targets.
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>

#include <gtsam/geometry/Pose3.h>
#include <gtsam/linear/HessianFactor.h>

#include <gtsam_points/ann/kdtree.hpp>
#include <gtsam_points/cuda/nonlinear_factor_set_gpu.hpp>
#include <gtsam_points/factors/integrated_vgicp_factor_gpu.hpp>
#include <gtsam_points/types/gaussian_voxelmap_gpu.hpp>
#include <gtsam_points/types/point_cloud_cpu.hpp>
#include <gtsam_points/types/point_cloud_gpu.hpp>
#include <gtsam_points/util/read_points.hpp>

#include <glim/common/cloud_covariance_estimation.hpp>

#include "stack.hpp"

using gtsam::Pose3;
using gtsam::Vector3;
using gtsam::Vector6;

constexpr int NUM_FRAMES = 5;
constexpr int K = 10;

void dump_voxelmap(const std::string& dir, const gtsam_points::GaussianVoxelMapGPU& voxelmap) {
  std::filesystem::create_directories(dir);
  const auto counts = gtsam_points::download_voxel_num_points(voxelmap);
  const auto means = gtsam_points::download_voxel_means(voxelmap);
  const auto covs = gtsam_points::download_voxel_covs(voxelmap);

  std::vector<int64_t> coords, counts_;
  Stack means_, covs_;
  for (const auto& bucket : gtsam_points::download_buckets(voxelmap)) {
    if (bucket.second >= 0) {
      coords.insert(coords.end(), bucket.first.data(), bucket.first.data() + 3);
      counts_.push_back(counts[bucket.second]);
      means_.push(means[bucket.second]);
      covs_.push(covs[bucket.second]);
    }
  }
  save_npy(dir + "/coords.npy", {counts_.size(), 3}, coords);
  save_npy(dir + "/num_points.npy", {counts_.size()}, counts_);
  means_.save(dir + "/means.npy", {3});
  covs_.save(dir + "/covs.npy", {3, 3});
}

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: dump_gpu <kitti_07_dump> <output dir>" << std::endl;
    return 1;
  }
  const std::string input = argv[1];
  const std::string out = std::string(argv[2]) + "/gpu";

  const std::vector<double> resolutions = {0.5, 1.0};
  std::vector<Pose3> poses;
  std::vector<gtsam_points::PointCloudGPU::Ptr> frames;
  std::vector<std::vector<gtsam_points::GaussianVoxelMapGPU::Ptr>> voxelmaps(resolutions.size());

  std::ifstream ifs(input + "/graph.txt");
  for (int f = 0; f < NUM_FRAMES; f++) {
    std::string token;
    double x, y, z, qx, qy, qz, qw;
    ifs >> token >> x >> y >> z >> qx >> qy >> qz >> qw;
    poses.emplace_back(gtsam::Rot3(Eigen::Quaterniond(qw, qx, qy, qz).normalized()), Vector3(x, y, z));

    // The same points, normals and covariances as in frames/.
    char name[16];
    std::snprintf(name, sizeof(name), "%06d", f);
    std::vector<Eigen::Vector4d> points;
    for (const auto& p : gtsam_points::read_points(input + "/" + name + "/points.bin")) {
      points.emplace_back(p[0], p[1], p[2], 1.0);
    }
    gtsam_points::KdTree tree(points.data(), points.size());
    std::vector<int> neighbors;
    for (const auto& pt : points) {
      std::vector<size_t> indices(K);
      std::vector<double> sq_dists(K);
      tree.knn_search(pt.data(), K, indices.data(), sq_dists.data());
      neighbors.insert(neighbors.end(), indices.begin(), indices.end());
    }
    std::vector<Eigen::Vector4d> normals;
    std::vector<Eigen::Matrix4d> covs;
    glim::CloudCovarianceEstimation(1).estimate(points, neighbors, normals, covs);
    gtsam_points::PointCloudCPU cpu(points);
    cpu.add_normals(normals);
    cpu.add_covs(covs);
    frames.push_back(gtsam_points::PointCloudGPU::clone(cpu));

    for (size_t r = 0; r < resolutions.size(); r++) {
      // Drop rate 0 instead of the default 1e-3, so that every point is in the map.
      auto voxelmap = std::make_shared<gtsam_points::GaussianVoxelMapGPU>(resolutions[r], 8192 * 2, 10, 0.0);
      voxelmap->insert(*frames.back());
      voxelmaps[r].push_back(voxelmap);
      dump_voxelmap(out + "/voxelmaps/" + name + (r == 0 ? "_0.5" : "_1.0"), *voxelmap);
    }
  }
  if (!ifs) {
    std::cerr << "failed to read " << input << "/graph.txt" << std::endl;
    return 1;
  }

  // Every ordered pair of frames x resolution x surface validation x distance from the origin.
  std::mt19937 mt(4);
  std::uniform_real_distribution<> u(-1.0, 1.0);
  std::vector<int64_t> targets, sources, surface;
  Stack res_, T_target, T_source, T_target_eval, T_source_eval;
  gtsam::Values values, eval_values;
  std::vector<gtsam_points::IntegratedVGICPFactorGPU::shared_ptr> factors;
  gtsam_points::NonlinearFactorSetGPU set;

  for (const Vector3& offset : {Vector3(0, 0, 0), Vector3(5000, -3000, 50)}) {
    for (bool surface_validation : {false, true}) {
      for (size_t r = 0; r < resolutions.size(); r++) {
        for (int t = 0; t < NUM_FRAMES; t++) {
          for (int s = 0; s < NUM_FRAMES; s++) {
            if (t == s) {
              continue;
            }
            const auto perturb = [&](const Pose3& T, double scale) {
              return T * Pose3::Expmap(scale * Vector6(Vector6::NullaryExpr([&] { return u(mt); })));
            };
            const auto move = [&](const Pose3& T) { return Pose3(T.rotation(), T.translation() + offset); };
            const size_t n = targets.size();
            values.insert(2 * n, perturb(move(poses[t]), 0.02));
            values.insert(2 * n + 1, perturb(move(poses[s]), 0.02));
            eval_values.insert(2 * n, perturb(values.at<Pose3>(2 * n), 0.01));
            eval_values.insert(2 * n + 1, perturb(values.at<Pose3>(2 * n + 1), 0.01));

            targets.push_back(t);
            sources.push_back(s);
            surface.push_back(surface_validation);
            res_.push(resolutions[r]);
            T_target.push(values.at<Pose3>(2 * n).matrix());
            T_source.push(values.at<Pose3>(2 * n + 1).matrix());
            T_target_eval.push(eval_values.at<Pose3>(2 * n).matrix());
            T_source_eval.push(eval_values.at<Pose3>(2 * n + 1).matrix());

            // Even: binary, odd: unary with the target fixed at t_target.
            factors.push_back(gtsam::make_shared<gtsam_points::IntegratedVGICPFactorGPU>(2 * n, 2 * n + 1, voxelmaps[r][t], frames[s]));
            factors.push_back(
              gtsam::make_shared<gtsam_points::IntegratedVGICPFactorGPU>(values.at<Pose3>(2 * n), 2 * n + 1, voxelmaps[r][t], frames[s]));
            for (size_t i = factors.size() - 2; i < factors.size(); i++) {
              factors[i]->set_enable_surface_validation(surface_validation);
              set.add(factors[i]);
            }
          }
        }
      }
    }
  }

  // All factors in one batch.
  set.linearize(values);
  std::vector<gtsam::Matrix> G;
  std::vector<gtsam::Vector> g;
  Stack error[2], num_inliers[2], eval_error[2];
  for (size_t i = 0; i < factors.size(); i++) {
    const auto h = std::dynamic_pointer_cast<gtsam::HessianFactor>(factors[i]->linearize(values));
    G.push_back(h->information());
    g.push_back(h->linearTerm());
    error[i % 2].push(h->constantTerm());
    num_inliers[i % 2].push(factors[i]->num_inliers());
  }
  set.error(eval_values);
  for (size_t i = 0; i < factors.size(); i++) {
    eval_error[i % 2].push(factors[i]->error(eval_values));
  }

  Stack H_tt, H_ts, H_ss[2], b_t, b_s[2];
  for (size_t i = 0; i < factors.size(); i++) {
    // HessianFactor stores g = -b
    if (i % 2 == 0) {
      H_tt.push(G[i].block<6, 6>(0, 0));
      H_ts.push(G[i].block<6, 6>(0, 6));
      b_t.push(-g[i].segment<6>(0));
    }
    H_ss[i % 2].push(G[i].bottomRightCorner<6, 6>());
    b_s[i % 2].push(-g[i].tail<6>());
  }

  save_npy(out + "/target.npy", {targets.size()}, targets);
  save_npy(out + "/source.npy", {sources.size()}, sources);
  save_npy(out + "/surface.npy", {surface.size()}, surface);
  res_.save(out + "/resolution.npy");
  T_target.save(out + "/t_target.npy", {4, 4});
  T_source.save(out + "/t_source.npy", {4, 4});
  T_target_eval.save(out + "/t_target_eval.npy", {4, 4});
  T_source_eval.save(out + "/t_source_eval.npy", {4, 4});
  for (int unary = 0; unary < 2; unary++) {
    const std::string dir = out + (unary ? "/unary" : "/binary");
    std::filesystem::create_directories(dir);
    H_ss[unary].save(dir + "/h_ss.npy", {6, 6});
    b_s[unary].save(dir + "/b_s.npy", {6});
    error[unary].save(dir + "/error.npy");
    num_inliers[unary].save(dir + "/num_inliers.npy");
    eval_error[unary].save(dir + "/eval_error.npy");
  }
  H_tt.save(out + "/binary/h_tt.npy", {6, 6});
  H_ts.save(out + "/binary/h_ts.npy", {6, 6});
  b_t.save(out + "/binary/b_t.npy", {6});

  // Points of one frame that are in the voxelmap of at least one of the first k + 1 other frames.
  Stack union_overlap;
  for (size_t r = 0; r < resolutions.size(); r++) {
    for (int s = 0; s < NUM_FRAMES; s++) {
      std::vector<gtsam_points::GaussianVoxelMap::ConstPtr> others;
      std::vector<Eigen::Isometry3d> deltas;
      for (int t = 0; t < NUM_FRAMES; t++) {
        if (t != s) {
          others.push_back(voxelmaps[r][t]);
          deltas.push_back(Eigen::Isometry3d((poses[t].inverse() * poses[s]).matrix()));
          union_overlap.push(gtsam_points::overlap_gpu(others, frames[s], deltas));
        }
      }
    }
  }
  union_overlap.save(out + "/union_overlap.npy");
  std::cout << "dumped " << factors.size() << " GPU factors" << std::endl;
  return 0;
}
