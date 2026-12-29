// Stage 3: IMU preintegration, ImuFactor, bias handling and deskewing.
#include <filesystem>
#include <iostream>
#include <random>

#include <gtsam/linear/JacobianFactor.h>
#include <gtsam/navigation/ImuFactor.h>
#include <gtsam/nonlinear/Values.h>

#include <glim/common/cloud_deskewing.hpp>
#include <glim/common/imu_integration.hpp>
#include <glim/util/config.hpp>

#include "stack.hpp"

using namespace gtsam;
using Bias = imuBias::ConstantBias;

std::mt19937 mt(3);
std::uniform_real_distribution<> u(-1.0, 1.0);
Vector3 rand3(double scale) {
  return scale * Vector3(Vector3::NullaryExpr([&] { return u(mt); }));
}
Pose3 rand_pose(double rot, double trans) {
  return Pose3(Rot3::Expmap(rand3(rot)), rand3(trans));
}

void push_state(const NavState& s, Stack& T, Stack& v) {
  T.push(s.pose().matrix());
  v.push(s.velocity());
}

// Operations on NavState and single preintegration steps with their Jacobians.
void dump_steps(const std::string& dir) {
  std::filesystem::create_directories(dir);
  Stack T1, v1, T2, v2, xi, T_retract, v_retract, J_state, J_xi, local, J_l1, J_l2;
  Stack zeta, acc, gyro, dts, zeta_next, A_, B_, C_;
  for (int i = 0; i < 60; i++) {
    const NavState a(rand_pose(1.5, 10.0), rand3(5.0));
    const NavState b(rand_pose(1.5, 10.0), rand3(5.0));
    const double scale = i < 40 ? 1.0 : (i < 50 ? 1e-4 : 1e-9);
    Vector9 d;
    d << rand3(scale), rand3(scale), rand3(scale);
    Matrix9 H1, H2;
    push_state(a, T1, v1);
    push_state(b, T2, v2);
    xi.push(d);
    push_state(a.retract(d, H1, H2), T_retract, v_retract);
    J_state.push(H1);
    J_xi.push(H2);
    local.push(a.localCoordinates(b, H1, H2));
    J_l1.push(H1);
    J_l2.push(H2);

    const Vector3 ab = rand3(12.0), wb = rand3(3.0);
    const double dt = 0.005 * (1.5 + u(mt));
    Matrix9 A;
    Matrix93 B, C;
    zeta.push(d);
    acc.push(ab);
    gyro.push(wb);
    dts.push(dt);
    zeta_next.push(TangentPreintegration::UpdatePreintegrated(ab, wb, dt, d, A, B, C));
    A_.push(A);
    B_.push(B);
    C_.push(C);
  }
  T1.save(dir + "/a_pose.npy", {4, 4});
  v1.save(dir + "/a_vel.npy", {3});
  T2.save(dir + "/b_pose.npy", {4, 4});
  v2.save(dir + "/b_vel.npy", {3});
  xi.save(dir + "/xi.npy", {9});
  T_retract.save(dir + "/retract_pose.npy", {4, 4});
  v_retract.save(dir + "/retract_vel.npy", {3});
  J_state.save(dir + "/retract_jstate.npy", {9, 9});
  J_xi.save(dir + "/retract_jxi.npy", {9, 9});
  local.save(dir + "/local_a_b.npy", {9});
  J_l1.save(dir + "/local_ja.npy", {9, 9});
  J_l2.save(dir + "/local_jb.npy", {9, 9});
  zeta.save(dir + "/update_zeta.npy", {9});
  acc.save(dir + "/update_acc.npy", {3});
  gyro.save(dir + "/update_gyro.npy", {3});
  dts.save(dir + "/update_dt.npy");
  zeta_next.save(dir + "/update_result.npy", {9});
  A_.save(dir + "/update_a.npy", {9, 9});
  B_.save(dir + "/update_b.npy", {9, 3});
  C_.save(dir + "/update_c.npy", {9, 3});
}

void dump_sequence(const std::string& dir, int seq) {
  std::filesystem::create_directories(dir);

  // Smooth random motion sampled at 200 Hz with jitter, plus a duplicated stamp.
  const double t0 = 100.0 + seq;
  const int n = 30 + 20 * seq;
  const Vector3 a0 = rand3(3.0) + Vector3(0, 0, 9.81), a1 = rand3(4.0), w0 = rand3(0.5), w1 = rand3(1.5), phase = rand3(3.0);
  glim::IMUIntegrationParams params;
  params.acc_noise = 0.05;
  params.gyro_noise = 0.02;
  params.int_noise = 0.001;
  params.upright = true;
  glim::IMUIntegration integration(params);
  Stack imu;
  double t = t0;
  for (int i = 0; i < n; i++) {
    if (i != 10) {
      t += 0.005 * (1.0 + 0.2 * u(mt));
    }
    const double s = 8.0 * (t - t0);
    Eigen::Matrix<double, 7, 1> d;
    d << t, a0 + a1.cwiseProduct((phase.array() + s).sin().matrix()) + rand3(0.1), w0 + w1.cwiseProduct((phase.array() - s).cos().matrix()) + rand3(0.02);
    imu.push(d);
    integration.insert_imu(d[0], d.segment<3>(1), d.tail<3>());
  }

  // Even sequences end between two samples, odd ones after the last sample.
  const double start = t0 + 0.012, end = seq % 2 == 0 ? t - 0.0131 : t + 0.004;
  const Bias bias_hat(rand3(0.2), rand3(0.02)), bias(bias_hat.vector() + (Vector6() << rand3(0.05), rand3(0.005)).finished());
  const NavState state_i(rand_pose(1.5, 10.0), rand3(3.0));

  std::vector<double> pred_times;
  std::vector<Eigen::Isometry3d> pred_poses;
  const int cursor_poses = integration.integrate_imu(start, end, state_i, bias, pred_times, pred_poses);
  int num_integrated;
  const int cursor = integration.integrate_imu(start, end, bias_hat, &num_integrated);
  const PreintegratedImuMeasurements pim = integration.integrated_measurements();

  std::vector<double> delta_times;
  std::vector<Eigen::Matrix<double, 7, 1>> found;
  integration.find_imu_data(start, end, delta_times, found);
  Stack found_dt, found_imu;
  for (size_t i = 0; i < found.size(); i++) {
    found_dt.push(delta_times[i]);
    found_imu.push(found[i]);
  }

  imu.save(dir + "/imu.npy", {7});
  save_npy<double>(dir + "/start_end.npy", {2}, {start, end});
  save_npy<int64_t>(dir + "/cursor_poses_cursor_num_integrated.npy", {3}, {cursor_poses, cursor, num_integrated});
  found_dt.save(dir + "/found_dt.npy");
  found_imu.save(dir + "/found_imu.npy", {7});

  const auto one = [&](const std::string& name, const auto& m, std::vector<size_t> dims) {
    Stack s;
    s.push(m);
    s.save(dir + "/" + name + ".npy", dims);
  };
  one("bias_hat", bias_hat.vector(), {6});
  one("bias", bias.vector(), {6});
  one("pose_i", state_i.pose().matrix(), {4, 4});
  one("vel_i", state_i.velocity(), {3});
  one("pim_delta_t", pim.deltaTij(), {});
  one("pim_preintegrated", pim.preintegrated(), {9});
  one("pim_h_bias_acc", pim.preintegrated_H_biasAcc(), {9, 3});
  one("pim_h_bias_gyro", pim.preintegrated_H_biasOmega(), {9, 3});
  one("pim_cov", pim.preintMeasCov(), {9, 9});

  Matrix96 H_corrected;
  one("bias_corrected", pim.biasCorrectedDelta(bias, H_corrected), {9});
  one("bias_corrected_jbias", H_corrected, {9, 6});

  Matrix9 H_state;
  Matrix96 H_bias;
  const NavState predicted = pim.predict(state_i, bias, H_state, H_bias);
  one("predict_pose", predicted.pose().matrix(), {4, 4});
  one("predict_vel", predicted.velocity(), {3});
  one("predict_jstate", H_state, {9, 9});
  one("predict_jbias", H_bias, {9, 6});

  // Factor evaluated close to the prediction, as it happens in the odometry.
  const Pose3 pose_j = predicted.pose() * Pose3::Expmap((Vector6() << rand3(0.02), rand3(0.05)).finished());
  const Vector3 vel_j = predicted.velocity() + rand3(0.1);
  const ImuFactor factor(0, 1, 2, 3, 4, pim);
  Matrix H1, H2, H3, H4, H5;
  one("pose_j", pose_j.matrix(), {4, 4});
  one("vel_j", vel_j, {3});
  one("factor_error_vector", factor.evaluateError(state_i.pose(), state_i.velocity(), pose_j, vel_j, bias, H1, H2, H3, H4, H5), {9});
  one("factor_j_pose_i", H1, {9, 6});
  one("factor_j_vel_i", H2, {9, 3});
  one("factor_j_pose_j", H3, {9, 6});
  one("factor_j_vel_j", H4, {9, 3});
  one("factor_j_bias", H5, {9, 6});
  Values values;
  values.insert(0, state_i.pose());
  values.insert(1, state_i.velocity());
  values.insert(2, pose_j);
  values.insert(3, vel_j);
  values.insert(4, bias);
  one("factor_error", factor.error(values), {});
  // Whitened system, columns: pose_i, vel_i, pose_j, vel_j, bias, rhs
  one("factor_augmented_jacobian", factor.linearize(values)->augmentedJacobian(), {9, 25});

  Stack poses;
  for (const auto& T : pred_poses) {
    poses.push(T.matrix());
  }
  save_npy(dir + "/pred_times.npy", {pred_times.size()}, pred_times);
  poses.save(dir + "/pred_poses.npy", {4, 4});

  // Deskew a synthetic scan. The scan starts slightly after the first pose.
  const Pose3 T_imu_lidar = rand_pose(1.0, 0.2);
  const Eigen::Isometry3d T_il(T_imu_lidar.matrix());
  const double stamp = start + 0.003;
  std::vector<double> times;
  std::vector<Eigen::Vector4d> points;
  Stack times_, points_, deskewed_poses, deskewed_const;
  for (int i = 0; i < 3000; i++) {
    times.push_back((end - start) * 1.05 * i / 3000.0);
    points.emplace_back(30.0 * u(mt), 30.0 * u(mt), 5.0 * u(mt), 1.0);
    times_.push(times.back());
    points_.push(points.back().head<3>());
  }
  for (const auto& p : glim::CloudDeskewing().deskew(T_il, pred_times, pred_poses, stamp, times, points)) {
    deskewed_poses.push(p.head<3>());
  }
  const Vector3 linear_vel = rand3(3.0), angular_vel = rand3(1.5);
  for (const auto& p : glim::CloudDeskewing().deskew(T_il, linear_vel, angular_vel, times, points)) {
    deskewed_const.push(p.head<3>());
  }
  one("deskew_t_imu_lidar", T_il.matrix(), {4, 4});
  one("deskew_stamp", stamp, {});
  one("deskew_linear_vel", linear_vel, {3});
  one("deskew_angular_vel", angular_vel, {3});
  times_.save(dir + "/deskew_times.npy");
  points_.save(dir + "/deskew_points.npy", {3});
  deskewed_poses.save(dir + "/deskewed_imu_poses.npy", {3});
  deskewed_const.save(dir + "/deskewed_const_vel.npy", {3});
}

int main(int argc, char** argv) {
  const std::string out = std::string(argv[2]) + "/imu";
  glim::GlobalConfig::instance("/root/ros2_ws/install/glim/share/glim/config");
  dump_steps(out + "/steps");
  for (int i = 0; i < 8; i++) {
    dump_sequence(out + "/seq" + std::to_string(i), i);
  }
  std::cout << "dumped 8 IMU sequences" << std::endl;
  return 0;
}
