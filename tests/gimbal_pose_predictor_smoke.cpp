#include "l5_telemetry/math.hpp"
#include "runtime/gimbal_pose_predictor.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
constexpr double kDegToRad = std::numbers::pi / 180.0;
constexpr double kRadToDeg = 180.0 / std::numbers::pi;

Clock::time_point timeAt(double seconds) {
  return Clock::time_point(
    std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds)));
}

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void requireNear(double actual, double expected, double tol, const std::string& label) {
  if (!std::isfinite(actual) || std::abs(actual - expected) > tol) {
    throw std::runtime_error(
      label + ": expected " + std::to_string(expected) + ", got " + std::to_string(actual));
  }
}

void testContinuityWrapAndPitchSign() {
  runtime::GimbalPosePredictor predictor;

  // 连续两帧实测姿态跨越 +177 -> +178 deg，抬头 5 -> 5.5 deg（右手系 pitch 为负）。
  const auto q0 = L6Telemetry::rpyToQuaternion(0.02, -5.0 * kDegToRad, 177.0 * kDegToRad);
  const auto q1 = L6Telemetry::rpyToQuaternion(0.02, -5.5 * kDegToRad, 178.0 * kDegToRad);
  predictor.onMeasurement(q0, timeAt(10.00));
  predictor.onMeasurement(q1, timeAt(10.02));

  // 构造跨过 +-180 deg 的未来 MPC 指令轨迹（+179 -> -178 deg，抬头 7 deg）。
  L4Planning::AimPlan plan;
  plan.valid = true;
  plan.using_MPC = true;
  plan.generated_at = timeAt(10.02);
  for (int k = 0; k < 20; ++k) {
    L4Planning::AimSample s;
    s.execute_time = timeAt(10.02 + k * 0.01);
    s.yaw = L6Telemetry::limit_rad((179.0 + 0.5 * k) * kDegToRad);
    s.pitch = 7.0 * kDegToRad;  // 规划系向上为正
    s.yaw_rate = 50.0 * kDegToRad;
    s.pitch_rate = 0.0;
    plan.samples.push_back(s);
  }
  predictor.updatePlan(plan, 0.0, 0.0, timeAt(10.02));

  // dt = 0 必须与最新实测姿态连续重合。
  const auto p0 = predictor.predictAt(timeAt(10.02));
  require(p0.has_value(), "dt=0 prediction must exist");
  require(p0->used_mpc, "active tracking should use MPC");
  requireNear(p0->yaw_rad * kRadToDeg, 178.0, 0.05, "dt=0 yaw continuity");
  requireNear(-p0->pitch_down_rad * kRadToDeg, 5.5, 0.05, "dt=0 pitch continuity");
  requireNear(p0->roll_rad, 0.02, 1e-6, "roll preserved");

  // 未来 40ms 应顺着 +180 -> -179 deg 方向前进且抬头角度增加，无 360 deg 反向跳变。
  const auto p40 = predictor.predictAt(timeAt(10.06));
  require(p40.has_value(), "dt=40ms prediction must exist");
  const double yaw_advance_deg =
    L6Telemetry::limit_rad(p40->yaw_rad - 178.0 * kDegToRad) * kRadToDeg;
  require(yaw_advance_deg > 1.0 && yaw_advance_deg < 6.0,
          "expected positive yaw advance across +-180 deg, got " + std::to_string(yaw_advance_deg));
  const double pitch_up_deg = -p40->pitch_down_rad * kRadToDeg;
  require(pitch_up_deg > 5.7 && pitch_up_deg <= 7.5,
          "expected upward pitch prediction toward 7 deg, got " + std::to_string(pitch_up_deg));

  // 超出最大外推时间返回空，避免断连后无界发散；早于锚点返回空以便走历史 SLERP。
  require(!predictor.predictAt(timeAt(10.01)).has_value(), "past timestamp must return nullopt");
  require(!predictor.predictAt(timeAt(10.20)).has_value(), "excessive horizon must return nullopt");

  // 下一包真实云台数据到达后立即重新锚定到新实测值。
  const auto q2 = L6Telemetry::rpyToQuaternion(0.02, -6.2 * kDegToRad, -179.5 * kDegToRad);
  predictor.onMeasurement(q2, timeAt(10.05));
  const auto p_reanchored = predictor.predictAt(timeAt(10.05));
  require(p_reanchored.has_value(), "reanchored prediction must exist");
  requireNear(p_reanchored->yaw_rad * kRadToDeg, -179.5, 0.05, "reanchored yaw");
  requireNear(-p_reanchored->pitch_down_rad * kRadToDeg, 6.2, 0.05, "reanchored pitch");
}

void testManualIdleGatePreventsFalsePull() {
  runtime::GimbalPosePredictor predictor;
  L1Sensor::SerialCommand cmd;
  cmd.yaw = 18.0 * kDegToRad;
  cmd.pitch = -1.0 * kDegToRad;  // 向上 1 deg
  predictor.updateDirectCommand(cmd, timeAt(1.00));

  // 云台未进入自瞄跟随，连续多帧停在 yaw=3 deg、pitch=-18 deg（与 cmd 差 15+ deg）。
  const auto q_idle = L6Telemetry::rpyToQuaternion(0.0, 18.0 * kDegToRad, 3.0 * kDegToRad);
  predictor.onMeasurement(q_idle, timeAt(1.00));
  predictor.onMeasurement(q_idle, timeAt(1.02));
  predictor.onMeasurement(q_idle, timeAt(1.04));

  const auto pred = predictor.predictAt(timeAt(1.08));
  require(pred.has_value(), "idle prediction should still return damped pose");
  require(!pred->used_mpc, "non-responding idle gimbal must not pull toward ignored cmd");
  requireNear(pred->yaw_rad * kRadToDeg, 3.0, 0.05, "idle yaw must stay near 3 deg");
  requireNear(-pred->pitch_down_rad * kRadToDeg, -18.0, 0.05, "idle pitch must stay near -18 deg");
}

void testRealRobotCsvAccuracy() {
  const std::filesystem::path csv_path =
    "/home/rm/rebuild/summer_train/logs/poltjuggler/gimbal_cmd_20261217_163553_535.csv";
  if (!std::filesystem::exists(csv_path)) {
    std::cout << "real CSV not found, skipping real-data benchmark\n";
    return;
  }

  struct Row {
    double t;
    double cmd_yaw_deg;
    double cmd_pitch_deg;
    double gimbal_yaw_deg;
    double gimbal_pitch_deg;
  };
  std::vector<Row> rows;
  std::ifstream in(csv_path);
  std::string line;
  std::getline(in, line);  // header
  while (std::getline(in, line)) {
    std::stringstream ss(line);
    std::string cols[5];
    bool ok = true;
    for (int i = 0; i < 5; ++i) {
      if (!std::getline(ss, cols[i], ',') || cols[i].empty()) {
        ok = false;
        break;
      }
    }
    if (!ok) continue;
    try {
      const double t = std::stod(cols[0]);
      if (t < 20.0) continue;  // 20s 之后为连续实机自瞄跟随小陀螺段
      rows.push_back({
        t, std::stod(cols[1]), std::stod(cols[2]), std::stod(cols[3]), std::stod(cols[4])});
    } catch (...) {
      continue;
    }
  }
  require(rows.size() > 200, "real CSV has too few active rows");

  // 模拟串口每 2 帧（~40ms）到达一次，检验期间 MPC 预测精度显著优于零阶保持（停在旧姿态）与匀速外推。
  runtime::GimbalPosePredictor predictor;
  double zoh_yaw_err = 0.0;
  double cv_yaw_err = 0.0;
  double mpc_yaw_err = 0.0;
  double zoh_pitch_err = 0.0;
  double mpc_pitch_err = 0.0;
  int eval_count = 0;

  for (std::size_t i = 0; i + 2 < rows.size(); i += 2) {
    const auto& r0 = rows[i];
    const auto q0 = L6Telemetry::rpyToQuaternion(
      0.0, -r0.gimbal_pitch_deg * kDegToRad, r0.gimbal_yaw_deg * kDegToRad);
    L1Sensor::SerialCommand cmd0;
    cmd0.yaw = r0.cmd_yaw_deg * kDegToRad;
    cmd0.pitch = -r0.cmd_pitch_deg * kDegToRad;
    predictor.updateDirectCommand(cmd0, timeAt(r0.t));
    predictor.onMeasurement(q0, timeAt(r0.t));

    if (i < 2) continue;
    const auto& r_prev = rows[i - 2];
    const double dt_prev = r0.t - r_prev.t;
    const double vy = (r0.gimbal_yaw_deg - r_prev.gimbal_yaw_deg) / std::max(dt_prev, 1e-3);

    // 评估 20ms 与 40ms 后的真实云台姿态（下一包串口到达前）。
    for (int offset : {1, 2}) {
      const auto& rt = rows[i + static_cast<std::size_t>(offset)];
      const auto pred = predictor.predictAt(timeAt(rt.t));
      require(pred.has_value(), "real CSV prediction should succeed");
      const double dt = rt.t - r0.t;
      zoh_yaw_err += std::abs(rt.gimbal_yaw_deg - r0.gimbal_yaw_deg);
      cv_yaw_err += std::abs(rt.gimbal_yaw_deg - (r0.gimbal_yaw_deg + vy * dt));
      mpc_yaw_err += std::abs(
        L6Telemetry::limit_rad(rt.gimbal_yaw_deg * kDegToRad - pred->yaw_rad) * kRadToDeg);
      zoh_pitch_err += std::abs(rt.gimbal_pitch_deg - r0.gimbal_pitch_deg);
      mpc_pitch_err += std::abs(rt.gimbal_pitch_deg - (-pred->pitch_down_rad * kRadToDeg));
      ++eval_count;
    }
  }

  const double zoh_y = zoh_yaw_err / eval_count;
  const double cv_y = cv_yaw_err / eval_count;
  const double mpc_y = mpc_yaw_err / eval_count;
  const double zoh_p = zoh_pitch_err / eval_count;
  const double mpc_p = mpc_pitch_err / eval_count;
  std::cout << "real CSV 20-40ms gap MAE (deg) | yaw: ZOH=" << zoh_y
            << " CV=" << cv_y << " MPC=" << mpc_y
            << " | pitch: ZOH=" << zoh_p << " MPC=" << mpc_p << '\n';
  require(mpc_y < zoh_y * 0.80, "MPC yaw MAE should improve significantly over ZOH");
  require(mpc_y < cv_y * 0.80, "MPC yaw MAE should improve significantly over CV");
  require(mpc_p < 0.08, "MPC pitch MAE should stay tight");
}

}  // namespace

int main() {
  testContinuityWrapAndPitchSign();
  testManualIdleGatePreventsFalsePull();
  testRealRobotCsvAccuracy();
  std::cout << "gimbal_pose_predictor_smoke passed\n";
  return 0;
}
