#include "plotjuggler_recorder/plotjuggler_telemetry.hpp"

#include "l5_telemetry/math.hpp"

#include <cmath>
#include <numbers>

namespace tools::plotjuggler {
namespace {

constexpr double kRadToDeg = 180.0 / std::numbers::pi;

bool isFinite(const std::optional<double>& value) noexcept {
  return value.has_value() && std::isfinite(*value);
}

}  // namespace

GimbalCommandSample GimbalCommandAligner::update(
  double t_seconds,
  const std::optional<Eigen::Quaterniond>& q_world_barrel,
  const std::optional<L1Sensor::SerialCommand>& mcu_command) noexcept
{
  std::optional<double> gimbal_yaw_rad;
  std::optional<double> gimbal_pitch_up_rad;
  if (q_world_barrel && q_world_barrel->coeffs().allFinite() &&
      q_world_barrel->norm() > 1e-9) {
    const Eigen::Vector3d ypr =
      L6Telemetry::eulers(q_world_barrel->normalized().toRotationMatrix(), 2, 1, 0);
    if (std::isfinite(ypr[0]) && std::isfinite(ypr[1])) {
      gimbal_yaw_rad = ypr[0];
      // 右手系 Ry pitch 向下为正，PlotJuggler 与规划层统一按向上为正展示。
      gimbal_pitch_up_rad = -ypr[1];
    }
  }

  std::optional<double> cmd_yaw_rad;
  std::optional<double> cmd_pitch_up_rad;
  std::optional<bool> cmd_shoot;
  if (mcu_command) {
    if (std::isfinite(mcu_command->yaw)) {
      cmd_yaw_rad = mcu_command->yaw;
    }
    if (std::isfinite(mcu_command->pitch)) {
      cmd_pitch_up_rad = -mcu_command->pitch;
    }
    cmd_shoot = mcu_command->shoot;
  }

  return updateAnglesRad(
    t_seconds, gimbal_yaw_rad, gimbal_pitch_up_rad,
    cmd_yaw_rad, cmd_pitch_up_rad, cmd_shoot);
}

GimbalCommandSample GimbalCommandAligner::updateAnglesRad(
  double t_seconds,
  std::optional<double> gimbal_yaw_rad,
  std::optional<double> gimbal_pitch_up_rad,
  std::optional<double> cmd_yaw_rad,
  std::optional<double> cmd_pitch_up_rad,
  std::optional<bool> cmd_shoot) noexcept
{
  GimbalCommandSample sample;
  sample.t_seconds = t_seconds;

  std::optional<double> raw_gimbal_yaw;
  std::optional<double> continuous_gimbal_yaw;
  if (isFinite(gimbal_yaw_rad)) {
    raw_gimbal_yaw = L6Telemetry::limit_rad(*gimbal_yaw_rad);
    if (last_unwrapped_yaw_rad_) {
      continuous_gimbal_yaw =
        *last_unwrapped_yaw_rad_ +
        L6Telemetry::limit_rad(*raw_gimbal_yaw - *last_unwrapped_yaw_rad_);
    } else {
      continuous_gimbal_yaw = *raw_gimbal_yaw;
    }
    last_unwrapped_yaw_rad_ = continuous_gimbal_yaw;
    sample.gimbal_yaw_deg = *continuous_gimbal_yaw * kRadToDeg;
  }

  if (isFinite(gimbal_pitch_up_rad)) {
    sample.gimbal_pitch_deg = *gimbal_pitch_up_rad * kRadToDeg;
  }

  std::optional<double> raw_cmd_yaw;
  if (isFinite(cmd_yaw_rad)) {
    raw_cmd_yaw = L6Telemetry::limit_rad(*cmd_yaw_rad);
    double aligned_cmd_yaw = *raw_cmd_yaw;
    if (continuous_gimbal_yaw && raw_gimbal_yaw) {
      // 以当前云台连续 yaw 为基准对齐命令 yaw，避免跨越 +-180 deg 时出现 360 deg 劈叉。
      aligned_cmd_yaw =
        *continuous_gimbal_yaw + L6Telemetry::limit_rad(*raw_cmd_yaw - *raw_gimbal_yaw);
    } else if (last_unwrapped_yaw_rad_) {
      aligned_cmd_yaw =
        *last_unwrapped_yaw_rad_ +
        L6Telemetry::limit_rad(*raw_cmd_yaw - *last_unwrapped_yaw_rad_);
      last_unwrapped_yaw_rad_ = aligned_cmd_yaw;
    } else {
      last_unwrapped_yaw_rad_ = aligned_cmd_yaw;
    }
    sample.cmd_yaw_deg = aligned_cmd_yaw * kRadToDeg;
  }

  if (isFinite(cmd_pitch_up_rad)) {
    sample.cmd_pitch_deg = *cmd_pitch_up_rad * kRadToDeg;
  }

  if (cmd_shoot) {
    sample.cmd_shoot = *cmd_shoot ? 1 : 0;
  }

  if (raw_gimbal_yaw && raw_cmd_yaw) {
    sample.cmd_yaw_err_deg =
      L6Telemetry::limit_rad(*raw_gimbal_yaw - *raw_cmd_yaw) * kRadToDeg;
  }
  if (sample.gimbal_pitch_deg && sample.cmd_pitch_deg) {
    sample.cmd_pitch_err_deg = *sample.gimbal_pitch_deg - *sample.cmd_pitch_deg;
  }

  return sample;
}

void GimbalCommandAligner::reset() noexcept {
  last_unwrapped_yaw_rad_.reset();
}

void writeGimbalCommandTelemetry(
  nlohmann::json& data,
  const GimbalCommandSample& sample)
{
  if (sample.gimbal_yaw_deg) {
    data["gimbal"]["yaw"] = *sample.gimbal_yaw_deg;
  }
  if (sample.gimbal_pitch_deg) {
    data["gimbal"]["pitch"] = *sample.gimbal_pitch_deg;
  }
  if (sample.cmd_yaw_deg) {
    data["cmd"]["yaw"] = *sample.cmd_yaw_deg;
  }
  if (sample.cmd_pitch_deg) {
    data["cmd"]["pitch"] = *sample.cmd_pitch_deg;
  }
  if (sample.cmd_shoot) {
    data["cmd"]["shoot"] = *sample.cmd_shoot;
  }
  if (sample.cmd_yaw_err_deg) {
    data["cmd"]["yaw_err"] = *sample.cmd_yaw_err_deg;
  }
  if (sample.cmd_pitch_err_deg) {
    data["cmd"]["pitch_err"] = *sample.cmd_pitch_err_deg;
  }
}

}  // namespace tools::plotjuggler
