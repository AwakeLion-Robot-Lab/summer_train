#pragma once

#include <Eigen/Geometry>
#include <nlohmann/json.hpp>

#include <optional>

#include "sensor/serial/serial_command.hpp"

namespace tools::plotjuggler {

struct GimbalCommandSample {
  double t_seconds{0.0};
  std::optional<double> gimbal_yaw_deg;
  std::optional<double> gimbal_pitch_deg;
  std::optional<double> cmd_yaw_deg;
  std::optional<double> cmd_pitch_deg;
  std::optional<double> cmd_yaw_err_deg;
  std::optional<double> cmd_pitch_err_deg;
  std::optional<int> cmd_shoot;
};

// 统一 gimbal 与 cmd 的角度口径（degree，pitch 向上为正），
// 并在跨越 +-180 deg 时保持两条 yaw 曲线位于同一连续分支。
class GimbalCommandAligner {
public:
  GimbalCommandSample update(
    double t_seconds,
    const std::optional<Eigen::Quaterniond>& q_world_barrel,
    const std::optional<L1Sensor::SerialCommand>& mcu_command) noexcept;

  GimbalCommandSample updateAnglesRad(
    double t_seconds,
    std::optional<double> gimbal_yaw_rad,
    std::optional<double> gimbal_pitch_up_rad,
    std::optional<double> cmd_yaw_rad,
    std::optional<double> cmd_pitch_up_rad,
    std::optional<bool> cmd_shoot = std::nullopt) noexcept;

  void reset() noexcept;

private:
  std::optional<double> last_unwrapped_yaw_rad_;
};

// 将对齐后的 gimbal/ 与 cmd/ 字段写入 PlotJuggler JSON 载荷。
void writeGimbalCommandTelemetry(
  nlohmann::json& data,
  const GimbalCommandSample& sample);

}  // namespace tools::plotjuggler
