#pragma once

#include <Eigen/Geometry>

#include <chrono>
#include <cstddef>
#include <mutex>
#include <optional>
#include <vector>

#include "l3_planning/types.hpp"
#include "sensor/serial/serial_command.hpp"

namespace runtime {

struct GimbalPosePredictorConfig {
  std::size_t horizon{15};
  double max_predict_seconds{0.08};
  double max_command_age_seconds{0.15};
  double yaw_angle_weight{400000.0};
  double yaw_velocity_weight{600.0};
  double pitch_angle_weight{250000.0};
  double pitch_velocity_weight{500.0};
  double acceleration_weight{1.0};
  double min_yaw_acceleration{-50.0};
  double max_yaw_acceleration{50.0};
  double min_pitch_acceleration{-100.0};
  double max_pitch_acceleration{100.0};
  double initial_angle_weight{1e9};
  double initial_velocity_weight{1e8};
  double velocity_filter_tau_s{0.015};
  double free_velocity_decay_tau_s{0.06};
  double max_follow_error_rad{0.4363323129985824};  // 25 deg
  double idle_check_error_rad{0.05235987755982989};  // 3 deg
  int max_non_responding_updates{2};
};

struct PredictedGimbalPose {
  Eigen::Quaterniond rotation{Eigen::Quaterniond::Identity()};
  double yaw_rad{0.0};
  double pitch_down_rad{0.0};
  double roll_rad{0.0};
  double yaw_rate_rad_s{0.0};
  double pitch_up_rate_rad_s{0.0};
  double lead_seconds{0.0};
  bool used_mpc{false};
};

// 收到云台真实姿态后，以实测角度与角速度为初值、以最新 MPC/串口指令为参考，
// 使用 TinyMPC 预计算未来多步云台方位角，供下一次串口姿态到达前的图像滤波与规划查询。
class GimbalPosePredictor {
public:
  using TimePoint = std::chrono::steady_clock::time_point;

  explicit GimbalPosePredictor(GimbalPosePredictorConfig config = {});

  // 串口收到新一帧云台实测姿态（barrel -> world）时调用，立即更新角速度并重算未来多步 MPC 预测。
  void onMeasurement(const Eigen::Quaterniond& q_world_barrel, TimePoint timestamp);

  // 更新最新规划出的 MPC 轨迹（将规划系角度按串口偏置换算为下位机跟踪目标）并刷新预测缓存。
  void updatePlan(
    const L4Planning::AimPlan& plan,
    double command_yaw_offset_rad,
    double command_pitch_offset_rad,
    TimePoint issued_at);

  // 更新已含串口偏置的直接控制命令（直瞄、保持或能量机关模式）并刷新预测缓存。
  void updateDirectCommand(
    const L1Sensor::SerialCommand& mcu_command,
    TimePoint issued_at);

  // 清空当前视觉控制参考，预测器自动切换为实测角速度衰减外推。
  void clearCommand();

  // 清空全部历史状态与缓存。
  void reset();

  // 查询 timestamp 时刻的预测云台姿态。仅在 timestamp >= 最新实测时刻且未超过最大外推窗口时有效。
  std::optional<PredictedGimbalPose> predictAt(TimePoint timestamp) const;

  std::optional<TimePoint> latestMeasurementTime() const;

private:
  struct CommandTrajectory {
    struct Point {
      TimePoint execute_time{};
      double yaw_rad{0.0};
      double pitch_up_rad{0.0};
      double yaw_rate_rad_s{0.0};
      double pitch_up_rate_rad_s{0.0};
    };

    TimePoint issued_at{};
    std::vector<Point> points;
    bool valid{false};
  };

  struct SolvedAxisTrajectory {
    std::size_t horizon{0};
    std::vector<double> angle;
    std::vector<double> velocity;
    std::vector<double> acceleration;
    bool valid{false};
  };

  void rebuildRolloutLocked();
  void sampleCommandAtLocked(
    TimePoint time_point,
    double& yaw_rad,
    double& pitch_up_rad,
    double& yaw_rate_rad_s,
    double& pitch_up_rate_rad_s) const;
  bool shouldTrackCommandAxisLocked(
    double error_rad,
    int non_responding_count) const noexcept;
  static void evaluateAxis(
    const SolvedAxisTrajectory& trajectory,
    double init_angle,
    double init_rate,
    double decay_tau_s,
    double dt_seconds,
    double& out_angle,
    double& out_rate) noexcept;

  GimbalPosePredictorConfig config_;
  mutable std::mutex mutex_;

  bool has_measurement_{false};
  TimePoint anchor_time_{};
  double meas_yaw_rad_{0.0};
  double meas_pitch_up_rad_{0.0};
  double meas_roll_rad_{0.0};
  double meas_yaw_rate_rad_s_{0.0};
  double meas_pitch_up_rate_rad_s_{0.0};
  double pitch_bias_rad_{0.0};
  int yaw_non_responding_count_{0};
  int pitch_non_responding_count_{0};

  CommandTrajectory command_;
  SolvedAxisTrajectory yaw_rollout_;
  SolvedAxisTrajectory pitch_rollout_;
  bool rollout_used_mpc_{false};
};

}  // namespace runtime
