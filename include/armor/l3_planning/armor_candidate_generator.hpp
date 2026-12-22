#pragma once

#include "l3_planning/state.hpp"

#include <optional>
#include <vector>

namespace L1Sensor {
struct RobotState;
}

namespace L3Estimation {
struct TargetState;
}

namespace L4Planning {

struct PlannerContext;

// 为目标的每块装甲板独立执行命中时刻固定点迭代、弹道求解和质量评分。
// nullopt 表示连发射时刻的整车预测都无效，调用方应保持本周期规划失败。
// initial_candidate 仅提供同目标/同实体板的飞行时间和 pitch 初值；失败重试冷启动。
[[nodiscard]] std::optional<std::vector<ArmorCandidate>>
generateArmorCandidates(
  const L3Estimation::TargetState& target_state,
  const L1Sensor::RobotState& robot_state,
  const PlannerContext& context,
  TimePoint fire_time,
  const InPlateAimState& aim_state = {},
  std::optional<int> only_armor_id = std::nullopt,
  std::optional<Eigen::Vector2d> fixed_aim_offset = std::nullopt,
  const ArmorCandidate* initial_candidate = nullptr);

struct CenterAimCandidate {
  ArmorCandidate candidate;
  Eigen::Vector3d vehicle_center_world{Eigen::Vector3d::Zero()};
  double yaw_rate{0.0};
  double pitch_rate{0.0};
};

// 重装锁心等板规划：无论目标转速多少，始终以预测车辆中心正前缘（结合即将撞线装甲板的
// 旋转半径与奇偶高度差）为瞄准点执行飞行时间固定点迭代；仅当预测命中时刻有装甲板落入
// 中心撞线窗口时置位 within_firing_window。
[[nodiscard]] std::optional<CenterAimCandidate>
generateCenterAimCandidate(
  const L3Estimation::TargetState& target_state,
  const L1Sensor::RobotState& robot_state,
  const PlannerContext& context,
  TimePoint fire_time,
  const ArmorCandidate* initial_candidate = nullptr,
  double wait_phase_rad = 0.0);

}  // namespace L4Planning
