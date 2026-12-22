#pragma once

#include "sensor/serial/robot_state.hpp"
#include "l2_estimation/target_state.hpp"
#include "l3_planning/types.hpp"

#include <Eigen/Geometry>

#include <array>
#include <cstddef>
#include <vector>

namespace L4Planning {

inline constexpr std::size_t kTinyMpcHorizon = 100;
inline constexpr std::size_t kTinyMpcControlIndex = 50;
inline constexpr std::size_t kTinyMpcFutureHorizon = 50;
inline constexpr double kTinyMpcStepSeconds = 0.01;

struct TinyMpcYawHistory {
  TimePoint observation_time{};
  TimePoint grid_time{};
  std::array<double, kTinyMpcHorizon> yaw{};
  bool valid{false};
};

struct TinyMpcAxisReference {
  std::array<double, kTinyMpcHorizon> angle{};
  std::array<double, kTinyMpcHorizon> angular_velocity{};
};

// 弹道角在真实板面上的局部模型：angles = center + jacobian * offset。
// 两轴共同投影到 u/v 矩形，不能把倾斜板外接成独立 yaw/pitch 矩形。
struct TinyMpcPlateRegion {
  Eigen::Vector2d center{Eigen::Vector2d::Zero()};
  Eigen::Matrix2d jacobian{Eigen::Matrix2d::Zero()};
  Eigen::Vector2d limits{Eigen::Vector2d::Zero()};
};

struct TinyMpcReference {
  std::array<int, kTinyMpcHorizon> armor_id{}; // 各采样点预计跟踪的实体板号
  std::array<InPlateAimPoint, kTinyMpcHorizon> in_plate_aim{};
  std::array<TimePoint, kTinyMpcHorizon> impact_time{};
  TinyMpcAxisReference yaw;
  TinyMpcAxisReference pitch;
  std::array<TinyMpcPlateRegion, kTinyMpcHorizon> regions{};
  std::array<bool, kTinyMpcHorizon> waiting{};
  bool optimize_in_plate{false};
  // yaw 以中心瞄准角为原点求解，输出时再加回并归一化。
  double yaw_origin{0.0};
  // 默认保持 100 点居中窗口与开环首端，兼容 Rune 等既有调用方。
  std::size_t horizon{kTinyMpcHorizon};
  std::size_t control_index{kTinyMpcControlIndex};
  // 当参考网格对齐到全局 10 ms 整刻（消除 135 fps 等非整数帧率下的换板网格拍频回勾）时，
  // 记录控制时刻相对 control_index 采样刻的子步偏移 [0, 0.01 s)，由 makeTinyMpcSamples 用精确 ZOH 运动学连续求值。
  double control_substep_seconds{0.0};
  bool use_initial_state{false};
  Eigen::Vector2d initial_yaw_state{Eigen::Vector2d::Zero()};
  Eigen::Vector2d initial_pitch_state{Eigen::Vector2d::Zero()};
  double initial_angle_weight{0.0};
  double initial_velocity_weight{0.0};
  bool valid{false};
};

struct TinyMpcAxisConfig {
  double angle_weight{0.0};
  double velocity_weight{0.0};
  double acceleration_weight{0.0};
  double min_acceleration{0.0};
  double max_acceleration{0.0};
  double rho{0.0};
  int max_iterations{0};
  double primal_tolerance{0.0};
  double dual_tolerance{0.0};
  std::size_t horizon{kTinyMpcHorizon};
  bool use_initial_state{false};
  Eigen::Vector2d initial_state{Eigen::Vector2d::Zero()};
  double initial_angle_weight{0.0};
  double initial_velocity_weight{0.0};
};

struct TinyMpcSolveInfo {
  int iteration_count{0};
  double primal_residual{0.0};
  double dual_residual{0.0};
  bool converged{false};
};

struct TinyMpcAxisSolution {
  std::array<double, kTinyMpcHorizon> angle{};
  std::array<double, kTinyMpcHorizon> angular_velocity{};
  std::array<double, kTinyMpcHorizon> acceleration{};
  TinyMpcSolveInfo info;
  bool valid{false};
};

struct TinyMpcSolution {
  TinyMpcAxisSolution yaw;
  TinyMpcAxisSolution pitch;
  std::array<Eigen::Vector2d, kTinyMpcHorizon> in_plate_offsets{};
  bool valid{false};
};

struct TinyMpcPlateWarmStart {
  std::array<Eigen::Vector2d, kTinyMpcHorizon> z{};
  std::array<Eigen::Vector2d, kTinyMpcHorizon> angle_dual{};
  std::array<Eigen::Vector2d, kTinyMpcHorizon> slack{};
  std::array<Eigen::Vector2d, kTinyMpcHorizon> control_dual{};
  Eigen::Vector2d rho_angle{Eigen::Vector2d::Ones()};
  double rho_control{1.0};
  std::size_t horizon{kTinyMpcHorizon};
  bool valid{false};
};

// 在板内矩形上作带权角度距离投影，保留 yaw/pitch 耦合。
[[nodiscard]] Eigen::Vector2d projectTinyMpcPlate(
  const TinyMpcPlateRegion& region,
  const Eigen::Vector2d& angles,
  const Eigen::Vector2d& weights);

[[nodiscard]] TinyMpcSolution solveTinyMpcPlateRegion(
  const TinyMpcReference& reference, const PlannerConfig& config,
  TinyMpcPlateWarmStart* warm_start = nullptr);

// 使用固定板内偏移重新迭代命中时刻并线性化；不修改跨帧选板/瞄点状态。
[[nodiscard]] bool refineTinyMpcPlateReference(
  TinyMpcReference& reference, const TinyMpcSolution& solution,
  const AimPlan& direct_plan, const L3Estimation::TargetState& target,
  const L1Sensor::RobotState& robot_state,
  const Eigen::Isometry3d& T_barrel_world, const PlannerConfig& config);

struct PlannerContext;

// 生成以 direct_plan.fire_time 为中心的 100 点发射参考；每点独立迭代命中。
// 未来离开固定选板窗口时预测接替板，由 MPC 平滑跨越板间间隙。
[[nodiscard]] TinyMpcReference buildTinyMpcReference(
  const AimPlan& direct_plan,
  const L3Estimation::TargetState& target,
  const L1Sensor::RobotState& robot_state,
  const Eigen::Isometry3d& T_barrel_world,
  const PlannerConfig& config,
  const PlannerContext* source_context = nullptr,
  TinyMpcYawHistory* history = nullptr);

// 求解单轴有限时域二次规划。返回轨迹始终同时满足离散动力学和
// 加速度边界；valid 还要求 ADMM 达到配置残差阈值。
[[nodiscard]] TinyMpcAxisSolution solveTinyMpcAxis(
  const TinyMpcAxisReference& reference,
  const TinyMpcAxisConfig& config);

[[nodiscard]] TinyMpcSolution solveTinyMpc(
  const TinyMpcReference& reference,
  const PlannerConfig& config,
  TinyMpcPlateWarmStart* warm_start = nullptr);

// 将第 50 点及其后的求解结果转换为按执行时间排序的 AimSample。
[[nodiscard]] std::vector<AimSample> makeTinyMpcSamples(
  const TinyMpcReference& reference,
  const TinyMpcSolution& solution,
  TimePoint first_execute_time);

// 在直瞄结果之上运行完整的参考生成、优化和协议输出。任一步失败时
// 原样返回 direct_plan（using_MPC=false、samples 为空）。
[[nodiscard]] AimPlan applyTinyMpc(
  const AimPlan& direct_plan,
  const L3Estimation::TargetState& target,
  const L1Sensor::RobotState& robot_state,
  const Eigen::Isometry3d& T_barrel_world,
  const PlannerConfig& config,
  const PlannerContext* source_context = nullptr,
  TinyMpcYawHistory* history = nullptr);

}  // namespace L4Planning
