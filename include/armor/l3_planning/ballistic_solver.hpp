#pragma once

#include <Eigen/Core>
#include <optional>

namespace L4Planning {

// 弹道物理模型参数，供求解器、非线性交点校验与落点诊断统一共享。
struct BallisticModel {
  double bullet_speed{0.0};  // 弹丸出膛速度，m/s
  double gravity{9.80665};   // 重力加速度绝对值，m/s^2
  // false：真空弹道；true：空气阻力弹道。
  bool enable_air_resistance{false};
  // 固定线性阻力系数 k，单位 s^-1（quadratic_drag_coefficient <= 0 时使用）。
  double linear_drag_coefficient{0.0};
  // 速度无关的二次气动阻力常数 c_q = 0.5*rho*Cd*A/m，单位 m^-1（17mm≈0.0204，42mm≈0.0097）。
  // > 0 且启用空气阻力时，按出膛速度与斜距自动换算速度自适应等效阻尼 k_eff。
  double quadratic_drag_coefficient{0.0};
  // 枪口出膛点相对云台旋转中心的偏置 [L_x 前伸, d_y 左偏, d_z 上偏]，单位 m。
  Eigen::Vector3d muzzle_offset_barrel{Eigen::Vector3d::Zero()};
};

// 前向弹道在指定飞行时刻的状态。
struct BallisticState {
  Eigen::Vector3d position_barrel{Eigen::Vector3d::Zero()};
  Eigen::Vector3d velocity_barrel{Eigen::Vector3d::Zero()};
  bool valid{false};
};

// 单次弹道求解输入。坐标单位为 m，速度为 m/s，重力为 m/s^2。
struct BallisticRequest {
  // 目标相对云台/枪口坐标系原点（转轴中心）的位置；要求 z 轴与重力反方向一致。
  Eigen::Vector3d target_position_barrel{Eigen::Vector3d::Zero()};
  double bullet_speed{0.0};  // 弹丸出膛速度
  double gravity{9.80665};   // 重力加速度绝对值
  // false：真空弹道；true：空气阻力弹道。
  bool enable_air_resistance{false};
  // 线性阻力系数 k，单位 s^-1；quadratic_drag_coefficient <= 0 且启用空气阻力时必须大于 0。
  double linear_drag_coefficient{0.0};
  // 二次阻力常数 c_q，单位 m^-1；> 0 时优先按速度自适应等效阻尼求解。
  double quadratic_drag_coefficient{0.0};
  // 枪口相对云台旋转中心偏置 [L_x, d_y, d_z]，单位 m；全零时退化为无视差模型。
  Eigen::Vector3d muzzle_offset_barrel{Eigen::Vector3d::Zero()};
  // 仅用作低弹道迭代初值；非有限/越界初值被忽略，不改变求根区间和精度要求。
  std::optional<double> initial_pitch;
};

// 一次弹道求解结果；valid=false 时其余数值不可用于控制。
struct BallisticSolution {
  double pitch{0.0};       // 优先低弹道，失败时回退到高弹道，rad
  double yaw{0.0};         // 水平方位角，rad
  double fly_time{0.0};    // 从出膛到命中的时间，s
  double effective_drag_coefficient{0.0}; // 本次求解实际采用的等效阻尼 k_eff，s^-1
  bool valid{false};       // 输入合法、目标可达且数值求解成功
  bool used_air_resistance{false}; // 本次有效解是否启用了空气阻力
  bool used_fallback{false}; // 快速阻力求解未通过时使用原峰值搜索/二分
};

struct BallisticJacobian {
  // 行为 yaw/pitch，列为枪口平行坐标中的 x/y/z，单位 rad/m。
  Eigen::Matrix<double, 2, 3> angles_position{Eigen::Matrix<double, 2, 3>::Zero()};
  bool valid{false}; // 接近弹道相切点时导数病态，调用方应回退或拒绝局部模型。
};

// 真空/空气阻力（支持线性与速度自适应二次阻力）弹道求解器。均优先低弹道，失败时尝试高弹道。
class BallisticSolver {
public:
  // 计算给定弹道参数与斜距下的等效阻尼系数 k_eff（关闭空气阻力返回 0）。
  [[nodiscard]] static double effectiveDragCoefficient(
    bool enable_air_resistance,
    double linear_drag_coefficient,
    double quadratic_drag_coefficient,
    double bullet_speed,
    double slant_distance) noexcept;

  // 根据请求选择弹道模型，同时计算 yaw、pitch 和 fly_time。
  [[nodiscard]] BallisticSolution solve(const BallisticRequest& request) const;

  // 统一前向弹道评估：返回给定发射角 (yaw, pitch) 在 fly_time 处的位置与速度。
  // effective_drag_coefficient >= 0 时直接使用该阻尼值（保证与对应 solve 结果完全一致）。
  [[nodiscard]] BallisticState evaluateTrajectory(
    const BallisticModel& model,
    double yaw,
    double pitch,
    double fly_time,
    double effective_drag_coefficient = -1.0) const noexcept;

  // solution 必须是同一 request 的有效解；固定弹速和模型，隐式求导，不重求弹道。
  [[nodiscard]] BallisticJacobian positionJacobian(
    const BallisticRequest& request, const BallisticSolution& solution) const;
};

}  // namespace L4Planning
