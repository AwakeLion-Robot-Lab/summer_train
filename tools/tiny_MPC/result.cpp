#include "l3_planning/tiny_mpc.hpp"
#include "l3_planning/armor_candidate_generator.hpp"
#include "l3_planning/in_plate_aim.hpp"
#include "l3_planning/planner.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace L4Planning {
namespace {

TimePoint addSeconds(TimePoint time, double seconds)
{
  return time + std::chrono::duration_cast<TimePoint::duration>(std::chrono::duration<double>(seconds));
}

[[nodiscard]] bool withinFiringWindow(
  const ArmorPose& armor,
  const L3Estimation::TargetState& target,
  TimePoint impact_time,
  const PlannerConfig& config) noexcept
{
  constexpr double kPi = 3.14159265358979323846;
  constexpr int kOutpostRobotId = 6;
  const auto normalize = [](double angle) noexcept {
    angle = std::remainder(angle, 2.0 * kPi);
    return angle <= -kPi ? angle + 2.0 * kPi : angle;
  };
  const double prediction_dt = std::chrono::duration<double>(
    impact_time - target.timestamp).count();
  const Eigen::Vector3d predicted_center =
    target.center + target.velocity * prediction_dt;
  const double center_yaw = std::atan2(predicted_center.y(), predicted_center.x());
  const double delta_angle = normalize(armor.yaw_world - center_yaw);
  const double enter_angle = (target.robot_id == kOutpostRobotId
    ? config.outpost_enter_angle : config.normal_enter_angle) * kPi / 180.0;
  const double leave_angle = (target.robot_id == kOutpostRobotId
    ? config.outpost_leave_angle : config.normal_leave_angle) * kPi / 180.0;
  const double horiz_sq =
    predicted_center.x() * predicted_center.x()
    + predicted_center.y() * predicted_center.y();
  const double center_bearing_rate = horiz_sq > 1e-12
    ? (predicted_center.x() * target.velocity.y()
       - predicted_center.y() * target.velocity.x()) / horiz_sq
    : 0.0;
  const double relative_yaw_rate = target.yaw_rate - center_bearing_rate;
  if (std::abs(relative_yaw_rate) > config.rotation_rate_dead_zone) {
    const double direction = relative_yaw_rate > 0.0 ? 1.0 : -1.0;
    const double phase_angle = normalize(direction * delta_angle);
    return phase_angle >= -enter_angle && phase_angle <= leave_angle;
  }
  return std::abs(delta_angle) <= enter_angle;
}

// 求当前 MPC 指令的真实弹道与运动板面的交点，不能仅用线性化角度盒判断。
bool resolveCommandHit(AimPlan& plan, const L3Estimation::TargetState& target,
  const L1Sensor::RobotState& robot, const Eigen::Isometry3d& transform,
  const PlannerConfig& config)
{
  BallisticModel model;
  model.bullet_speed = robot.bullet_speed;
  model.gravity = config.gravity;
  model.enable_air_resistance = config.enable_air_resistance;
  model.linear_drag_coefficient = config.linear_drag_coefficient;
  model.quadratic_drag_coefficient = config.quadratic_drag_coefficient;
  model.muzzle_offset_barrel = config.muzzle_offset_barrel;
  const double effective_k = config.enable_air_resistance
    ? (plan.drag_coefficient > 1e-12 ? plan.drag_coefficient : -1.0)
    : 0.0;
  const BallisticSolver solver;
  const auto evaluate = [&](double time, PredictionResult& prediction,
                            ArmorPose& armor, Eigen::Vector3d& relative) {
    prediction = Predictor{}.predict({target, addSeconds(plan.fire_time, time), plan.armor_id});
    if (!prediction.valid) return false;
    const auto found = std::find_if(prediction.armor_candidates.begin(), prediction.armor_candidates.end(),
      [&](const ArmorPose& p) { return p.armor_id == plan.armor_id && p.valid; });
    if (found == prediction.armor_candidates.end()) return false;
    armor = *found;
    const auto bullet = solver.evaluateTrajectory(model, plan.yaw, plan.pitch, time, effective_k);
    if (!bullet.valid) return false;
    relative = bullet.position_barrel - transform.translation() - armor.position_world;
    return relative.allFinite();
  };
  double time = plan.fly_time;
  PredictionResult prediction;
  ArmorPose armor;
  Eigen::Vector3d relative;
  bool converged = false;
  for (int i = 0; i < 20; ++i) {
    if (!evaluate(time, prediction, armor, relative)) return false;
    const double distance = armor.rotation_world.col(0).dot(relative);
    if (std::abs(distance) < 1e-7) { converged = true; break; }
    PredictionResult next_prediction;
    ArmorPose next_armor;
    Eigen::Vector3d next_relative;
    if (!evaluate(time + 1e-4, next_prediction, next_armor, next_relative)) return false;
    const double derivative = (next_armor.rotation_world.col(0).dot(next_relative) - distance) / 1e-4;
    if (!std::isfinite(derivative) || derivative <= 1e-3) return false;
    time -= std::clamp(distance / derivative, -0.03, 0.03);
    if (time <= 0.0 || time > 2.0 * plan.fly_time + 0.1) return false;
  }
  if (!converged) return false;
  // 只允许从可见面进入，拒绝背面交点。
  PredictionResult after_prediction;
  ArmorPose after_armor;
  Eigen::Vector3d after_relative;
  if (!evaluate(time + 1e-4, after_prediction, after_armor, after_relative)
      || (after_armor.rotation_world.col(0).dot(after_relative)
        - armor.rotation_world.col(0).dot(relative)) / 1e-4 <= 1e-3) return false;
  auto aim = queryInPlateAim(prediction, armor, plan.aim_query_state, plan.fire_time,
    robot.rpy.yaw, config.in_plate_aim, -transform.translation());
  if (!aim.valid) return false;
  // 开火可行性以有效受击面 (hit_half_width/height) 为界，不把用于限制瞄点主动移动的
  // edge_margin 和 2*sigma 二次叠加到禁火门限上（否则高速旋转时 limits=0 会永久禁火）。
  const Eigen::Vector2d hit_offset = armor.rotation_world.rightCols<2>().transpose() * relative;
  const Eigen::Vector2d hit_bounds{plan.hit_half_width, plan.hit_half_height};
  if (!hit_offset.allFinite() || !hit_bounds.allFinite()
      || (hit_bounds.array() <= 0.0).any()
      || (hit_offset.array().abs() > hit_bounds.array() + 1e-7).any()) {
    return false;
  }
  // plan.in_plate_aim.offset 保留真实非线性命中偏移，供 L5 非对称容差与遥测使用；
  // 跨帧状态提交到 aim_state_ 时由 Planner 按 aim.limits 夹紧。
  aim.offset = hit_offset;
  aim.position_world = armor.position_world + armor.rotation_world.rightCols<2>() * hit_offset;
  const double dt = std::chrono::duration<double>(plan.fire_time - plan.aim_query_state.timestamp).count();
  if (plan.aim_query_state.armor_id == plan.armor_id && dt > 1e-6)
    aim.velocity = (aim.offset - plan.aim_query_state.offset) / dt;
  plan.in_plate_aim = aim;
  plan.aim_point_world = aim.position_world;
  plan.aim_point_barrel = aim.position_world + transform.translation();
  plan.armor_center_world = armor.position_world;
  plan.armor_center_barrel = armor.position_world + transform.translation();
  plan.armor_rotation_world = armor.rotation_world;
  plan.fly_time = time;
  plan.impact_time = addSeconds(plan.fire_time, time);
  // 直接基于已收敛的真实命中时刻与板姿重算窗口，避免重复做整轮弹道迭代。
  plan.within_firing_window = withinFiringWindow(armor, target, plan.impact_time, config);
  return true;
}

}  // namespace

AimPlan applyTinyMpc(
  const AimPlan& direct_plan,
  const L3Estimation::TargetState& target,
  const L1Sensor::RobotState& robot_state,
  const Eigen::Isometry3d& T_barrel_world,
  const PlannerConfig& config,
  const PlannerContext* source_context,
  TinyMpcYawHistory* history)
{
  AimPlan result = direct_plan;
  result.using_MPC = false;
  result.samples.clear();
  if (!config.enable_mpc || !direct_plan.valid) {
    return result;
  }

  TinyMpcReference reference = buildTinyMpcReference(
    direct_plan, target, robot_state, T_barrel_world, config, source_context, history);
  if (!reference.valid
      || reference.horizon < 2
      || reference.horizon > kTinyMpcHorizon
      || reference.control_index >= reference.horizon) {
    return result;
  }
  TinyMpcPlateWarmStart warm_start;
  TinyMpcSolution solution = solveTinyMpc(reference, config, &warm_start);
  if (reference.optimize_in_plate) {
    // 若全部采样点的板内偏移均为零，初始参考本身即在精确展开点上，无需重复重线性化。
    bool converged = false;
    if (solution.valid) {
      double max_offset = 0.0;
      for (std::size_t k = 0; k < reference.horizon; ++k) {
        max_offset = std::max(max_offset, solution.in_plate_offsets[k].lpNorm<Eigen::Infinity>());
      }
      if (max_offset <= 1e-9) {
        converged = true;
      }
    }
    // 重新迭代偏移后的飞行时间和预测板姿态，检查局部模型是否收敛；外轮复用 ADMM 热启动。
    for (int iteration = 0; !converged && solution.valid && iteration < 3; ++iteration) {
      const auto previous_regions = reference.regions;
      if (!refineTinyMpcPlateReference(reference, solution, direct_plan, target,
          robot_state, T_barrel_world, config)) return result;
      double angle_error = 0.0, offset_error = 0.0;
      for (std::size_t k = 0; k < reference.horizon; ++k) {
        const Eigen::Vector2d linear = previous_regions[k].center
          + previous_regions[k].jacobian * solution.in_plate_offsets[k];
        const Eigen::Vector2d exact{reference.yaw.angle[k], reference.pitch.angle[k]};
        angle_error = std::max(angle_error, (exact - linear).norm());
        offset_error = std::max(offset_error,
          (reference.in_plate_aim[k].offset - solution.in_plate_offsets[k]).norm());
      }
      // 0.1 mrad 模型误差远小于常用几何角度容差；当前执行点仍须通过真实交点检查。
      if (angle_error <= 1e-4 && offset_error <= 1e-5) { converged = true; break; }
      solution = solveTinyMpc(reference, config, &warm_start);
    }
    if (!converged) return result;
  }
  std::vector<AimSample> samples = makeTinyMpcSamples(
    reference, solution, direct_plan.generated_at);
  if (samples.empty()) {
    return result;
  }

  result.samples = std::move(samples);
  result.using_MPC = true;
  const AimSample& current = result.samples.front();
  result.yaw = current.yaw;
  result.pitch = current.pitch;
  result.yaw_rate = current.yaw_rate;
  result.pitch_rate = current.pitch_rate;
  result.yaw_acceleration = current.yaw_acceleration;
  result.pitch_acceleration = current.pitch_acceleration;
  if (reference.optimize_in_plate) {
    // 先保留经过固定点迭代的板内参考；实际指令在板间过渡时仍能输出运动。
    const std::size_t k = reference.control_index;
    result.in_plate_aim = reference.in_plate_aim[k];
    result.aim_point_world = result.in_plate_aim.position_world;
    result.aim_point_barrel = result.aim_point_world + T_barrel_world.translation();
    result.impact_time = reference.impact_time[k];
    result.fly_time = std::chrono::duration<double>(result.impact_time - result.fire_time).count();
    const auto prediction = Predictor{}.predict({target, result.impact_time, result.armor_id});
    if (!prediction.valid) return direct_plan;
    const auto armor = std::find_if(prediction.armor_candidates.begin(), prediction.armor_candidates.end(),
      [&](const ArmorPose& p) { return p.armor_id == result.armor_id && p.valid; });
    if (armor == prediction.armor_candidates.end()) return direct_plan;
    result.armor_center_world = armor->position_world;
    result.armor_center_barrel = armor->position_world + T_barrel_world.translation();
    result.armor_rotation_world = armor->rotation_world;
    result.mpc_aim_feasible = resolveCommandHit(result, target, robot_state, T_barrel_world, config);
    // 停转后允许提前跟随可见板，窗口恢复前仍须保留本帧的禁火判定。
    if (source_context && source_context->hold_armor && !direct_plan.within_firing_window) {
      result.within_firing_window = false;
    }
    result.fire_permitted = result.tracked_ready && result.within_firing_window && result.mpc_aim_feasible;
  }
  return result;
}

}  // namespace L4Planning
