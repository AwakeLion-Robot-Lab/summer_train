#include "l3_planning/tiny_mpc.hpp"

#include "l3_planning/predictor.hpp"
#include "l3_planning/armor_candidate_generator.hpp"
#include "l3_planning/planner.hpp"
#include "l3_planning/in_plate_aim.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace L4Planning {

namespace {

constexpr double kPi = 3.14159265358979323846;

[[nodiscard]] double normalizeAngle(double angle) noexcept
{
  angle = std::remainder(angle, 2.0 * kPi);
  return angle <= -kPi ? angle + 2.0 * kPi : angle;
}

[[nodiscard]] TimePoint addSeconds(TimePoint time, double seconds)
{
  return time + std::chrono::duration_cast<TimePoint::duration>(
                  std::chrono::duration<double>(seconds));
}

// Predictor 的绝对时刻入口只允许外推。居中窗口前部可能早于 L3 状态，
// 因此先用相同匀速模型回推到采样时刻，再在该时刻展开三块或四块装甲板。
[[nodiscard]] PredictionResult predictAt(
  const Predictor& predictor,
  const L3Estimation::TargetState& target,
  TimePoint sample_time)
{
  if (sample_time >= target.timestamp) {
    return predictor.predict({target, sample_time});
  }

  const double dt = std::chrono::duration<double>(
    sample_time - target.timestamp).count();
  L3Estimation::TargetState rewound = predictor.predict(target, dt);
  rewound.timestamp = sample_time;
  return predictor.predict({rewound, sample_time});
}

bool setPlateRegion(TinyMpcReference& reference, std::size_t index,
  const ArmorCandidate& candidate, const L1Sensor::RobotState& robot,
  const Eigen::Isometry3d& transform, const PlannerConfig& config)
{
  reference.in_plate_aim[index] = candidate.aim;
  reference.impact_time[index] = candidate.impact_time;
  reference.yaw.angle[index] = normalizeAngle(candidate.ballistic.yaw - reference.yaw_origin);
  reference.pitch.angle[index] = candidate.ballistic.pitch;
  auto& region = reference.regions[index];
  // 为局部线性化及软跟踪残差保留 10% 内缩；最终用完整安全区验证真实交点。
  region.limits = 0.9 * candidate.aim.limits;
  BallisticRequest request;
  request.bullet_speed = robot.bullet_speed;
  request.gravity = config.gravity;
  request.enable_air_resistance = config.enable_air_resistance;
  request.linear_drag_coefficient = config.linear_drag_coefficient;
  request.quadratic_drag_coefficient = config.quadratic_drag_coefficient;
  request.muzzle_offset_barrel = config.muzzle_offset_barrel;
  request.target_position_barrel = candidate.aim.position_world + transform.translation();
  const auto derivative = BallisticSolver{}.positionJacobian(request, candidate.ballistic);
  if (derivative.valid) {
    region.jacobian = derivative.angles_position * candidate.armor.rotation_world.rightCols<2>();
  } else {
    // 接近弹道相切点时保留旧数值路径；若扰动后不可达则放弃本次 MPC 局部模型。
    for (int axis = 0; axis < 2; ++axis) {
      constexpr double step = 0.001;
      const Eigen::Vector3d displacement = step * candidate.armor.rotation_world.col(axis + 1);
      request.target_position_barrel = candidate.aim.position_world + transform.translation() + displacement;
      const auto plus = BallisticSolver{}.solve(request);
      request.target_position_barrel -= 2.0 * displacement;
      const auto minus = BallisticSolver{}.solve(request);
      if (!plus.valid || !minus.valid) return false;
      region.jacobian.col(axis) = Eigen::Vector2d{
        normalizeAngle(plus.yaw - minus.yaw), plus.pitch - minus.pitch} / (2.0 * step);
    }
  }
  region.center = Eigen::Vector2d{reference.yaw.angle[index], reference.pitch.angle[index]}
    - region.jacobian * candidate.aim.offset;
  return region.center.allFinite() && region.jacobian.allFinite();
}

void differentiateAxis(
  const std::array<double, kTinyMpcHorizon>& angle,
  std::array<double, kTinyMpcHorizon>& velocity,
  std::size_t horizon,
  bool yaw) noexcept
{
  if (horizon < 2) return;
  const auto delta = [yaw](double right, double left) noexcept {
    return yaw ? normalizeAngle(right - left) : right - left;
  };
  velocity[0] = delta(angle[1], angle[0]) / kTinyMpcStepSeconds;
  for (std::size_t index = 1; index + 1 < horizon; ++index) {
    velocity[index] = delta(angle[index + 1], angle[index - 1])
                      / (2.0 * kTinyMpcStepSeconds);
  }
  velocity[horizon - 1] =
    delta(angle[horizon - 1], angle[horizon - 2]) / kTinyMpcStepSeconds;
}

}  // namespace

TinyMpcReference buildTinyMpcReference(
  const AimPlan& direct_plan,
  const L3Estimation::TargetState& target,
  const L1Sensor::RobotState& robot_state,
  const Eigen::Isometry3d& T_barrel_world,
  const PlannerConfig& config)
{
  TinyMpcReference reference;
  if (!direct_plan.valid || direct_plan.armor_id < 0
      || !std::isfinite(direct_plan.yaw)
      || !std::isfinite(robot_state.bullet_speed)
      || robot_state.bullet_speed <= 0.0
      || !T_barrel_world.translation().allFinite()) {
    return reference;
  }

  Predictor predictor;
  PlannerContext context;
  context.config = config;
  context.T_barrel_world = T_barrel_world;
  reference.yaw_origin = direct_plan.yaw;
  reference.optimize_in_plate = config.in_plate_aim.enable
    && config.in_plate_aim.mode == InPlateAimMode::Mpc;
  const bool closed_loop = config.mpc_closed_loop;
  reference.horizon = closed_loop ? kTinyMpcFutureHorizon : kTinyMpcHorizon;
  reference.control_index = closed_loop ? 0 : kTinyMpcControlIndex;
  reference.use_initial_state = closed_loop;
  reference.initial_angle_weight = closed_loop ? config.mpc_initial_angle_weight : 0.0;
  reference.initial_velocity_weight = closed_loop ? config.mpc_initial_velocity_weight : 0.0;

  const TimePoint base_fire_time = direct_plan.armor_geometry_valid
    ? direct_plan.fire_time : addSeconds(direct_plan.impact_time, -direct_plan.fly_time);
  std::array<double, kTinyMpcHorizon> raw_yaw{};

  const auto sampleStep = [&](
      std::size_t index,
      int& reference_armor_id,
      InPlateAimState& rollout_state,
      std::optional<ArmorCandidate>& previous_candidate,
      int switch_step_sign) -> bool {
    const double offset =
      (static_cast<double>(index) - static_cast<double>(reference.control_index))
      * kTinyMpcStepSeconds;
    const TimePoint sample_fire_time = addSeconds(base_fire_time, offset);
    auto sample_target = target;
    if (sample_fire_time < target.timestamp) {
      const auto rewound = predictAt(predictor, target, sample_fire_time);
      if (!rewound.valid) return false;
      sample_target = rewound.predicted_vehicle;
    }
    const bool is_future = index > reference.control_index;
    const InPlateAimState& query_state = is_future
      ? rollout_state : direct_plan.aim_query_state;
    auto sample_robot = robot_state;
    if (is_future) {
      sample_robot.rpy.yaw = normalizeAngle(robot_state.rpy.yaw
        + direct_plan.aim_query_state.gun_yaw_rate * offset);
      sample_robot.rpy.pitch = robot_state.rpy.pitch
        - direct_plan.aim_query_state.gun_pitch_rate * offset;
    }
    auto candidates = generateArmorCandidates(
      sample_target, sample_robot, context, sample_fire_time,
      query_state, reference_armor_id, std::nullopt,
      reference.optimize_in_plate && previous_candidate && index != reference.control_index
        ? &*previous_candidate : nullptr);
    if (!candidates || candidates->empty()) return false;
    ArmorCandidate selected = candidates->front();
    const bool rotating = selected.aim.direction != 0;
    const bool leaving_window = !selected.within_selection_window
      && (!rotating || (switch_step_sign > 0 ? selected.phase_angle > 0.0 : selected.phase_angle < 0.0));
    if (switch_step_sign != 0 && (!selected.valid || leaving_window)) {
      // 按时间推进方向预测接替板（未来取后继，居中模式历史段取前驱），绝不更新 Planner 状态。
      candidates = generateArmorCandidates(sample_target, sample_robot, context,
        sample_fire_time, query_state, std::nullopt, std::nullopt,
        reference.optimize_in_plate ? &selected : nullptr);
      if (!candidates) return false;
      const ArmorCandidate* next = nullptr;
      if (rotating) {
        const int next_id = nextArmorInRotation(
          reference_armor_id, target.armor_count, switch_step_sign * selected.aim.direction);
        const auto cyclic_next = std::find_if(candidates->begin(), candidates->end(),
          [next_id](const ArmorCandidate& candidate) {
            return candidate.armor.armor_id == next_id && candidate.valid;
          });
        // 窗口间可能存在空隙，参考可提前转向接替板；实际落点检查负责禁火。
        if (cyclic_next != candidates->end()) next = &*cyclic_next;
      }
      const bool cyclic_next_found = next != nullptr;
      for (const auto& candidate : *candidates) {
        if (!cyclic_next_found && candidate.valid && candidate.within_selection_window
            && (!next || candidate.score.quality > next->score.quality)) {
          next = &candidate;
        }
      }
      if (next) {
        selected = *next;
        reference_armor_id = selected.armor.armor_id;
      }
    }
    if (!selected.valid) return false;
    previous_candidate = selected;
    const auto& ballistic = selected.ballistic;

    reference.armor_id[index] = selected.armor.armor_id;
    reference.in_plate_aim[index] = selected.aim;
    reference.impact_time[index] = selected.impact_time;
    if (reference.optimize_in_plate
        && !setPlateRegion(reference, index, selected, robot_state, T_barrel_world, config)) {
      return false;
    }
    if (index >= reference.control_index) {
      // 仅提交到本次参考的局部副本，每个未来采样推进一次，候选/弹道迭代只读。
      rollout_state.robot_id = target.robot_id;
      rollout_state.armor_id = selected.armor.armor_id;
      rollout_state.timestamp = sample_fire_time;
      rollout_state.offset = selected.aim.offset;
      rollout_state.velocity = selected.aim.velocity;
      rollout_state.position_world = selected.aim.position_world;
      rollout_state.direction = selected.aim.direction;
    }
    raw_yaw[index] = ballistic.yaw;
    reference.pitch.angle[index] = ballistic.pitch;
    return true;
  };

  // 先从控制点正向生成未来段；居中模式下再从控制点反向生成历史段，避免早期帧锁在车背面。
  int forward_armor_id = direct_plan.armor_id;
  InPlateAimState forward_rollout = direct_plan.aim_query_state;
  std::optional<ArmorCandidate> forward_previous;
  std::optional<ArmorCandidate> center_candidate;
  for (std::size_t index = reference.control_index; index < reference.horizon; ++index) {
    const int switch_sign = index > reference.control_index ? 1 : 0;
    if (!sampleStep(index, forward_armor_id, forward_rollout, forward_previous, switch_sign)) {
      return TinyMpcReference{};
    }
    if (index == reference.control_index) {
      center_candidate = forward_previous;
    }
  }
  if (reference.control_index > 0) {
    int backward_armor_id = direct_plan.armor_id;
    InPlateAimState backward_rollout = direct_plan.aim_query_state;
    std::optional<ArmorCandidate> backward_previous = center_candidate;
    for (std::size_t index = reference.control_index; index-- > 0;) {
      if (!sampleStep(index, backward_armor_id, backward_rollout, backward_previous, -1)) {
        return TinyMpcReference{};
      }
    }
  }

  reference.yaw_origin = direct_plan.yaw;
  for (std::size_t index = 0; index < reference.horizon; ++index) {
    reference.yaw.angle[index] = normalizeAngle(
      raw_yaw[index] - reference.yaw_origin);
  }
  differentiateAxis(reference.yaw.angle, reference.yaw.angular_velocity, reference.horizon, true);
  differentiateAxis(reference.pitch.angle, reference.pitch.angular_velocity, reference.horizon, false);

  if (closed_loop) {
    // 软锚定到当前实测云台角及平滑角速度，并将锚点夹紧在参考首端附近，
    // 保证板内顺着云台方向选近缘，大偏差切板或静态回放时不被拖出板面。
    constexpr double kMaxInitialAngleErrorRad = 0.10;
    const double yaw_anchor = std::isfinite(robot_state.rpy.yaw)
      ? std::clamp(normalizeAngle(robot_state.rpy.yaw - reference.yaw_origin),
                   -kMaxInitialAngleErrorRad, kMaxInitialAngleErrorRad)
      : reference.yaw.angle[0];
    const double pitch_anchor = std::isfinite(robot_state.rpy.pitch)
      ? reference.pitch.angle[0] + std::clamp(
          (-robot_state.rpy.pitch) - reference.pitch.angle[0],
          -kMaxInitialAngleErrorRad, kMaxInitialAngleErrorRad)
      : reference.pitch.angle[0];
    const double yaw_rate_anchor = std::isfinite(direct_plan.aim_query_state.gun_yaw_rate)
      ? direct_plan.aim_query_state.gun_yaw_rate : reference.yaw.angular_velocity[0];
    const double pitch_rate_anchor = std::isfinite(direct_plan.aim_query_state.gun_pitch_rate)
      ? direct_plan.aim_query_state.gun_pitch_rate : reference.pitch.angular_velocity[0];
    reference.initial_yaw_state = {yaw_anchor, yaw_rate_anchor};
    reference.initial_pitch_state = {pitch_anchor, pitch_rate_anchor};
  }

  reference.valid = true;
  return reference;
}

bool refineTinyMpcPlateReference(
  TinyMpcReference& reference, const TinyMpcSolution& solution,
  const AimPlan& direct_plan, const L3Estimation::TargetState& target,
  const L1Sensor::RobotState& robot_state,
  const Eigen::Isometry3d& T_barrel_world, const PlannerConfig& config)
{
  if (!reference.valid || !reference.optimize_in_plate || !solution.valid
      || reference.horizon < 2 || reference.horizon > kTinyMpcHorizon
      || reference.control_index >= reference.horizon) return false;
  PlannerContext context;
  context.config = config;
  context.T_barrel_world = T_barrel_world;
  const TimePoint base_fire_time = direct_plan.armor_geometry_valid
    ? direct_plan.fire_time : addSeconds(direct_plan.impact_time, -direct_plan.fly_time);
  for (std::size_t k = 0; k < reference.horizon; ++k) {
    const TimePoint fire_time = addSeconds(base_fire_time,
      (static_cast<double>(k) - static_cast<double>(reference.control_index))
        * kTinyMpcStepSeconds);
    auto sample_target = target;
    if (fire_time < target.timestamp) {
      const auto rewound = predictAt(Predictor{}, target, fire_time);
      if (!rewound.valid) return false;
      sample_target = rewound.predicted_vehicle;
    }
    ArmorCandidate seed;
    seed.armor.robot_id = target.robot_id;
    seed.armor.armor_id = reference.armor_id[k];
    seed.ballistic.valid = true;
    seed.ballistic.pitch = reference.pitch.angle[k];
    seed.ballistic.fly_time = std::chrono::duration<double>(reference.impact_time[k] - fire_time).count();
    const auto candidates = generateArmorCandidates(sample_target, robot_state, context,
      fire_time, direct_plan.aim_query_state, reference.armor_id[k], solution.in_plate_offsets[k], &seed);
    if (!candidates || candidates->empty() || !candidates->front().valid
        || !setPlateRegion(reference, k, candidates->front(), robot_state, T_barrel_world, config)) return false;
  }
  differentiateAxis(reference.yaw.angle, reference.yaw.angular_velocity, reference.horizon, true);
  differentiateAxis(reference.pitch.angle, reference.pitch.angular_velocity, reference.horizon, false);
  return true;
}

}  // namespace L4Planning
