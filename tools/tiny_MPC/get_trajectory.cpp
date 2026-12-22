#include "l3_planning/tiny_mpc.hpp"

#include "l2_estimation/armor/eskf_target.hpp"
#include "l2_estimation/armor/vehicle_model.hpp"
#include "l3_planning/predictor.hpp"
#include "l3_planning/armor_candidate_generator.hpp"
#include "l3_planning/planner.hpp"
#include "l3_planning/in_plate_aim.hpp"
#include "l5_telemetry/math.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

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

[[nodiscard]] double smoothstepUnit(double value) noexcept
{
  const double x = std::clamp(value, 0.0, 1.0);
  return x * x * (3.0 - 2.0 * x);
}

// 计算旋转目标在“无云台滞后扰动”下相邻装甲板的唯一周期切换相位 phi_switch：
// 每块板占用互不重叠的半开区间 (phi_switch - 2*pi/N, phi_switch]。
// 这使居中窗口前向 (+1) 与后向 (-1) 在同一相位点换板，彻底消除因 enter+leave > 2*pi/N
// 重叠或早切评分门限导致的参考切换点跨帧瞬移（断崖）。
[[nodiscard]] double computePeriodicSwitchPhaseRad(
  const L3Estimation::TargetState& target,
  const PlannerContext& context) noexcept
{
  constexpr int kOutpostRobotId = 6;
  const PlannerConfig& config = context.config;
  const double enter = (context.dynamic_window && context.dynamic_window->active)
    ? context.dynamic_window->enter_angle_rad
    : (target.robot_id == kOutpostRobotId
        ? config.outpost_enter_angle
        : config.normal_enter_angle) * kPi / 180.0;
  const double leave = (context.dynamic_window && context.dynamic_window->active)
    ? context.dynamic_window->leave_angle_rad
    : (target.robot_id == kOutpostRobotId
        ? config.outpost_leave_angle
        : config.normal_leave_angle) * kPi / 180.0;
  if (target.armor_count < 2) {
    return leave;
  }
  const double spacing = 2.0 * kPi / static_cast<double>(target.armor_count);
  const double overlap_start = spacing - enter;
  if (overlap_start >= leave) {
    return leave;
  }

  const double facing_good = context.facing_angle_good * kPi / 180.0;
  const double facing_bad = context.facing_angle_bad * kPi / 180.0;
  const double facing_span = std::max(facing_bad - facing_good, 1e-6);
  const double window_span = std::max(enter + leave, 1e-6);
  const double w_facing = context.armor_score_weights.facing_weight;
  const double w_window = context.armor_score_weights.window_weight;

  const auto staticScore = [&](double phase) noexcept {
    const double q_facing = 1.0 - smoothstepUnit((std::abs(phase) - facing_good) / facing_span);
    const double q_window = (phase >= -enter && phase <= leave)
      ? 1.0 - smoothstepUnit((phase + enter) / window_span)
      : 0.0;
    return w_facing * q_facing + w_window * q_window;
  };
  const auto margin = [&](double phi) noexcept {
    return staticScore(phi - spacing) - (staticScore(phi) + config.score_switch_threshold);
  };

  double lo = std::max(-enter, overlap_start);
  double hi = leave;
  if (margin(hi) <= 0.0) {
    return leave;
  }
  if (margin(lo) >= 0.0) {
    return lo;
  }
  for (int iter = 0; iter < 16; ++iter) {
    const double mid = 0.5 * (lo + hi);
    if (margin(mid) >= 0.0) {
      hi = mid;
    } else {
      lo = mid;
    }
  }
  return hi;
}

}  // namespace

TinyMpcReference buildTinyMpcReference(
  const AimPlan& direct_plan,
  const L3Estimation::TargetState& target,
  const L1Sensor::RobotState& robot_state,
  const Eigen::Isometry3d& T_barrel_world,
  const PlannerConfig& config,
  const PlannerContext* source_context,
  TinyMpcYawHistory* history)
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
  PlannerContext context = source_context != nullptr ? *source_context : PlannerContext{};
  context.config = config;
  context.T_barrel_world = T_barrel_world;
  const double periodic_switch_high = computePeriodicSwitchPhaseRad(target, context);
  const double armor_spacing = target.armor_count >= 2
    ? 2.0 * kPi / static_cast<double>(target.armor_count)
    : 2.0 * kPi;
  const double periodic_mid = periodic_switch_high - 0.5 * armor_spacing;
  const double periodic_half_span = 0.5 * armor_spacing;

  reference.yaw_origin = direct_plan.yaw;
  reference.optimize_in_plate = !direct_plan.center_aim_active
    && config.in_plate_aim.enable
    && config.in_plate_aim.mode == InPlateAimMode::Mpc;
  const bool closed_loop = config.mpc_closed_loop;
  reference.horizon = closed_loop ? kTinyMpcFutureHorizon : kTinyMpcHorizon;
  reference.control_index = closed_loop ? 0 : kTinyMpcControlIndex;
  // 居中窗口（closed_loop=false）左端点在 -0.50s，可能恰好落在新旧板切换跳变上；
  // 若硬锁 dynamics_state[0]={angle[0], vel[0]}，阶跃差分产生的虚假初速会导致 ADMM 不收敛。
  // 当角度跟踪权重均为正（或板内区域模式，rho_angle>=1）时开放 x[0] 自由优化（init_q = 0），
  // 由 Riccati 值矩阵自动决定最优左端初态，消除边界不收敛与回退跳变。
  const bool free_centered_initial_state =
    !closed_loop && (reference.optimize_in_plate
      || (config.yaw_angle_weight > 0.0 && config.pitch_angle_weight > 0.0));
  reference.use_initial_state = closed_loop || free_centered_initial_state;
  reference.initial_angle_weight = closed_loop ? config.mpc_initial_angle_weight : 0.0;
  reference.initial_velocity_weight = closed_loop ? config.mpc_initial_velocity_weight : 0.0;

  // 以车辆中心弹道飞行时间为公共参考时刻判定各采样点的旋转相位分区，
  // 避免不同装甲板因距离差带来的 3~5 ms 飞行时间差导致前向/后向换板错位 1 步。
  // 同时在居中点跟踪模式下将采样网格锁定到全局 10 ms 整刻，再用精确 ZOH 子步插值求值，
  // 彻底消除 135 fps（7.4 ms）等非 10 ms 整数帧率下离散换板下标拍频导致的下降沿回勾。
  const TimePoint base_fire_time = direct_plan.armor_geometry_valid
    ? direct_plan.fire_time : addSeconds(direct_plan.impact_time, -direct_plan.fly_time);
  TimePoint grid_base_fire_time = base_fire_time;
  reference.control_substep_seconds = 0.0;
  if (!closed_loop && !reference.optimize_in_plate && reference.use_initial_state) {
    constexpr auto kStepDuration = std::chrono::milliseconds(10);
    const auto base_ticks = base_fire_time.time_since_epoch();
    const auto step_ticks = std::chrono::duration_cast<TimePoint::duration>(kStepDuration);
    if (step_ticks > TimePoint::duration::zero()) {
      auto tick_index = base_ticks / step_ticks;
      if (base_ticks < TimePoint::duration::zero()
          && (base_ticks % step_ticks) != TimePoint::duration::zero()) {
        --tick_index;
      }
      grid_base_fire_time = TimePoint{tick_index * step_ticks};
      reference.control_substep_seconds = std::clamp(
        std::chrono::duration<double>(base_fire_time - grid_base_fire_time).count(),
        0.0, kTinyMpcStepSeconds);
    }
  }

  double common_center_fly_time = std::isfinite(direct_plan.fly_time) && direct_plan.fly_time > 0.0
    ? direct_plan.fly_time : 0.0;
  {
    const double base_dt = std::chrono::duration<double>(grid_base_fire_time - target.timestamp).count();
    const Eigen::Vector3d center_at_fire = target.center + target.velocity * base_dt;
    if (center_at_fire.allFinite()) {
      BallisticRequest center_req;
      center_req.target_position_barrel = center_at_fire + T_barrel_world.translation();
      center_req.bullet_speed = robot_state.bullet_speed;
      center_req.gravity = config.gravity;
      center_req.enable_air_resistance = config.enable_air_resistance;
      center_req.linear_drag_coefficient = config.linear_drag_coefficient;
      center_req.quadratic_drag_coefficient = config.quadratic_drag_coefficient;
      center_req.muzzle_offset_barrel = config.muzzle_offset_barrel;
      const auto center_sol = BallisticSolver{}.solve(center_req);
      if (center_sol.valid && std::isfinite(center_sol.fly_time) && center_sol.fly_time > 0.0) {
        common_center_fly_time = center_sol.fly_time;
      }
    }
  }
  struct PeriodicSlotSelection {
    int armor_id{-1};
    int blend_armor_id{-1};
    double blend_weight{0.0};
  };
  const bool narrow_dynamic_window =
    !context.hold_armor && context.dynamic_window.has_value()
    && context.dynamic_window->active
    && !context.dynamic_window->center_lock
    && (context.dynamic_window->enter_angle_rad + context.dynamic_window->leave_angle_rad
        < armor_spacing - 1e-3);
  const auto selectPeriodicArmorAt = [&](TimePoint sample_fire_time)
      -> std::optional<PeriodicSlotSelection> {
    if (target.armor_count != 3 && target.armor_count != 4) {
      return std::nullopt;
    }
    const double total_dt = std::chrono::duration<double>(
      sample_fire_time - target.timestamp).count() + common_center_fly_time;
    if (!std::isfinite(total_dt)) {
      return std::nullopt;
    }
    Eigen::Vector3d center = target.center + target.velocity * total_dt;
    Eigen::Vector3d vel = target.velocity;
    double yaw_rate = target.yaw_rate;
    const bool use_filter_kinematics =
      target.filter_state.has_value()
      && target.filter_state->initialized()
      && target.filter_state->armor_num() == target.armor_count
      && target.robot_id != 6;
    L3Estimation::EskfTarget::State propagated_raw{};
    if (use_filter_kinematics) {
      namespace VM = L3Estimation::VehicleModel;
      const auto& filter = *target.filter_state;
      const VM::Motion motion{.dt = total_dt, .name = filter.name, .outpost_direction = 0};
      motion(filter.rawState().data(), propagated_raw.data());
      center = {propagated_raw[VM::idx::CX], propagated_raw[VM::idx::CY], propagated_raw[VM::idx::CZ]};
      vel = {propagated_raw[VM::idx::VCX], propagated_raw[VM::idx::VCY], propagated_raw[VM::idx::VCZ]};
      yaw_rate = propagated_raw[VM::idx::VYAW];
    }
    if (!center.allFinite() || !vel.allFinite() || !std::isfinite(yaw_rate)) {
      return std::nullopt;
    }
    const double horiz_sq = center.x() * center.x() + center.y() * center.y();
    const double center_bearing_rate = horiz_sq > 1e-12
      ? (center.x() * vel.y() - center.y() * vel.x()) / horiz_sq
      : 0.0;
    const double relative_yaw_rate = yaw_rate - center_bearing_rate;
    if (std::abs(relative_yaw_rate) <= config.rotation_rate_dead_zone) {
      return std::nullopt;
    }
    const double rot_dir = relative_yaw_rate > 0.0 ? 1.0 : -1.0;
    const double center_yaw = std::atan2(center.y(), center.x());
    std::array<double, 4> phases{};
    std::array<bool, 4> valid_phase{};
    int best_id = -1;
    bool in_slot = false;
    double best_dist = std::numeric_limits<double>::infinity();
    for (int armor_id = 0; armor_id < target.armor_count; ++armor_id) {
      double armor_yaw = 0.0;
      if (use_filter_kinematics) {
        namespace VM = L3Estimation::VehicleModel;
        const auto pose = VM::armorPose<double>(
          propagated_raw.data(), armor_id, target.armor_count, target.filter_state->name);
        armor_yaw = L6Telemetry::rotationToYpr(pose.linear()).x();
      } else {
        armor_yaw = normalizeAngle(
          target.yaw + yaw_rate * total_dt + static_cast<double>(armor_id) * armor_spacing);
      }
      if (!std::isfinite(armor_yaw)) continue;
      const double phase = normalizeAngle(rot_dir * normalizeAngle(armor_yaw - center_yaw));
      if (narrow_dynamic_window) {
        if (phase >= -context.dynamic_window->enter_angle_rad
            && phase <= context.dynamic_window->leave_angle_rad
            && std::abs(phase) < best_dist) {
          best_id = armor_id;
          best_dist = std::abs(phase);
        }
        continue;
      }
      phases[static_cast<std::size_t>(armor_id)] = phase;
      valid_phase[static_cast<std::size_t>(armor_id)] = true;
      const double offset = normalizeAngle(phase - periodic_mid);
      if (!in_slot && offset > -periodic_half_span && offset <= periodic_half_span) {
        best_id = armor_id;
        in_slot = true;
      } else if (!in_slot) {
        const double dist = std::abs(offset);
        if (dist < best_dist) {
          best_dist = dist;
          best_id = armor_id;
        }
      }
    }
    if (best_id < 0) {
      return std::nullopt;
    }
    PeriodicSlotSelection selection;
    selection.armor_id = best_id;
    // 对跨越换板相位的那个 10 ms 采样格做亚步抗混叠平均：
    // 消除预测换板时刻 t_switch 仅抖动 0.2 ms 跨过 10 ms 格线时整条参考阶跃跳格导致的 ~0.8° 命令断崖。
    if (!reference.optimize_in_plate && in_slot) {
      const double dphi_step = std::abs(relative_yaw_rate) * kTinyMpcStepSeconds;
      if (dphi_step > 1e-6 && dphi_step < 0.5 * armor_spacing) {
        const double best_offset = normalizeAngle(
          phases[static_cast<std::size_t>(best_id)] - periodic_mid);
        const double dist_to_leave = periodic_half_span - best_offset;
        const double dist_from_enter = best_offset + periodic_half_span;
        const auto findPartnerNear = [&](double target_phase) -> int {
          int partner = -1;
          double min_err = 0.5 * armor_spacing;
          for (int other = 0; other < target.armor_count; ++other) {
            if (other == best_id || !valid_phase[static_cast<std::size_t>(other)]) continue;
            const double err = std::abs(
              normalizeAngle(phases[static_cast<std::size_t>(other)] - target_phase));
            if (err < min_err) {
              min_err = err;
              partner = other;
            }
          }
          return partner;
        };
        if (dist_to_leave >= 0.0 && dist_to_leave < 0.5 * dphi_step) {
          const int partner = findPartnerNear(normalizeAngle(periodic_switch_high - armor_spacing));
          if (partner >= 0) {
            selection.blend_armor_id = partner;
            selection.blend_weight = std::clamp(0.5 - dist_to_leave / dphi_step, 0.0, 0.5);
          }
        } else if (dist_from_enter >= 0.0 && dist_from_enter < 0.5 * dphi_step) {
          const int partner = findPartnerNear(normalizeAngle(periodic_switch_high));
          if (partner >= 0) {
            selection.blend_armor_id = partner;
            selection.blend_weight = std::clamp(0.5 - dist_from_enter / dphi_step, 0.0, 0.5);
          }
        }
      }
    }
    return selection;
  };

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
    const TimePoint sample_fire_time = addSeconds(grid_base_fire_time, offset);
    auto sample_target = target;
    if (sample_fire_time < target.timestamp) {
      const double rewind_dt = std::chrono::duration<double>(
        sample_fire_time - target.timestamp).count();
      sample_target = predictor.predict(target, rewind_dt);
      sample_target.timestamp = sample_fire_time;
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
    const bool use_periodic_slot = narrow_dynamic_window
      || !reference.optimize_in_plate || switch_step_sign != 0;
    std::optional<PeriodicSlotSelection> periodic_slot;
    if (!context.hold_armor && !direct_plan.center_aim_active && use_periodic_slot) {
      periodic_slot = selectPeriodicArmorAt(sample_fire_time);
    }
    const bool waiting = narrow_dynamic_window && !direct_plan.center_aim_active && !periodic_slot;
    if (direct_plan.center_aim_active || waiting) {
      const auto center_result = generateCenterAimCandidate(
        sample_target, sample_robot, context, sample_fire_time,
        previous_candidate && index != reference.control_index
          ? &*previous_candidate : nullptr,
        waiting ? context.dynamic_window->wait_phase_rad : 0.0);
      if (!center_result || !center_result->candidate.valid) {
        return false;
      }
      const ArmorCandidate& selected = center_result->candidate;
      reference.waiting[index] = waiting;
      if (reference.optimize_in_plate) {
        // 等待点没有可移动的板内区域，后续重新线性化时保持该角度。
        reference.regions[index].center = {
          normalizeAngle(selected.ballistic.yaw - reference.yaw_origin), selected.ballistic.pitch};
      }
      previous_candidate = selected;
      reference_armor_id = selected.armor.armor_id;
      reference.armor_id[index] = selected.armor.armor_id;
      reference.in_plate_aim[index] = selected.aim;
      reference.impact_time[index] = selected.impact_time;
      raw_yaw[index] = selected.ballistic.yaw;
      reference.pitch.angle[index] = selected.ballistic.pitch;
      return true;
    }

    const int query_armor_id = periodic_slot ? periodic_slot->armor_id : reference_armor_id;
    auto candidates = generateArmorCandidates(
      sample_target, sample_robot, context, sample_fire_time,
      query_state, query_armor_id, std::nullopt,
      previous_candidate && index != reference.control_index
        ? &*previous_candidate : nullptr);
    if (!candidates || candidates->empty()) return false;
    ArmorCandidate selected = candidates->front();
    if (periodic_slot.has_value()) {
      reference_armor_id = selected.armor.armor_id;
    } else if (!context.hold_armor && switch_step_sign != 0) {
      const bool rotating = selected.aim.direction != 0;
      const bool leaving_window = !selected.within_selection_window
        && (!rotating || (switch_step_sign > 0 ? selected.phase_angle > 0.0 : selected.phase_angle < 0.0));
      if (!selected.valid || leaving_window) {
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
    double step_yaw = ballistic.yaw;
    double step_pitch = ballistic.pitch;
    if (!reference.optimize_in_plate && periodic_slot && periodic_slot->blend_armor_id >= 0
        && periodic_slot->blend_weight > 0.0) {
      auto partner_candidates = generateArmorCandidates(
        sample_target, sample_robot, context, sample_fire_time,
        query_state, periodic_slot->blend_armor_id, std::nullopt, nullptr);
      if (partner_candidates && !partner_candidates->empty()
          && partner_candidates->front().valid
          && partner_candidates->front().ballistic.valid) {
        const auto& partner_ballistic = partner_candidates->front().ballistic;
        const double w = periodic_slot->blend_weight;
        step_yaw = normalizeAngle(
          ballistic.yaw + w * normalizeAngle(partner_ballistic.yaw - ballistic.yaw));
        step_pitch = ballistic.pitch + w * (partner_ballistic.pitch - ballistic.pitch);
      }
    }
    raw_yaw[index] = step_yaw;
    reference.pitch.angle[index] = step_pitch;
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
    int backward_armor_id = reference.armor_id[reference.control_index];
    InPlateAimState backward_rollout = direct_plan.aim_query_state;
    std::optional<ArmorCandidate> backward_previous = center_candidate;
    for (std::size_t index = reference.control_index; index-- > 0;) {
      if (!sampleStep(index, backward_armor_id, backward_rollout, backward_previous, -1)) {
        return TinyMpcReference{};
      }
    }
  }

  if (narrow_dynamic_window && !reference.optimize_in_plate) {
    // 在交界两侧各混合一步，按最短圆弧插值。单步窗口可同时接收两侧贡献。
    const auto yaw = raw_yaw;
    const auto pitch = reference.pitch.angle;
    for (std::size_t i = 1; i < reference.horizon; ++i) {
      if (reference.waiting[i] == reference.waiting[i - 1]) continue;
      const double dy = normalizeAngle(yaw[i] - yaw[i - 1]) / 3.0;
      const double dp = (pitch[i] - pitch[i - 1]) / 3.0;
      raw_yaw[i - 1] += dy;
      raw_yaw[i] -= dy;
      reference.pitch.angle[i - 1] += dp;
      reference.pitch.angle[i] -= dp;
    }
  }
  // 只混合同一绝对时刻的两次预测，保留正常旋转轨迹，抑制相位估计变化带来的往返跳动。
  if (history) {
    const double dt = std::chrono::duration<double>(target.timestamp - history->observation_time).count();
    const auto shift = std::chrono::duration_cast<std::chrono::milliseconds>(
      grid_base_fire_time - history->grid_time).count() / 10;
    if (history->valid && dt > 0.0 && dt <= 0.05 && std::abs(shift) <= 5) {
      constexpr double tau = 2 * kTinyMpcStepSeconds;
      const double old_weight = std::exp(-dt / tau);
      for (std::size_t k = 0; k < reference.horizon; ++k) {
        const auto old = static_cast<std::ptrdiff_t>(k) + shift;
        if (old < 0 || old >= static_cast<std::ptrdiff_t>(reference.horizon)) continue;
        raw_yaw[k] += old_weight * normalizeAngle(history->yaw[old] - raw_yaw[k]);
      }
    }
    *history = {target.timestamp, grid_base_fire_time, raw_yaw, true};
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
    if (reference.waiting[k]) continue;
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
