#include "l3_planning/planner.hpp"

#include "sensor/serial/robot_state.hpp"
#include "l2_estimation/target_state.hpp"
#include "l3_planning/armor_candidate_generator.hpp"
#include "l3_planning/latency_compensator.hpp"
#include "l3_planning/planner_validation.hpp"
#include "l3_planning/tiny_mpc.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numbers>
#include <optional>
#include <utility>

namespace L4Planning {
namespace {

[[nodiscard]] TimePoint addSeconds(TimePoint time, double seconds)
{
  return time + std::chrono::duration_cast<TimePoint::duration>(
                  std::chrono::duration<double>(seconds));
}

}  // namespace

Planner::Planner(PlannerConfig config)
  : config_(std::move(config))
{
}

void Planner::setConfig(PlannerConfig config)
{
  config_ = std::move(config);
  resetTracking();
}

const PlannerConfig& Planner::config() const noexcept
{
  return config_;
}

void Planner::resetTracking() noexcept
{
  tracking_state_ = {};
  aim_state_ = {};
  center_aim_engaged_ = false;
  was_gap_waiting_ = false;
  holding_armor_ = false;
  spin_confirmations_ = 0;
  dynamic_window_policy_.reset();
  last_window_timestamp_.reset();
  yaw_history_ = {};
  last_target_.reset();
  last_observation_timestamp_.reset();
  target_lost_frames_ = 0;
}

const ArmorTrackingState& Planner::trackingState() const noexcept
{
  return tracking_state_;
}

AimPlan Planner::plan(
  const std::optional<L3Estimation::TargetState>& target,
  const L1Sensor::RobotState& robot_state)
{
  PlannerContext context;
  context.planning_time = robot_state.timestamp;
  context.config = config_;
  return plan(target, robot_state, context);
}

AimPlan Planner::plan(
  const std::optional<L3Estimation::TargetState>& target,
  const L1Sensor::RobotState& robot_state,
  const PlannerContext& context)
{
  const PlannerConfig& config = context.config;

  AimPlan plan;
  plan.generated_at = robot_state.timestamp;
  plan.using_MPC = false;

  if (!validRobotStateForPlanning(robot_state)
      || !validPlanningContext(context)) {
    return plan;
  }

  const bool observation_fresh =
    target.has_value()
    && (!last_observation_timestamp_.has_value()
        || target->timestamp > *last_observation_timestamp_);
  if (observation_fresh) {
    if (tracking_state_.robot_id >= 0
        && tracking_state_.robot_id != target->robot_id) {
      resetTracking();
    }
    last_target_ = *target;
    last_observation_timestamp_ = target->timestamp;
    target_lost_frames_ = 0;
  } else {
    if (!last_target_.has_value()) {
      resetTracking();
      return plan;
    }
    ++target_lost_frames_;
    if (target_lost_frames_ >= config.max_lost_frames) {
      resetTracking();
      return plan;
    }
  }

  const L3Estimation::TargetState& target_state = *last_target_;
  tracking_state_.robot_id = target_state.robot_id;
  plan.target_id = target_state.robot_id;
  plan.tracked = true;
  plan.tracked_phase = tracking_state_.phase;

  const LatencyCompensator latency_compensator{context.latency};
  const LatencyResult latency = latency_compensator.calculate(
    target_state.timestamp,
    robot_state.timestamp,
    target_state.yaw_rate);
  if (!latency.valid) {
    return plan;
  }
  const TimePoint fire_time = addSeconds(
    latency.delay.camera_timestamp,
    latency.delay.total());

  const TimePoint selection_time =
    context.planning_time != TimePoint{}
      ? context.planning_time
      : robot_state.timestamp;

  PlannerContext effective_context = context;
  // 停转时不让转速估计的正负扰动翻转选板方向。重新起转需连续同向观测。
  const double stop_rate = std::max(0.20, config.rotation_rate_dead_zone);
  const double resume_rate = 2.0 * stop_rate;
  if (observation_fresh) {
    const double rate = target_state.yaw_rate;
    if (std::abs(rate) <= stop_rate) {
      holding_armor_ = true;
      spin_confirmations_ = 0;
    } else if (holding_armor_) {
      const int direction = rate > 0 ? 1 : -1;
      if (std::abs(rate) < resume_rate || spin_confirmations_ * direction < 0)
        spin_confirmations_ = 0;
      if (std::abs(rate) >= resume_rate) spin_confirmations_ += direction;
      if (std::abs(spin_confirmations_) >= 3) {
        holding_armor_ = false;
        spin_confirmations_ = 0;
      }
    }
  }
  effective_context.hold_armor = holding_armor_;
  effective_context.dynamic_window.reset();
  if (config.dynamic_window.enable) {
    auto features = extractDynamicWindowFeatures(
      target_state, robot_state, context.T_barrel_world.translation(), latency.delay.total());
    if (holding_armor_) {
      features.abs_relative_yaw_rate = 0.0;
      features.peak_yaw_rate = features.peak_yaw_accel = 0.0;
    }
    // 即使后续选板无效，本次窗口更新也已使用了这段时间。
    const double dt = last_window_timestamp_
      ? std::chrono::duration<double>(robot_state.timestamp - *last_window_timestamp_).count()
      : 0.01;
    effective_context.dynamic_window = dynamic_window_policy_.update(
      config.dynamic_window, features, dt);
    last_window_timestamp_ = robot_state.timestamp;
    plan.dynamic_window = *effective_context.dynamic_window;
  } else {
    dynamic_window_policy_.reset();
    last_window_timestamp_.reset();
    was_gap_waiting_ = false;
  }

  // 按目标自身旋转转速（r/s）带滞回决定本帧采用“锁车心等板”还是“主动追踪装甲板”。
  // 使用目标自转角速度 |yaw_rate| 而非相对视线角速度，避免高速纯平移的不旋转车辆误切锁心。
  const bool prev_center_aim_engaged = center_aim_engaged_;
  if (!config.center_aim.enable) {
    center_aim_engaged_ = false;
  } else {
    constexpr double kTwoPi = 2.0 * std::numbers::pi;
    const double spin_rps = std::abs(target_state.yaw_rate) / kTwoPi;
    if (config.center_aim.enter_spin_rps <= 0.0) {
      center_aim_engaged_ = true;
    } else if (center_aim_engaged_) {
      if (spin_rps < config.center_aim.exit_spin_rps) {
        center_aim_engaged_ = false;
      }
    } else if (spin_rps >= config.center_aim.enter_spin_rps) {
      center_aim_engaged_ = true;
    }
  }
  if (center_aim_engaged_ != prev_center_aim_engaged) {
    const int current_robot_id = tracking_state_.robot_id;
    tracking_state_ = {};
    tracking_state_.robot_id = current_robot_id;
    aim_state_ = {};
  }

  const bool use_center_aim = center_aim_engaged_
    || (!holding_armor_ && effective_context.dynamic_window.has_value()
        && effective_context.dynamic_window->center_lock);

  SelectionResult selection;
  double feedforward_yaw_rate = 0.0;
  double feedforward_pitch_rate = 0.0;
  Eigen::Vector3d vehicle_center_world = target_state.center;
  if (use_center_aim) {
    was_gap_waiting_ = false;
    auto center_result = generateCenterAimCandidate(
      target_state, robot_state, effective_context, fire_time);
    if (!center_result.has_value()) {
      return plan;
    }
    vehicle_center_world = center_result->vehicle_center_world;
    feedforward_yaw_rate = center_result->yaw_rate;
    feedforward_pitch_rate = center_result->pitch_rate;
    selection = selectCenterTarget(
      center_result->candidate, observation_fresh, selection_time, config);
  } else {
    auto candidates = generateArmorCandidates(
      target_state,
      robot_state,
      effective_context,
      fire_time,
      aim_state_);
    if (!candidates.has_value()) {
      return plan;
    }

    const bool has_in_window_candidate = std::any_of(
      candidates->begin(), candidates->end(),
      [](const ArmorCandidate& c) { return c.valid && c.within_selection_window; });
    const bool use_gap_wait = !holding_armor_ && effective_context.dynamic_window.has_value()
      && effective_context.dynamic_window->active
      && !has_in_window_candidate
      && !candidates->empty()
      && std::abs(candidates->front().relative_yaw_rate) > config.rotation_rate_dead_zone;

    if (use_gap_wait) {
      auto wait_result = generateCenterAimCandidate(
        target_state, robot_state, effective_context, fire_time,
        nullptr, effective_context.dynamic_window->wait_phase_rad);
      if (!wait_result.has_value()) {
        return plan;
      }
      vehicle_center_world = wait_result->vehicle_center_world;
      feedforward_yaw_rate = wait_result->yaw_rate;
      feedforward_pitch_rate = wait_result->pitch_rate;
      was_gap_waiting_ = true;
      selection = selectCenterTarget(
        wait_result->candidate, observation_fresh, selection_time, config);
    } else {
      SelectionRequest selection_request;
      selection_request.candidates = std::move(*candidates);
      selection_request.preferred_armor_id = tracking_state_.current_armor_id;
      selection_request.observation_fresh = observation_fresh;
      selection = selectArmor(selection_request, selection_time, config);
      was_gap_waiting_ = false;
      if (config.center_aim.enable && selection.valid && selection.selected.has_value()
          && selection.selected->armor.velocity_world.allFinite()) {
        const auto& sel = *selection.selected;
        const double pred_dt = std::chrono::duration<double>(
          sel.impact_time - target_state.timestamp).count();
        if (std::isfinite(pred_dt)) {
          vehicle_center_world = target_state.center + target_state.velocity * pred_dt;
        }
        BallisticRequest req;
        req.target_position_barrel =
          sel.aim.position_world + context.T_barrel_world.translation();
        req.bullet_speed = robot_state.bullet_speed;
        req.gravity = config.gravity;
        req.enable_air_resistance = config.enable_air_resistance;
        req.linear_drag_coefficient = config.linear_drag_coefficient;
        req.quadratic_drag_coefficient = config.quadratic_drag_coefficient;
        req.muzzle_offset_barrel = config.muzzle_offset_barrel;
        const auto jac = BallisticSolver{}.positionJacobian(req, sel.ballistic);
        if (jac.valid) {
          const Eigen::Vector2d rates = jac.angles_position * sel.armor.velocity_world;
          if (rates.allFinite()) {
            feedforward_yaw_rate = rates[0];
            feedforward_pitch_rate = rates[1];
          }
        }
      }
    }
  }
  plan.tracked_phase = selection.phase;
  if (selection.phase == ArmorTrackingPhase::Unlocked) {
    plan.tracked = false;
    plan.target_id = -1;
  }
  if (!selection.valid || !selection.selected.has_value()) {
    return plan;
  }
  const ArmorCandidate& selected = *selection.selected;

  plan.armor_id = selected.armor.armor_id;
  plan.impact_time = selected.impact_time;
  plan.aim_point_world = selected.aim.position_world;
  plan.aim_point_barrel =
    selected.aim.position_world + context.T_barrel_world.translation();
  plan.yaw = selected.ballistic.yaw;
  plan.pitch = selected.ballistic.pitch;
  plan.target_yaw = selected.ballistic.yaw;
  plan.target_pitch = selected.ballistic.pitch;
  plan.yaw_rate = feedforward_yaw_rate;
  plan.pitch_rate = feedforward_pitch_rate;
  plan.fly_time = selected.ballistic.fly_time;
  plan.tracked_ready = selection.tracked_ready;
  plan.within_firing_window = selected.within_firing_window;
  plan.fire_permitted = plan.tracked_ready && plan.within_firing_window;
  plan.valid = true;
  plan.center_aim_active = use_center_aim;
  plan.vehicle_center_world = vehicle_center_world;
  plan.armor_center_world = selected.armor.position_world;
  plan.armor_center_barrel = selected.armor.position_world + context.T_barrel_world.translation();
  plan.armor_rotation_world = selected.armor.rotation_world;
  plan.armor_geometry_valid = true;
  plan.in_plate_aim = selected.aim;
  plan.aim_query_state = aim_state_;
  plan.fire_time = fire_time;
  plan.bullet_speed = robot_state.bullet_speed;
  plan.gravity = config.gravity;
  plan.drag_coefficient = config.enable_air_resistance
    ? (selected.ballistic.effective_drag_coefficient > 0.0
         ? selected.ballistic.effective_drag_coefficient
         : config.linear_drag_coefficient)
    : 0.0;
  plan.quadratic_drag_coefficient =
    config.enable_air_resistance ? config.quadratic_drag_coefficient : 0.0;
  plan.muzzle_offset_barrel = config.muzzle_offset_barrel;
  plan.bullet_diameter = config.bullet_diameter;
  plan.bullet_radius_margin_scale = config.bullet_radius_margin_scale;
  const auto& aim_config = config.in_plate_aim;
  const double radius_deduction =
    0.5 * config.bullet_diameter * config.bullet_radius_margin_scale;
  // edge_margin 只收缩瞄点运动范围，留下跟随误差余量；开火边界仍是有效受击面（大弹丸按弹径扣减）。
  plan.hit_half_width = std::max(
    0.0,
    0.5 * (selected.armor.armor_type == ArmorType::Large
      ? aim_config.large_width : aim_config.small_width) * aim_config.hit_margin_ratio
      - radius_deduction);
  plan.hit_half_height = std::max(
    0.0,
    0.5 * aim_config.height * aim_config.hit_margin_ratio - radius_deduction);

  // 优化器读取旧快照；选定的 MPC 板内位置也必须在本帧成功后提交。
  const bool smooth_yaw = config.dynamic_window.enable && !holding_armor_ && !use_center_aim
    && config.enable_mpc && !config.mpc_closed_loop && config.yaw_angle_weight > 0
    && (!config.in_plate_aim.enable || config.in_plate_aim.mode != InPlateAimMode::Mpc);
  if (!smooth_yaw) yaw_history_.valid = false;
  plan = applyTinyMpc(plan, target_state, robot_state, context.T_barrel_world, config,
    &effective_context, smooth_yaw && observation_fresh ? &yaw_history_ : nullptr);
  if (!plan.using_MPC) yaw_history_.valid = false;

  // 候选迭代和 MPC 始终读取同一旧快照。新观测的已选结果只提交一次。
  if (observation_fresh && (aim_state_.robot_id != plan.target_id
      || fire_time > aim_state_.timestamp)) {
    const double dt = std::chrono::duration<double>(robot_state.timestamp - aim_state_.gun_timestamp).count();
    const double gun_pitch = -robot_state.rpy.pitch;  // 向上为正，与弹道 pitch 同号
    double yaw_rate = 0.0;
    double pitch_rate = 0.0;
    if (aim_state_.robot_id == plan.target_id && dt >= 0.002 && dt <= 0.1) {
      constexpr double kMaxRate = 15.0;
      constexpr double kFilterTau = 0.03;  // 一阶低通抑制单帧时间/角度量化差分噪声
      const double alpha = dt / (kFilterTau + dt);
      const double raw_yaw_rate = std::clamp(
        std::remainder(robot_state.rpy.yaw - aim_state_.gun_yaw, 2.0 * std::numbers::pi) / dt,
        -kMaxRate, kMaxRate);
      const double raw_pitch_rate = std::clamp(
        (gun_pitch - aim_state_.gun_pitch) / dt,
        -kMaxRate, kMaxRate);
      yaw_rate = (1.0 - alpha) * aim_state_.gun_yaw_rate + alpha * raw_yaw_rate;
      pitch_rate = (1.0 - alpha) * aim_state_.gun_pitch_rate + alpha * raw_pitch_rate;
    } else if (aim_state_.robot_id == plan.target_id && dt > 0.0 && dt < 0.002) {
      yaw_rate = aim_state_.gun_yaw_rate;
      pitch_rate = aim_state_.gun_pitch_rate;
    }
    aim_state_.stable_frames = aim_state_.robot_id == plan.target_id ? aim_state_.stable_frames + 1 : 1;
    aim_state_.robot_id = plan.target_id;
    aim_state_.armor_id = plan.armor_id;
    aim_state_.timestamp = fire_time;
    // plan.in_plate_aim.offset 保留真实板内落点偏移供 L5 与遥测使用，跨帧状态按安全限幅钳位。
    aim_state_.offset = plan.in_plate_aim.offset
      .cwiseMax(-plan.in_plate_aim.limits)
      .cwiseMin(plan.in_plate_aim.limits);
    aim_state_.velocity = plan.in_plate_aim.velocity;
    aim_state_.direction = plan.in_plate_aim.direction;
    aim_state_.position_world = plan.in_plate_aim.position_world;
    aim_state_.gun_timestamp = robot_state.timestamp;
    aim_state_.gun_yaw = robot_state.rpy.yaw;
    aim_state_.gun_yaw_rate = yaw_rate;
    aim_state_.gun_pitch = gun_pitch;
    aim_state_.gun_pitch_rate = pitch_rate;
  }

  return plan;
}

}  // namespace L4Planning
