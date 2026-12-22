#include "l3_planning/planner_validation.hpp"

#include "sensor/serial/robot_state.hpp"
#include "l3_planning/planner.hpp"
#include "l3_planning/in_plate_aim.hpp"

#include <cmath>

namespace L4Planning {

bool validPlannerConfig(const PlannerConfig& config) noexcept
{
  const auto& dw = config.dynamic_window;
  const bool dynamic_window_valid =
    std::isfinite(dw.min_window_deg) && dw.min_window_deg >= 0.0
    && std::isfinite(dw.max_enter_angle_deg) && dw.max_enter_angle_deg > 0.0 && dw.max_enter_angle_deg <= 180.0
    && std::isfinite(dw.max_leave_angle_deg) && dw.max_leave_angle_deg >= 0.0 && dw.max_leave_angle_deg <= 180.0
    && std::isfinite(dw.center_lock_collapse_deg) && dw.center_lock_collapse_deg >= 0.0
    && std::isfinite(dw.max_rate_deg_per_s) && dw.max_rate_deg_per_s >= 0.0
    && std::isfinite(dw.smooth_tau_s) && dw.smooth_tau_s >= 0.0
    && std::isfinite(dw.gimbal_response_s) && dw.gimbal_response_s > 0.0
    && std::isfinite(dw.analytic_vel_budget_rad_s) && dw.analytic_vel_budget_rad_s > 0.0
    && std::isfinite(dw.analytic_acc_budget_rad_s2) && dw.analytic_acc_budget_rad_s2 > 0.0
    && std::isfinite(dw.analytic_enter_bias) && dw.analytic_enter_bias >= 0.0 && dw.analytic_enter_bias <= 1.0
    && std::isfinite(dw.override_enter_deg) && dw.override_enter_deg >= 0.0 && dw.override_enter_deg <= 180.0
    && std::isfinite(dw.override_leave_deg) && dw.override_leave_deg >= 0.0 && dw.override_leave_deg <= 180.0
    && std::isfinite(dw.override_wait_deg) && dw.override_wait_deg <= 0.0;
  const bool mpc_valid =
    !config.enable_mpc
    || (std::isfinite(config.yaw_angle_weight)
        && config.yaw_angle_weight >= 0.0
        && std::isfinite(config.yaw_velocity_weight)
        && config.yaw_velocity_weight >= 0.0
        && std::isfinite(config.yaw_acceleration_weight)
        && config.yaw_acceleration_weight > 0.0
        && std::isfinite(config.pitch_angle_weight)
        && config.pitch_angle_weight >= 0.0
        && std::isfinite(config.pitch_velocity_weight)
        && config.pitch_velocity_weight >= 0.0
        && std::isfinite(config.pitch_acceleration_weight)
        && config.pitch_acceleration_weight > 0.0
        && std::isfinite(config.min_yaw_acceleration)
        && std::isfinite(config.max_yaw_acceleration)
        && config.min_yaw_acceleration <= config.max_yaw_acceleration
        && std::isfinite(config.min_pitch_acceleration)
        && std::isfinite(config.max_pitch_acceleration)
        && config.min_pitch_acceleration <= config.max_pitch_acceleration
        && config.mpc_max_iterations > 0
        && config.mpc_region_max_iterations > 0
        && std::isfinite(config.mpc_admm_rho)
        && config.mpc_admm_rho > 0.0
        && std::isfinite(config.mpc_primal_tolerance)
        && config.mpc_primal_tolerance > 0.0
        && std::isfinite(config.mpc_dual_tolerance)
        && config.mpc_dual_tolerance > 0.0
        && std::isfinite(config.mpc_initial_angle_weight)
        && config.mpc_initial_angle_weight >= 0.0
        && std::isfinite(config.mpc_initial_velocity_weight)
        && config.mpc_initial_velocity_weight >= 0.0);
  const bool has_valid_drag =
    (std::isfinite(config.quadratic_drag_coefficient) && config.quadratic_drag_coefficient > 0.0)
    || (std::isfinite(config.linear_drag_coefficient) && config.linear_drag_coefficient > 0.0);
  const bool center_aim_valid =
    !config.center_aim.enable
    || (std::isfinite(config.center_aim.enter_spin_rps)
        && std::isfinite(config.center_aim.exit_spin_rps)
        && config.center_aim.exit_spin_rps >= 0.0
        && config.center_aim.enter_spin_rps >= config.center_aim.exit_spin_rps
        && std::isfinite(config.center_aim.max_center_angle_deg)
        && config.center_aim.max_center_angle_deg >= 0.0
        && config.center_aim.max_center_angle_deg <= 90.0
        && std::isfinite(config.center_aim.settle_yaw_deg)
        && config.center_aim.settle_yaw_deg >= 0.0
        && std::isfinite(config.center_aim.settle_pitch_deg)
        && config.center_aim.settle_pitch_deg >= 0.0
        && config.center_aim.lock_stable_frames > 0);
  const bool ballistic_valid =
    std::isfinite(config.gravity)
    && config.gravity > 0.0
    && std::isfinite(config.quadratic_drag_coefficient)
    && config.quadratic_drag_coefficient >= 0.0
    && config.muzzle_offset_barrel.allFinite()
    && std::isfinite(config.bullet_diameter)
    && config.bullet_diameter >= 0.0
    && std::isfinite(config.bullet_radius_margin_scale)
    && config.bullet_radius_margin_scale >= 0.0
    && (!config.enable_air_resistance || has_valid_drag);

  return validInPlateAimConfig(config.in_plate_aim)
         && dynamic_window_valid
         && center_aim_valid
         && config.max_iterations > 0
         && config.fly_time_tolerance.count() > 0
         && std::isfinite(config.position_tolerance)
         && config.position_tolerance > 0.0
         && std::isfinite(config.angle_tolerance)
         && config.angle_tolerance >= 0.0
         && std::isfinite(config.switch_yaw_dead_zone)
         && config.switch_yaw_dead_zone >= 0.0
         && std::isfinite(config.switch_pitch_dead_zone)
         && config.switch_pitch_dead_zone >= 0.0
         && std::isfinite(config.score_switch_threshold)
         && config.score_switch_threshold >= 0.0
         && config.score_switch_stable_frames > 0
         && std::isfinite(config.rotation_rate_dead_zone)
         && config.rotation_rate_dead_zone >= 0.0
         && config.lock_stable_frames > 0
         && std::isfinite(config.aim_cost_good_angle)
         && config.aim_cost_good_angle >= 0.0
         && std::isfinite(config.aim_cost_bad_angle)
         && config.aim_cost_bad_angle > config.aim_cost_good_angle
         && std::isfinite(config.normal_enter_angle)
         && config.normal_enter_angle > 0.0
         && std::isfinite(config.normal_leave_angle)
         && config.normal_leave_angle >= 0.0
         && config.normal_leave_angle <= config.normal_enter_angle
         && std::isfinite(config.outpost_enter_angle)
         && config.outpost_enter_angle > 0.0
         && std::isfinite(config.outpost_leave_angle)
         && config.outpost_leave_angle >= 0.0
         && config.outpost_leave_angle <= config.outpost_enter_angle
         && config.max_lost_frames >= 0
         && ballistic_valid
         && mpc_valid;
}

bool validArmorScoreWeights(const ArmorScoreWeights& weights) noexcept
{
  if (!std::isfinite(weights.facing_weight)
      || !std::isfinite(weights.window_weight)
      || !std::isfinite(weights.aim_cost_weight)
      || weights.facing_weight < 0.0
      || weights.window_weight < 0.0
      || weights.aim_cost_weight < 0.0) {
    return false;
  }

  const double sum =
    weights.facing_weight + weights.window_weight + weights.aim_cost_weight;
  return std::abs(sum - 1.0) <= 1e-9;
}

bool validFacingAngleThresholds(
  double good_angle_degree,
  double bad_angle_degree) noexcept
{
  return std::isfinite(good_angle_degree)
         && good_angle_degree >= 0.0
         && std::isfinite(bad_angle_degree)
         && bad_angle_degree > good_angle_degree;
}

bool validPlanningContext(const PlannerContext& context) noexcept
{
  return validPlannerConfig(context.config)
         && validArmorScoreWeights(context.armor_score_weights)
         && validFacingAngleThresholds(
           context.facing_angle_good,
           context.facing_angle_bad)
         && context.T_barrel_world.translation().allFinite();
}

bool validRobotStateForPlanning(
  const L1Sensor::RobotState& robot_state) noexcept
{
  return std::isfinite(robot_state.bullet_speed)
         && robot_state.bullet_speed > 0.0
         && std::isfinite(robot_state.rpy.yaw)
         && std::isfinite(robot_state.rpy.pitch);
}

}  // namespace L4Planning
