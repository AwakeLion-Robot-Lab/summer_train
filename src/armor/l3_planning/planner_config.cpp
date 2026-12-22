#include "l3_planning/planner_config.hpp"
#include "l3_planning/planner_validation.hpp"

#include <yaml-cpp/yaml.h>

#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>

namespace L4Planning {
namespace {

template <typename T>
void readOptional(
  const YAML::Node& node,
  const char* key,
  T& destination)
{
  if (node && node[key]) {
    destination = node[key].as<T>();
  }
}

[[nodiscard]] bool finitePositive(double value) noexcept
{
  return std::isfinite(value) && value > 0.0;
}

}  // namespace

void validatePlannerTuning(const PlannerTuning& tuning)
{
  const auto& bsf = tuning.bullet_speed_filter;
  const bool bullet_filter_valid =
    finitePositive(bsf.min_speed_mps)
    && finitePositive(bsf.max_speed_mps)
    && bsf.min_speed_mps < bsf.max_speed_mps
    && std::isfinite(bsf.outlier_jump_mps)
    && bsf.outlier_jump_mps > 0.0
    && bsf.window_size >= 1
    && bsf.window_size <= 31;
  const bool valid =
    tuning.latency.ready()
    && finitePositive(tuning.default_bullet_speed)
    && bullet_filter_valid
    && validPlannerConfig(tuning.planner)
    && validArmorScoreWeights(tuning.armor_score_weights)
    && validFacingAngleThresholds(
      tuning.facing_angle_good,
      tuning.facing_angle_bad);

  if (!valid) {
    throw std::invalid_argument(
      "planner configuration contains invalid values or inconsistent ranges");
  }
}

PlannerTuning loadPlannerTuning(const std::string& config_path)
{
  const YAML::Node root = YAML::LoadFile(config_path);
  PlannerTuning tuning;
  PlannerConfig& config = tuning.planner;

  const YAML::Node dynamic_window = root["dynamic_window"];
  readOptional(dynamic_window, "enable", config.dynamic_window.enable);
  readOptional(dynamic_window, "model_path", config.dynamic_window.model_path);
  readOptional(dynamic_window, "min_window_deg", config.dynamic_window.min_window_deg);
  readOptional(dynamic_window, "max_enter_angle_deg", config.dynamic_window.max_enter_angle_deg);
  readOptional(dynamic_window, "max_leave_angle_deg", config.dynamic_window.max_leave_angle_deg);
  readOptional(dynamic_window, "center_lock_collapse_deg", config.dynamic_window.center_lock_collapse_deg);
  readOptional(dynamic_window, "max_rate_deg_per_s", config.dynamic_window.max_rate_deg_per_s);
  readOptional(dynamic_window, "smooth_tau_s", config.dynamic_window.smooth_tau_s);
  readOptional(dynamic_window, "gimbal_response_s", config.dynamic_window.gimbal_response_s);
  readOptional(dynamic_window, "analytic_vel_budget_rad_s", config.dynamic_window.analytic_vel_budget_rad_s);
  readOptional(dynamic_window, "analytic_acc_budget_rad_s2", config.dynamic_window.analytic_acc_budget_rad_s2);
  readOptional(dynamic_window, "analytic_enter_bias", config.dynamic_window.analytic_enter_bias);
  readOptional(dynamic_window, "override_enable", config.dynamic_window.override_enable);
  readOptional(dynamic_window, "override_enter_deg", config.dynamic_window.override_enter_deg);
  readOptional(dynamic_window, "override_leave_deg", config.dynamic_window.override_leave_deg);
  readOptional(dynamic_window, "override_wait_deg", config.dynamic_window.override_wait_deg);
  if (dynamic_window && dynamic_window["mode"]) {
    const auto mode = dynamic_window["mode"].as<std::string>();
    if (mode == "analytic") config.dynamic_window.mode = DynamicWindowMode::Analytic;
    else if (mode == "mlp") config.dynamic_window.mode = DynamicWindowMode::Mlp;
    else throw std::invalid_argument("dynamic_window.mode must be analytic or mlp");
  }

  const YAML::Node latency = root["latency"];
  // 兼容旧的单一 fire_delay_s：先同时写入两档，再由新字段分别覆盖。
  if (latency && latency["fire_delay_s"]) {
    const double legacy_fire_delay = latency["fire_delay_s"].as<double>();
    tuning.latency.high_speed_fire_delay = legacy_fire_delay;
    tuning.latency.low_speed_fire_delay = legacy_fire_delay;
  }
  readOptional(
    latency,
    "high_speed_fire_delay_s",
    tuning.latency.high_speed_fire_delay);
  readOptional(
    latency,
    "low_speed_fire_delay_s",
    tuning.latency.low_speed_fire_delay);
  readOptional(
    latency, "decision_speed_rad_s", tuning.latency.decision_speed);

  const YAML::Node prediction = root["prediction"];
  readOptional(prediction, "max_iterations", config.max_iterations);
  int fly_time_tolerance_us =
    static_cast<int>(config.fly_time_tolerance.count());
  readOptional(prediction, "fly_time_tolerance_us", fly_time_tolerance_us);
  config.fly_time_tolerance =
    std::chrono::microseconds{fly_time_tolerance_us};
  readOptional(
    prediction, "position_tolerance_m", config.position_tolerance);
  readOptional(prediction, "angle_tolerance_rad", config.angle_tolerance);

  const YAML::Node ballistic = root["ballistic"];
  readOptional(
    ballistic,
    "default_bullet_speed_mps",
    tuning.default_bullet_speed);
  readOptional(
    ballistic,
    "min_bullet_speed_mps",
    tuning.bullet_speed_filter.min_speed_mps);
  readOptional(
    ballistic,
    "max_bullet_speed_mps",
    tuning.bullet_speed_filter.max_speed_mps);
  readOptional(
    ballistic,
    "speed_outlier_jump_mps",
    tuning.bullet_speed_filter.outlier_jump_mps);
  readOptional(
    ballistic,
    "speed_filter_window",
    tuning.bullet_speed_filter.window_size);
  readOptional(ballistic, "gravity_mps2", config.gravity);
  readOptional(
    ballistic, "enable_air_resistance", config.enable_air_resistance);
  readOptional(
    ballistic,
    "linear_drag_coefficient_per_s",
    config.linear_drag_coefficient);
  readOptional(
    ballistic,
    "quadratic_drag_coefficient_per_m",
    config.quadratic_drag_coefficient);
  if (ballistic && ballistic["muzzle_offset_barrel_m"]) {
    const YAML::Node offset = ballistic["muzzle_offset_barrel_m"];
    if (!offset.IsSequence() || offset.size() != 3) {
      throw std::invalid_argument("ballistic.muzzle_offset_barrel_m must be a 3-element sequence [L_x, d_y, d_z]");
    }
    config.muzzle_offset_barrel = Eigen::Vector3d{
      offset[0].as<double>(), offset[1].as<double>(), offset[2].as<double>()};
  }

  const YAML::Node selection = root["selection"];
  // 兼容旧配置：单一门限同时作为两轴默认值；新分轴字段可分别覆盖。
  if (selection && selection["switch_dead_zone_deg"]) {
    const double legacy_dead_zone =
      selection["switch_dead_zone_deg"].as<double>();
    config.switch_yaw_dead_zone = legacy_dead_zone;
    config.switch_pitch_dead_zone = legacy_dead_zone;
  }
  readOptional(
    selection,
    "switch_yaw_dead_zone_deg",
    config.switch_yaw_dead_zone);
  readOptional(
    selection,
    "switch_pitch_dead_zone_deg",
    config.switch_pitch_dead_zone);
  readOptional(
    selection, "score_switch_threshold", config.score_switch_threshold);
  readOptional(
    selection,
    "score_switch_stable_frames",
    config.score_switch_stable_frames);
  readOptional(
    selection,
    "rotation_rate_dead_zone_rad_s",
    config.rotation_rate_dead_zone);
  readOptional(selection, "lock_stable_frames", config.lock_stable_frames);
  readOptional(selection, "max_lost_frames", config.max_lost_frames);
  readOptional(
    selection, "aim_cost_good_angle_deg", config.aim_cost_good_angle);
  readOptional(
    selection, "aim_cost_bad_angle_deg", config.aim_cost_bad_angle);
  readOptional(
    selection, "normal_enter_angle_deg", config.normal_enter_angle);
  readOptional(
    selection, "normal_leave_angle_deg", config.normal_leave_angle);
  readOptional(
    selection, "outpost_enter_angle_deg", config.outpost_enter_angle);
  readOptional(
    selection, "outpost_leave_angle_deg", config.outpost_leave_angle);
  readOptional(
    selection, "facing_angle_good_deg", tuning.facing_angle_good);
  readOptional(
    selection, "facing_angle_bad_deg", tuning.facing_angle_bad);

  const YAML::Node score_weights = selection["score_weights"];
  readOptional(
    score_weights, "facing", tuning.armor_score_weights.facing_weight);
  readOptional(
    score_weights, "window", tuning.armor_score_weights.window_weight);
  readOptional(
    score_weights, "aim_cost", tuning.armor_score_weights.aim_cost_weight);

  const YAML::Node in_plate = root["in_plate_aim"];
  auto& aim = config.in_plate_aim;
  readOptional(in_plate, "enable", aim.enable);
  readOptional(in_plate, "small_width_m", aim.small_width);
  readOptional(in_plate, "large_width_m", aim.large_width);
  readOptional(in_plate, "height_m", aim.height);
  readOptional(in_plate, "hit_margin_ratio", aim.hit_margin_ratio);
  readOptional(in_plate, "aim_margin_ratio", aim.aim_margin_ratio);
  readOptional(in_plate, "edge_margin_m", aim.edge_margin);
  readOptional(in_plate, "uncertainty_sigma", aim.uncertainty_sigma);
  readOptional(in_plate, "lookahead_s", aim.lookahead);
  readOptional(in_plate, "max_speed_mps", aim.max_speed);
  readOptional(in_plate, "max_acceleration_mps2", aim.max_acceleration);
  readOptional(in_plate, "response_time_s", aim.response_time);
  readOptional(in_plate, "direction_enter_rate_rad_s", aim.direction_enter_rate);
  readOptional(in_plate, "direction_exit_rate_rad_s", aim.direction_exit_rate);
  readOptional(in_plate, "warmup_frames", aim.warmup_frames);
  readOptional(in_plate ? in_plate["outpost"] : YAML::Node{}, "prefer_common_height", aim.outpost_common_height);
  if (in_plate && in_plate["mode"]) {
    const auto mode = in_plate["mode"].as<std::string>();
    if (mode == "center") aim.mode = InPlateAimMode::Center;
    else if (mode == "fixed_diagonal") aim.mode = InPlateAimMode::FixedDiagonal;
    else if (mode == "independent") aim.mode = InPlateAimMode::Independent;
    else if (mode == "mpc") aim.mode = InPlateAimMode::Mpc;
    else throw std::invalid_argument("unknown in_plate_aim.mode: " + mode);
  }

  const YAML::Node mpc = root["mpc"];
  readOptional(mpc, "enable", config.enable_mpc);
  readOptional(mpc, "max_iterations", config.mpc_max_iterations);
  readOptional(mpc, "region_max_iterations", config.mpc_region_max_iterations);
  readOptional(mpc, "admm_rho", config.mpc_admm_rho);
  readOptional(mpc, "primal_tolerance", config.mpc_primal_tolerance);
  readOptional(mpc, "dual_tolerance", config.mpc_dual_tolerance);
  readOptional(mpc, "closed_loop", config.mpc_closed_loop);
  readOptional(mpc, "initial_angle_weight", config.mpc_initial_angle_weight);
  readOptional(mpc, "initial_velocity_weight", config.mpc_initial_velocity_weight);

  const YAML::Node yaw = mpc["yaw"];
  readOptional(yaw, "angle_weight", config.yaw_angle_weight);
  readOptional(yaw, "velocity_weight", config.yaw_velocity_weight);
  readOptional(
    yaw, "acceleration_weight", config.yaw_acceleration_weight);
  readOptional(
    yaw, "min_acceleration_rad_s2", config.min_yaw_acceleration);
  readOptional(
    yaw, "max_acceleration_rad_s2", config.max_yaw_acceleration);

  const YAML::Node pitch = mpc["pitch"];
  readOptional(pitch, "angle_weight", config.pitch_angle_weight);
  readOptional(pitch, "velocity_weight", config.pitch_velocity_weight);
  readOptional(
    pitch, "acceleration_weight", config.pitch_acceleration_weight);
  readOptional(
    pitch, "min_acceleration_rad_s2", config.min_pitch_acceleration);
  readOptional(
    pitch, "max_acceleration_rad_s2", config.max_pitch_acceleration);

  validatePlannerTuning(tuning);
  return tuning;
}

}  // namespace L4Planning
