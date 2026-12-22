#include "l3_planning/armor_candidate_generator.hpp"

#include "sensor/serial/robot_state.hpp"
#include "l2_estimation/armor/vehicle_model.hpp"
#include "l2_estimation/target_state.hpp"
#include "l3_planning/ballistic_solver.hpp"
#include "l3_planning/planner.hpp"
#include "l3_planning/predictor.hpp"
#include "l3_planning/in_plate_aim.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <utility>

namespace L4Planning {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int kOutpostRobotId = 6;
constexpr double kEnteringSelectionLeadAngle = 10.0 * kPi / 180.0;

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

[[nodiscard]] const ArmorPose* findArmor(
  const PredictionResult& prediction,
  int armor_id) noexcept
{
  const auto iterator = std::find_if(
    prediction.armor_candidates.begin(),
    prediction.armor_candidates.end(),
    [armor_id](const ArmorPose& armor) {
      return armor.armor_id == armor_id;
    });
  return iterator == prediction.armor_candidates.end() ? nullptr : &*iterator;
}

[[nodiscard]] double smoothstep(double value) noexcept
{
  const double x = std::clamp(value, 0.0, 1.0);
  return x * x * (3.0 - 2.0 * x);
}

[[nodiscard]] double armorRadiusFor(
  const L3Estimation::TargetState& vehicle,
  int armor_id) noexcept
{
  if (vehicle.filter_state && vehicle.filter_state->initialized()
      && vehicle.filter_state->armor_num() == vehicle.armor_count) {
    return L3Estimation::VehicleModel::armorRadius<double>(
      vehicle.filter_state->rawState().data(),
      armor_id,
      vehicle.armor_count,
      vehicle.filter_state->name);
  }
  const auto name = static_cast<L3Estimation::ArmorName>(vehicle.robot_id);
  if (L3Estimation::VehicleModel::isBase(name)) {
    return 0.0;
  }
  const bool second_group = vehicle.armor_count == 4 && armor_id % 2 != 0;
  return vehicle.radius + (second_group ? vehicle.radius_offset : 0.0);
}

[[nodiscard]] double centerWindowLimitRad(
  const ArmorPose& armor,
  double radius,
  const PlannerConfig& config) noexcept
{
  const auto& aim_cfg = config.in_plate_aim;
  const double armor_width = armor.armor_type == ArmorType::Large
    ? aim_cfg.large_width
    : aim_cfg.small_width;
  const double radius_deduction =
    0.5 * config.bullet_diameter * config.bullet_radius_margin_scale;
  const double half_w_eff = std::max(
    0.0, 0.5 * armor_width * aim_cfg.hit_margin_ratio - radius_deduction);
  if (half_w_eff <= 0.0) {
    return 0.0;
  }
  const double geom_angle = radius > 1e-4
    ? std::atan2(half_w_eff, radius)
    : 0.5 * kPi;
  const double max_angle = config.center_aim.max_center_angle_deg * kPi / 180.0;
  if (max_angle > 0.0) {
    return config.center_aim.use_ballistic_plate_hit_gate
      ? max_angle
      : std::min(max_angle, geom_angle);
  }
  return geom_angle;
}

[[nodiscard]] const ArmorPose* selectCenterReferenceArmor(
  const PredictionResult& prediction,
  const Eigen::Vector3d& barrel_translation,
  const PlannerConfig& config,
  double wait_phase_rad,
  double& out_target_yaw,
  double& out_relative_yaw_rate) noexcept
{
  const auto& vehicle = prediction.predicted_vehicle;
  const Eigen::Vector3d center_barrel = vehicle.center + barrel_translation;
  const double horiz_sq =
    center_barrel.x() * center_barrel.x() + center_barrel.y() * center_barrel.y();
  if (!center_barrel.allFinite() || horiz_sq <= 1e-8) {
    return nullptr;
  }
  const double center_yaw = std::atan2(center_barrel.y(), center_barrel.x());
  const double center_bearing_rate =
    (center_barrel.x() * vehicle.velocity.y()
     - center_barrel.y() * vehicle.velocity.x())
    / horiz_sq;
  out_relative_yaw_rate = vehicle.yaw_rate - center_bearing_rate;
  const bool rotating =
    std::abs(out_relative_yaw_rate) > config.rotation_rate_dead_zone;
  const double dir = out_relative_yaw_rate > 0.0 ? 1.0 : -1.0;
  out_target_yaw = rotating
    ? normalizeAngle(center_yaw + dir * wait_phase_rad)
    : center_yaw;

  const ArmorPose* best_in_window = nullptr;
  double best_in_window_abs = std::numeric_limits<double>::infinity();
  const ArmorPose* best_incoming = nullptr;
  double best_incoming_phase = -std::numeric_limits<double>::infinity();
  const ArmorPose* best_closest = nullptr;
  double best_closest_abs = std::numeric_limits<double>::infinity();

  for (const auto& armor : prediction.armor_candidates) {
    if (!armor.valid) {
      continue;
    }
    const double delta = normalizeAngle(armor.yaw_world - out_target_yaw);
    const double abs_delta = std::abs(delta);
    const double radius = armorRadiusFor(vehicle, armor.armor_id);
    const double limit = centerWindowLimitRad(armor, radius, config);
    if (abs_delta <= limit && abs_delta < best_in_window_abs) {
      best_in_window_abs = abs_delta;
      best_in_window = &armor;
    }
    if (rotating) {
      const double phase = normalizeAngle(dir * delta);
      if (phase < 0.0 && phase > best_incoming_phase) {
        best_incoming_phase = phase;
        best_incoming = &armor;
      }
    }
    if (abs_delta < best_closest_abs) {
      best_closest_abs = abs_delta;
      best_closest = &armor;
    }
  }
  if (best_in_window != nullptr) {
    return best_in_window;
  }
  if (best_incoming != nullptr) {
    return best_incoming;
  }
  return best_closest;
}

[[nodiscard]] std::optional<Eigen::Vector3d> computeCenterVirtualPoint(
  const PredictionResult& prediction,
  const ArmorPose& ref_armor,
  double center_yaw,
  const Eigen::Vector3d& barrel_translation) noexcept
{
  const auto& vehicle = prediction.predicted_vehicle;
  const Eigen::Vector3d& center_world = vehicle.center;
  const double radius = armorRadiusFor(vehicle, ref_armor.armor_id);
  const double center_horiz = (center_world + barrel_translation).head<2>().norm();
  if (!std::isfinite(radius) || radius < 0.0 || !std::isfinite(center_horiz)
      || center_horiz <= radius + 0.05) {
    return std::nullopt;
  }
  if (radius <= 1e-6) {
    return ref_armor.position_world;
  }
  if (vehicle.filter_state && vehicle.filter_state->initialized()
      && vehicle.filter_state->armor_num() == vehicle.armor_count) {
    namespace VM = L3Estimation::VehicleModel;
    const auto& filter = *vehicle.filter_state;
    const Eigen::Matrix3d R_veh = VM::vehicleRotation<double>(
      filter.rawState().data(), filter.name);
    const Eigen::Vector3d local = R_veh.transpose() * (ref_armor.position_world - center_world);
    const double r_local = std::hypot(local.x(), local.y());
    const double dz_local = local.z();
    if (r_local <= 1e-6) {
      return center_world + R_veh.col(2) * dz_local;
    }
    // 将车心指向枪口的水平方向投影到车体 XY 平面，得到对车体自转角完全不变的正前缘三维点。
    const Eigen::Vector2d front_world_xy{-std::cos(center_yaw), -std::sin(center_yaw)};
    const Eigen::Vector2d front_body_xy{
      R_veh.col(0).head<2>().dot(front_world_xy),
      R_veh.col(1).head<2>().dot(front_world_xy)};
    const double front_norm = front_body_xy.norm();
    if (std::isfinite(front_norm) && front_norm > 1e-6) {
      const Eigen::Vector2d e_front = front_body_xy / front_norm;
      const Eigen::Vector3d point =
        center_world + R_veh * Eigen::Vector3d{r_local * e_front.x(), r_local * e_front.y(), dz_local};
      if (point.allFinite()) {
        return point;
      }
    }
  }
  const double dz = vehicle.armorHeightOffset(ref_armor.armor_id);
  const Eigen::Vector3d point{
    center_world.x() - radius * std::cos(center_yaw),
    center_world.y() - radius * std::sin(center_yaw),
    center_world.z() + dz};
  return point.allFinite() ? std::optional<Eigen::Vector3d>{point} : std::nullopt;
}

}  // namespace

std::optional<std::vector<ArmorCandidate>> generateArmorCandidates(
  const L3Estimation::TargetState& target_state,
  const L1Sensor::RobotState& robot_state,
  const PlannerContext& context,
  TimePoint fire_time,
  const InPlateAimState& aim_state,
  std::optional<int> only_armor_id,
  std::optional<Eigen::Vector2d> fixed_aim_offset,
  const ArmorCandidate* initial_candidate)
{
  const PlannerConfig& config = context.config;
  if (fixed_aim_offset && !fixed_aim_offset->allFinite()) return std::nullopt;
  const auto query_aim = [&](const PredictionResult& prediction, const ArmorPose& armor) {
    auto aim = queryInPlateAim(prediction, armor, aim_state, fire_time,
      robot_state.rpy.yaw, config.in_plate_aim, -context.T_barrel_world.translation());
    if (aim.valid && fixed_aim_offset && config.in_plate_aim.enable
        && config.in_plate_aim.mode != InPlateAimMode::Center) {
      aim.offset = fixed_aim_offset->cwiseMax(-aim.limits).cwiseMin(aim.limits);
      aim.velocity.setZero();
      aim.position_world = armor.position_world + armor.rotation_world.rightCols<2>() * aim.offset;
    }
    return aim;
  };
  const double fly_time_tolerance =
    std::chrono::duration<double>(config.fly_time_tolerance).count();
  const double angle_tolerance = config.angle_tolerance;
  const int max_iterations = std::max(1, config.max_iterations);

  const auto world_to_barrel =
    [&context](const Eigen::Vector3d& position_world) {
      return position_world + context.T_barrel_world.translation();
    };

  Predictor predictor;
  BallisticSolver ballistic_solver;
  // Independent/FixedDiagonal 模式的 queryInPlateAim 需要相邻板高度，其余模式单板预测即可。
  const bool single_plate_query =
    !config.in_plate_aim.enable
    || config.in_plate_aim.mode == InPlateAimMode::Center
    || config.in_plate_aim.mode == InPlateAimMode::Mpc;
  // 先把目标状态推进到预计出膛时刻，再从同一发射状态分别预测各装甲板。
  const PredictionResult launch_prediction =
    predictor.predictAt(target_state, fire_time, only_armor_id);
  if (!launch_prediction.valid) {
    return std::nullopt;
  }
  const L3Estimation::TargetState& launch_state =
    launch_prediction.predicted_vehicle;
  const auto solve_ballistic =
    [&ballistic_solver, &robot_state, &config](
      const Eigen::Vector3d& position_barrel, std::optional<double> initial_pitch) {
      BallisticRequest request;
      request.target_position_barrel = position_barrel;
      request.bullet_speed = robot_state.bullet_speed;
      request.gravity = config.gravity;
      request.enable_air_resistance = config.enable_air_resistance;
      request.linear_drag_coefficient = config.linear_drag_coefficient;
      request.quadratic_drag_coefficient = config.quadratic_drag_coefficient;
      request.muzzle_offset_barrel = config.muzzle_offset_barrel;
      request.initial_pitch = initial_pitch;
      return ballistic_solver.solve(request);
    };

  std::vector<ArmorCandidate> candidates;
  candidates.reserve(static_cast<std::size_t>(target_state.armor_count));

  for (int armor_id = 0; armor_id < target_state.armor_count; ++armor_id) {
    if (only_armor_id && *only_armor_id != armor_id) continue;
    ArmorCandidate candidate;
    const bool seed_valid = initial_candidate && initial_candidate->armor.robot_id == target_state.robot_id
      && initial_candidate->armor.armor_id == armor_id && initial_candidate->ballistic.valid
      && std::isfinite(initial_candidate->ballistic.fly_time) && initial_candidate->ballistic.fly_time > 0.0
      && std::isfinite(initial_candidate->ballistic.pitch);
    // 初值仅来自本次参考的同目标、同实体板；种子未收敛时完整重试冷启动路径。
    for (int attempt = 0; attempt < (seed_valid ? 2 : 1); ++attempt) {
      candidate = {};
      const bool use_seed = seed_valid && attempt == 0;
      double current_fly_time = use_seed ? initial_candidate->ballistic.fly_time : 0.0;
      std::optional<double> pitch_hint = use_seed
        ? std::optional<double>{initial_candidate->ballistic.pitch} : std::nullopt;
      Eigen::Vector3d previous_position =
        Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN());
      double previous_yaw = std::numeric_limits<double>::quiet_NaN();
      double previous_pitch = std::numeric_limits<double>::quiet_NaN();
      double prev_input_time = std::numeric_limits<double>::quiet_NaN();
      double prev_output_time = std::numeric_limits<double>::quiet_NaN();

      for (int iteration = 1; iteration <= max_iterations; ++iteration) {
        const TimePoint impact_time =
          addSeconds(fire_time, current_fly_time);
        const std::optional<int> predict_armor =
          single_plate_query ? std::optional<int>{armor_id} : std::nullopt;
        const PredictionResult prediction =
          predictor.predictAt(launch_state, impact_time, predict_armor);
        if (!prediction.valid) {
          break;
        }

        const ArmorPose* armor = findArmor(prediction, armor_id);
        if (armor == nullptr || !armor->valid) {
          break;
        }

        const InPlateAimPoint aim = query_aim(prediction, *armor);
        if (!aim.valid) break;
        const Eigen::Vector3d position_barrel = world_to_barrel(aim.position_world);
        const BallisticSolution ballistic = solve_ballistic(position_barrel, pitch_hint);

        candidate.armor = *armor;
        candidate.aim = aim;
        candidate.ballistic = ballistic;
        candidate.impact_time = impact_time;
        candidate.iteration_count = iteration;
        if (!ballistic.valid) {
          break;
        }
        pitch_hint = ballistic.pitch;
        candidate.fly_time_error =
          std::abs(ballistic.fly_time - current_fly_time);
        const bool has_previous = previous_position.allFinite();
        candidate.position_error =
          has_previous
            ? (aim.position_world - previous_position).norm()
            : std::numeric_limits<double>::infinity();
        const double yaw_error =
          has_previous
            ? normalizeAngle(ballistic.yaw - previous_yaw)
            : std::numeric_limits<double>::infinity();
        const double pitch_error =
          has_previous
            ? ballistic.pitch - previous_pitch
            : std::numeric_limits<double>::infinity();
        candidate.angle_error =
          has_previous
            ? std::hypot(yaw_error, pitch_error)
            : std::numeric_limits<double>::infinity();

        const bool time_converged =
          candidate.fly_time_error <= fly_time_tolerance;
        const bool position_converged =
          has_previous && candidate.position_error <= config.position_tolerance;
        const bool angle_converged =
          angle_tolerance > 0.0
          && has_previous
          && candidate.angle_error <= angle_tolerance;
        if (time_converged && (position_converged || angle_converged)) {
          candidate.converged = true;
          break;
        }

        // 割线加速不动点迭代 t = f(t)：利用前后两次斜率将线性收敛提升为超线性收敛，
        // 斜率异常时安全回退到直接迭代 t_next = f(t)。
        double next_fly_time = ballistic.fly_time;
        if (std::isfinite(prev_input_time) && std::isfinite(prev_output_time)) {
          const double dt_in = current_fly_time - prev_input_time;
          if (std::abs(dt_in) > 1e-7) {
            const double slope = (ballistic.fly_time - prev_output_time) / dt_in;
            if (std::isfinite(slope) && std::abs(slope) < 0.7) {
              const double secant =
                current_fly_time - (ballistic.fly_time - current_fly_time) / (slope - 1.0);
              if (std::isfinite(secant) && secant > 0.0
                  && secant < 2.0 * ballistic.fly_time + 0.05) {
                next_fly_time = secant;
              }
            }
          }
        }
        prev_input_time = current_fly_time;
        prev_output_time = ballistic.fly_time;
        previous_position = aim.position_world;
        previous_yaw = ballistic.yaw;
        previous_pitch = ballistic.pitch;
        current_fly_time = next_fly_time;
      }

      const bool tightly_converged = candidate.converged
        && candidate.fly_time_error <= 0.25 * fly_time_tolerance
        && (candidate.position_error <= 0.25 * config.position_tolerance
            || (angle_tolerance > 0.0 && candidate.angle_error <= 0.25 * angle_tolerance));
      if (candidate.converged && !tightly_converged) {
        // 用收敛后的飞行时间再更新一次最终位姿和弹道，保持二者一致。
        const TimePoint final_impact_time =
          addSeconds(fire_time, candidate.ballistic.fly_time);
        const std::optional<int> final_predict_armor =
          single_plate_query ? std::optional<int>{armor_id} : std::nullopt;
        const PredictionResult final_prediction =
          predictor.predictAt(launch_state, final_impact_time, final_predict_armor);
        const ArmorPose* final_armor = findArmor(final_prediction, armor_id);
        if (final_prediction.valid
            && final_armor != nullptr
            && final_armor->valid) {
          const InPlateAimPoint final_aim = query_aim(final_prediction, *final_armor);
          const Eigen::Vector3d final_position_barrel =
            world_to_barrel(final_aim.position_world);
          const BallisticSolution final_ballistic =
            solve_ballistic(final_position_barrel, candidate.ballistic.pitch);
          if (final_ballistic.valid && final_aim.valid) {
            const double final_yaw_error = normalizeAngle(
              final_ballistic.yaw - candidate.ballistic.yaw);
            const double final_pitch_error =
              final_ballistic.pitch - candidate.ballistic.pitch;
            candidate.position_error =
              (final_aim.position_world - candidate.aim.position_world).norm();
            candidate.fly_time_error =
              std::abs(final_ballistic.fly_time - candidate.ballistic.fly_time);
            candidate.angle_error =
              std::hypot(final_yaw_error, final_pitch_error);
            candidate.armor = *final_armor;
            candidate.aim = final_aim;
            candidate.ballistic = final_ballistic;
            candidate.impact_time = final_impact_time;

            const bool final_time_converged =
              candidate.fly_time_error <= fly_time_tolerance;
            const bool final_position_converged =
              candidate.position_error <= config.position_tolerance;
            const bool final_angle_converged =
              angle_tolerance > 0.0
              && candidate.angle_error <= angle_tolerance;
            candidate.converged =
              final_time_converged
              && (final_position_converged || final_angle_converged);
          } else {
            candidate.converged = false;
          }
        } else {
          candidate.converged = false;
        }
      }

      if (candidate.converged) break;
    }

    if (candidate.armor.valid) {
      const double prediction_dt = std::chrono::duration<double>(
        candidate.impact_time - target_state.timestamp).count();
      const Eigen::Vector3d predicted_center =
        target_state.center + target_state.velocity * prediction_dt;
      const double center_yaw = std::atan2(
        predicted_center.y(), predicted_center.x());
      candidate.delta_angle =
        normalizeAngle(candidate.armor.yaw_world - center_yaw);

      const double enter_angle_degree =
        target_state.robot_id == kOutpostRobotId
          ? config.outpost_enter_angle
          : config.normal_enter_angle;
      const double leave_angle_degree =
        target_state.robot_id == kOutpostRobotId
          ? config.outpost_leave_angle
          : config.normal_leave_angle;
      const double horizontal_distance_squared =
        predicted_center.x() * predicted_center.x()
        + predicted_center.y() * predicted_center.y();
      const double center_bearing_rate =
        horizontal_distance_squared > 1e-12
          ? (predicted_center.x() * target_state.velocity.y()
             - predicted_center.y() * target_state.velocity.x())
              / horizontal_distance_squared
          : 0.0;
      candidate.relative_yaw_rate =
        target_state.yaw_rate - center_bearing_rate;
      const double enter_angle = context.dynamic_window && context.dynamic_window->active
        ? context.dynamic_window->enter_angle_rad : enter_angle_degree * kPi / 180.0;
      const double leave_angle = context.dynamic_window && context.dynamic_window->active
        ? context.dynamic_window->leave_angle_rad : leave_angle_degree * kPi / 180.0;

      double window_quality = 0.0;
      if (!context.hold_armor && std::abs(candidate.relative_yaw_rate)
          > config.rotation_rate_dead_zone) {
        const double rotation_direction =
          candidate.relative_yaw_rate > 0.0 ? 1.0 : -1.0;
        candidate.phase_angle = normalizeAngle(
          rotation_direction * candidate.delta_angle);
        candidate.within_selection_window =
          candidate.phase_angle >= -enter_angle
          && candidate.phase_angle <= leave_angle;
        candidate.within_firing_window = candidate.within_selection_window;
        candidate.entering_selection_window =
          candidate.phase_angle
            >= -(enter_angle + kEnteringSelectionLeadAngle)
          && candidate.phase_angle < -enter_angle;
        candidate.remaining_window_time =
          candidate.within_selection_window
            ? std::max(
                0.0,
                (leave_angle - candidate.phase_angle)
                  / std::abs(candidate.relative_yaw_rate))
            : 0.0;
        const double normalized_window_progress =
          (candidate.phase_angle + enter_angle)
          / (enter_angle + leave_angle);
        window_quality =
          candidate.within_selection_window
            ? 1.0 - smoothstep(normalized_window_progress)
            : 0.0;
      } else {
        candidate.phase_angle = std::abs(candidate.delta_angle);
        // 窗口仍在从窄窗恢复时，按静止目标的几何可见范围选择实体板。
        const double visible_angle = context.hold_armor
          ? enter_angle_degree * kPi / 180.0 : enter_angle;
        candidate.within_selection_window = candidate.phase_angle <= visible_angle;
        candidate.within_firing_window =
          candidate.within_selection_window && candidate.phase_angle <= enter_angle;
        candidate.entering_selection_window = false;
        candidate.remaining_window_time =
          candidate.within_selection_window
            ? std::numeric_limits<double>::infinity()
            : 0.0;
        window_quality = candidate.within_selection_window ? 1.0 : 0.0;
      }

      const double facing_angle_good =
        context.facing_angle_good * kPi / 180.0;
      const double facing_angle_bad =
        context.facing_angle_bad * kPi / 180.0;
      const double normalized_facing_angle =
        (std::abs(candidate.delta_angle) - facing_angle_good)
        / (facing_angle_bad - facing_angle_good);
      const double facing_quality =
        1.0 - smoothstep(normalized_facing_angle);
      candidate.aim_yaw_error = std::abs(normalizeAngle(
        candidate.ballistic.yaw - robot_state.rpy.yaw));
      // 弹道 pitch 向上为正，下位机右手系 Ry pitch 向下为正。
      candidate.aim_pitch_error =
        std::abs(candidate.ballistic.pitch + robot_state.rpy.pitch);
      candidate.aim_yaw_slack = 0.0;
      candidate.aim_pitch_slack = 0.0;
      if (config.in_plate_aim.enable && config.in_plate_aim.mode == InPlateAimMode::Mpc
          && candidate.aim.valid && candidate.aim.limits.maxCoeff() > 1e-6) {
        const Eigen::Vector3d pb = world_to_barrel(candidate.aim.position_world);
        const double horiz = std::hypot(pb.x(), pb.y());
        const double slant = pb.norm();
        if (horiz > 1e-3 && slant > 1e-3) {
          const Eigen::Vector3d e_u = candidate.armor.rotation_world.col(1);
          const Eigen::Vector3d e_v = candidate.armor.rotation_world.col(2);
          const Eigen::Vector3d yaw_dir(-pb.y() / horiz, pb.x() / horiz, 0.0);
          const double yaw_reach =
            std::abs(yaw_dir.dot(e_u)) * candidate.aim.limits.x() +
            std::abs(yaw_dir.dot(e_v)) * candidate.aim.limits.y();
          const double pitch_reach =
            std::abs(e_u.z()) * candidate.aim.limits.x() +
            std::abs(e_v.z()) * candidate.aim.limits.y();
          candidate.aim_yaw_slack = std::atan2(yaw_reach, horiz);
          candidate.aim_pitch_slack = std::atan2(pitch_reach, slant);
        }
      }
      candidate.aim_angle_error =
        std::hypot(candidate.aim_yaw_error, candidate.aim_pitch_error);
      const double aim_cost_good_angle =
        config.aim_cost_good_angle * kPi / 180.0;
      const double aim_cost_bad_angle =
        config.aim_cost_bad_angle * kPi / 180.0;
      const double normalized_aim_cost =
        (candidate.aim_angle_error - aim_cost_good_angle)
        / (aim_cost_bad_angle - aim_cost_good_angle);
      const double aim_cost_quality =
        1.0 - smoothstep(normalized_aim_cost);

      candidate.score.components.Q_facing = facing_quality;
      candidate.score.components.Q_window = window_quality;
      candidate.score.components.Q_aim_cost = aim_cost_quality;
      candidate.score.hard_conditions.identity_consistent =
        candidate.armor.robot_id == target_state.robot_id;
      candidate.score.hard_conditions.stable_tracking =
        target_state.covariance.allFinite();
      candidate.score.hard_conditions.prediction_valid =
        candidate.armor.valid;
      candidate.score.hard_conditions.within_selection_window =
        candidate.within_selection_window;
      candidate.score.hard_conditions.within_firing_window =
        candidate.within_firing_window;
      candidate.score.hard_conditions.ballistic_valid =
        candidate.ballistic.valid;
      candidate.score.hard_conditions.iteration_converged =
        candidate.converged;
      const auto& hard = candidate.score.hard_conditions;
      candidate.valid =
        hard.identity_consistent
        && hard.stable_tracking
        && hard.prediction_valid
        && hard.ballistic_valid
        && hard.iteration_converged;
      const ArmorScoreWeights& weights = context.armor_score_weights;
      candidate.score.quality =
        weights.facing_weight * candidate.score.components.Q_facing
        + weights.window_weight * candidate.score.components.Q_window
        + weights.aim_cost_weight * candidate.score.components.Q_aim_cost;
    }

    candidates.push_back(candidate);
  }

  return candidates;
}

std::optional<CenterAimCandidate> generateCenterAimCandidate(
  const L3Estimation::TargetState& target_state,
  const L1Sensor::RobotState& robot_state,
  const PlannerContext& context,
  TimePoint fire_time,
  const ArmorCandidate* initial_candidate,
  double wait_phase_rad)
{
  const PlannerConfig& config = context.config;
  const double fly_time_tolerance =
    std::chrono::duration<double>(config.fly_time_tolerance).count();
  const double angle_tolerance = config.angle_tolerance;
  const int max_iterations = std::max(1, config.max_iterations);
  const Eigen::Vector3d barrel_translation = context.T_barrel_world.translation();

  const auto world_to_barrel =
    [&barrel_translation](const Eigen::Vector3d& position_world) {
      return position_world + barrel_translation;
    };

  Predictor predictor;
  BallisticSolver ballistic_solver;
  const PredictionResult launch_prediction =
    predictor.predictAt(target_state, fire_time);
  if (!launch_prediction.valid) {
    return std::nullopt;
  }
  const L3Estimation::TargetState& launch_state =
    launch_prediction.predicted_vehicle;

  const auto make_ballistic_request =
    [&robot_state, &config](
      const Eigen::Vector3d& position_barrel,
      std::optional<double> initial_pitch) {
      BallisticRequest request;
      request.target_position_barrel = position_barrel;
      request.bullet_speed = robot_state.bullet_speed;
      request.gravity = config.gravity;
      request.enable_air_resistance = config.enable_air_resistance;
      request.linear_drag_coefficient = config.linear_drag_coefficient;
      request.quadratic_drag_coefficient = config.quadratic_drag_coefficient;
      request.muzzle_offset_barrel = config.muzzle_offset_barrel;
      request.initial_pitch = initial_pitch;
      return request;
    };

  double seed_fly_time = 0.0;
  std::optional<double> seed_pitch;
  if (initial_candidate && initial_candidate->armor.robot_id == target_state.robot_id
      && initial_candidate->ballistic.valid
      && std::isfinite(initial_candidate->ballistic.fly_time)
      && initial_candidate->ballistic.fly_time > 0.0
      && std::isfinite(initial_candidate->ballistic.pitch)) {
    seed_fly_time = initial_candidate->ballistic.fly_time;
    seed_pitch = initial_candidate->ballistic.pitch;
  } else {
    const Eigen::Vector3d launch_center_barrel = world_to_barrel(launch_state.center);
    const double launch_horiz = launch_center_barrel.head<2>().norm();
    if (std::isfinite(launch_horiz) && launch_horiz > 1e-4) {
      const double approx_radius = std::min(launch_state.radius, std::max(0.0, launch_horiz - 0.1));
      const double launch_yaw = std::atan2(launch_center_barrel.y(), launch_center_barrel.x());
      const Eigen::Vector3d approx_point{
        launch_center_barrel.x() - approx_radius * std::cos(launch_yaw),
        launch_center_barrel.y() - approx_radius * std::sin(launch_yaw),
        launch_center_barrel.z()};
      const auto init_ballistic =
        ballistic_solver.solve(make_ballistic_request(approx_point, std::nullopt));
      if (init_ballistic.valid) {
        seed_fly_time = init_ballistic.fly_time;
        seed_pitch = init_ballistic.pitch;
      }
    }
  }

  double init_center_yaw = 0.0;
  double init_relative_yaw_rate = 0.0;
  PredictionResult init_prediction =
    predictor.predictAt(launch_state, addSeconds(fire_time, seed_fly_time));
  if (!init_prediction.valid) {
    return std::nullopt;
  }
  const ArmorPose* init_ref = selectCenterReferenceArmor(
    init_prediction, barrel_translation, config, wait_phase_rad, init_center_yaw, init_relative_yaw_rate);
  if (init_ref == nullptr) {
    return std::nullopt;
  }

  int ref_armor_id = init_ref->armor_id;
  CenterAimCandidate result;
  PredictionResult final_prediction;
  double final_center_yaw = init_center_yaw;
  double final_relative_yaw_rate = init_relative_yaw_rate;

  for (int ref_pass = 0; ref_pass < 2; ++ref_pass) {
    ArmorCandidate candidate;
    PredictionResult pass_prediction;
    double pass_center_yaw = 0.0;
    double pass_relative_yaw_rate = 0.0;

    double current_fly_time = seed_fly_time;
    std::optional<double> pitch_hint = seed_pitch;
    Eigen::Vector3d previous_position =
      Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN());
    double previous_yaw = std::numeric_limits<double>::quiet_NaN();
    double previous_pitch = std::numeric_limits<double>::quiet_NaN();
    double prev_input_time = std::numeric_limits<double>::quiet_NaN();
    double prev_output_time = std::numeric_limits<double>::quiet_NaN();

    for (int iteration = 1; iteration <= max_iterations; ++iteration) {
      const TimePoint impact_time = addSeconds(fire_time, current_fly_time);
      // 初次迭代和选参考板使用相同的命中时刻。
      auto prediction = ref_pass == 0 && iteration == 1
        ? std::move(init_prediction)
        : predictor.predictAt(launch_state, impact_time, ref_armor_id);
      if (!prediction.valid) {
        break;
      }
      const ArmorPose* armor = findArmor(prediction, ref_armor_id);
      if (armor == nullptr || !armor->valid) {
        break;
      }
      const Eigen::Vector3d center_barrel = world_to_barrel(prediction.predicted_vehicle.center);
      const double horiz_sq =
        center_barrel.x() * center_barrel.x() + center_barrel.y() * center_barrel.y();
      if (!center_barrel.allFinite() || horiz_sq <= 1e-8) {
        break;
      }
      const double center_yaw = std::atan2(center_barrel.y(), center_barrel.x());
      const double center_bearing_rate =
        (center_barrel.x() * prediction.predicted_vehicle.velocity.y()
         - center_barrel.y() * prediction.predicted_vehicle.velocity.x())
        / horiz_sq;
      const double rel_rate = prediction.predicted_vehicle.yaw_rate - center_bearing_rate;
      const bool rot = std::abs(rel_rate) > config.rotation_rate_dead_zone;
      const double target_yaw = rot
        ? normalizeAngle(center_yaw + (rel_rate > 0.0 ? 1.0 : -1.0) * wait_phase_rad)
        : center_yaw;
      const auto virtual_world = computeCenterVirtualPoint(
        prediction, *armor, target_yaw, barrel_translation);
      if (!virtual_world) {
        break;
      }

      const Eigen::Vector3d position_barrel = world_to_barrel(*virtual_world);
      const BallisticSolution ballistic =
        ballistic_solver.solve(make_ballistic_request(position_barrel, pitch_hint));

      InPlateAimPoint aim;
      aim.position_world = *virtual_world;
      aim.valid = true;

      candidate.armor = *armor;
      candidate.aim = aim;
      candidate.ballistic = ballistic;
      candidate.impact_time = impact_time;
      candidate.iteration_count = iteration;
      pass_prediction = std::move(prediction);
      pass_center_yaw = target_yaw;
      pass_relative_yaw_rate = rel_rate;

      if (!ballistic.valid) {
        break;
      }
      pitch_hint = ballistic.pitch;
      candidate.fly_time_error = std::abs(ballistic.fly_time - current_fly_time);
      const bool has_previous = previous_position.allFinite();
      candidate.position_error = has_previous
        ? (*virtual_world - previous_position).norm()
        : std::numeric_limits<double>::infinity();
      const double yaw_error = has_previous
        ? normalizeAngle(ballistic.yaw - previous_yaw)
        : std::numeric_limits<double>::infinity();
      const double pitch_error = has_previous
        ? ballistic.pitch - previous_pitch
        : std::numeric_limits<double>::infinity();
      candidate.angle_error = has_previous
        ? std::hypot(yaw_error, pitch_error)
        : std::numeric_limits<double>::infinity();

      const bool time_converged = candidate.fly_time_error <= fly_time_tolerance;
      const bool position_converged =
        has_previous && candidate.position_error <= config.position_tolerance;
      const bool angle_converged =
        angle_tolerance > 0.0 && has_previous && candidate.angle_error <= angle_tolerance;
      if (time_converged && (position_converged || angle_converged)) {
        candidate.converged = true;
        break;
      }

      double next_fly_time = ballistic.fly_time;
      if (std::isfinite(prev_input_time) && std::isfinite(prev_output_time)) {
        const double dt_in = current_fly_time - prev_input_time;
        if (std::abs(dt_in) > 1e-7) {
          const double slope = (ballistic.fly_time - prev_output_time) / dt_in;
          if (std::isfinite(slope) && std::abs(slope) < 0.7) {
            const double secant =
              current_fly_time - (ballistic.fly_time - current_fly_time) / (slope - 1.0);
            if (std::isfinite(secant) && secant > 0.0
                && secant < 2.0 * ballistic.fly_time + 0.05) {
              next_fly_time = secant;
            }
          }
        }
      }
      prev_input_time = current_fly_time;
      prev_output_time = ballistic.fly_time;
      previous_position = *virtual_world;
      previous_yaw = ballistic.yaw;
      previous_pitch = ballistic.pitch;
      current_fly_time = next_fly_time;
    }

    const bool tightly_converged = candidate.converged
      && candidate.fly_time_error <= 0.25 * fly_time_tolerance
      && (candidate.position_error <= 0.25 * config.position_tolerance
          || (angle_tolerance > 0.0 && candidate.angle_error <= 0.25 * angle_tolerance));
    if (candidate.converged && !tightly_converged) {
      const TimePoint final_impact_time =
        addSeconds(fire_time, candidate.ballistic.fly_time);
      auto polished_prediction =
        predictor.predictAt(launch_state, final_impact_time, ref_armor_id);
      const ArmorPose* polished_armor = findArmor(polished_prediction, ref_armor_id);
      if (polished_prediction.valid && polished_armor != nullptr && polished_armor->valid) {
        const Eigen::Vector3d center_barrel =
          world_to_barrel(polished_prediction.predicted_vehicle.center);
        const double horiz_sq =
          center_barrel.x() * center_barrel.x() + center_barrel.y() * center_barrel.y();
        if (center_barrel.allFinite() && horiz_sq > 1e-8) {
          const double center_yaw = std::atan2(center_barrel.y(), center_barrel.x());
          const double center_bearing_rate =
            (center_barrel.x() * polished_prediction.predicted_vehicle.velocity.y()
             - center_barrel.y() * polished_prediction.predicted_vehicle.velocity.x())
            / horiz_sq;
          const double rel_rate =
            polished_prediction.predicted_vehicle.yaw_rate - center_bearing_rate;
          const bool rot = std::abs(rel_rate) > config.rotation_rate_dead_zone;
          const double target_yaw = rot
            ? normalizeAngle(center_yaw + (rel_rate > 0.0 ? 1.0 : -1.0) * wait_phase_rad)
            : center_yaw;
          const auto virtual_world = computeCenterVirtualPoint(
            polished_prediction, *polished_armor, target_yaw, barrel_translation);
          if (virtual_world) {
            const BallisticSolution polished_ballistic = ballistic_solver.solve(
              make_ballistic_request(world_to_barrel(*virtual_world), candidate.ballistic.pitch));
            if (polished_ballistic.valid) {
              candidate.position_error = (*virtual_world - candidate.aim.position_world).norm();
              candidate.fly_time_error =
                std::abs(polished_ballistic.fly_time - candidate.ballistic.fly_time);
              candidate.angle_error = std::hypot(
                normalizeAngle(polished_ballistic.yaw - candidate.ballistic.yaw),
                polished_ballistic.pitch - candidate.ballistic.pitch);
              candidate.armor = *polished_armor;
              candidate.aim.position_world = *virtual_world;
              candidate.ballistic = polished_ballistic;
              candidate.impact_time = final_impact_time;
              pass_prediction = std::move(polished_prediction);
              pass_center_yaw = target_yaw;
              pass_relative_yaw_rate = rel_rate;
              candidate.converged =
                candidate.fly_time_error <= fly_time_tolerance
                && (candidate.position_error <= config.position_tolerance
                    || (angle_tolerance > 0.0 && candidate.angle_error <= angle_tolerance));
            } else {
              candidate.converged = false;
            }
          } else {
            candidate.converged = false;
          }
        } else {
          candidate.converged = false;
        }
      } else {
        candidate.converged = false;
      }
    }

    result.candidate = candidate;
    final_prediction = std::move(pass_prediction);
    final_center_yaw = pass_center_yaw;
    final_relative_yaw_rate = pass_relative_yaw_rate;
    if (!candidate.converged || !candidate.ballistic.valid) {
      break;
    }

    // 用收敛后的最终命中时刻校验全部装甲板，若刚好跨出边界则对新接替板重算一次。
    auto full_prediction = predictor.predictAt(launch_state, candidate.impact_time);
    if (!full_prediction.valid) {
      break;
    }
    double check_center_yaw = 0.0;
    double check_relative_yaw_rate = 0.0;
    const ArmorPose* check_ref = selectCenterReferenceArmor(
      full_prediction, barrel_translation, config, wait_phase_rad, check_center_yaw, check_relative_yaw_rate);
    if (check_ref == nullptr) {
      break;
    }
    if (check_ref->armor_id == ref_armor_id || ref_pass == 1) {
      result.candidate.armor = *check_ref;
      final_prediction = std::move(full_prediction);
      final_center_yaw = check_center_yaw;
      final_relative_yaw_rate = check_relative_yaw_rate;
      break;
    }
    ref_armor_id = check_ref->armor_id;
    seed_fly_time = candidate.ballistic.fly_time;
    seed_pitch = candidate.ballistic.pitch;
  }

  auto& candidate = result.candidate;
  if (!candidate.armor.valid || !final_prediction.valid) {
    return std::nullopt;
  }

  const auto& vehicle = final_prediction.predicted_vehicle;
  candidate.delta_angle = normalizeAngle(candidate.armor.yaw_world - final_center_yaw);
  candidate.relative_yaw_rate = final_relative_yaw_rate;
  const bool rotating =
    std::abs(candidate.relative_yaw_rate) > config.rotation_rate_dead_zone;
  const double dir = candidate.relative_yaw_rate > 0.0 ? 1.0 : -1.0;
  candidate.aim.direction = rotating ? (dir > 0.0 ? 1 : -1) : 0;
  candidate.phase_angle = rotating
    ? normalizeAngle(dir * candidate.delta_angle)
    : std::abs(candidate.delta_angle);

  const double radius = armorRadiusFor(vehicle, candidate.armor.armor_id);
  const double window_limit = centerWindowLimitRad(candidate.armor, radius, config);
  candidate.within_selection_window = true;
  candidate.within_firing_window = std::abs(candidate.delta_angle) <= window_limit;
  candidate.entering_selection_window = false;
  candidate.remaining_window_time = candidate.within_firing_window
    ? (rotating
         ? std::max(0.0, (window_limit - candidate.phase_angle) / std::abs(candidate.relative_yaw_rate))
         : std::numeric_limits<double>::infinity())
    : 0.0;

  candidate.aim_yaw_error = std::abs(normalizeAngle(
    candidate.ballistic.yaw - robot_state.rpy.yaw));
  candidate.aim_pitch_error =
    std::abs(candidate.ballistic.pitch + robot_state.rpy.pitch);
  candidate.aim_yaw_slack = 0.0;
  candidate.aim_pitch_slack = 0.0;
  candidate.aim_angle_error =
    std::hypot(candidate.aim_yaw_error, candidate.aim_pitch_error);

  candidate.score.hard_conditions.identity_consistent =
    candidate.armor.robot_id == target_state.robot_id;
  candidate.score.hard_conditions.stable_tracking =
    target_state.covariance.allFinite();
  candidate.score.hard_conditions.prediction_valid = candidate.armor.valid;
  candidate.score.hard_conditions.within_selection_window = true;
  candidate.score.hard_conditions.within_firing_window = candidate.within_firing_window;
  candidate.score.hard_conditions.ballistic_valid = candidate.ballistic.valid;
  candidate.score.hard_conditions.iteration_converged = candidate.converged;
  const auto& hard = candidate.score.hard_conditions;
  candidate.valid =
    hard.identity_consistent
    && hard.stable_tracking
    && hard.prediction_valid
    && hard.ballistic_valid
    && hard.iteration_converged;
  candidate.score.components.Q_facing = candidate.within_firing_window ? 1.0 : 0.0;
  candidate.score.components.Q_window = candidate.within_firing_window ? 1.0 : 0.0;
  candidate.score.components.Q_aim_cost = 1.0;
  candidate.score.quality = candidate.valid ? 1.0 : 0.0;

  result.vehicle_center_world = vehicle.center;
  if (candidate.valid && vehicle.velocity.allFinite()) {
    const auto request = make_ballistic_request(
      world_to_barrel(candidate.aim.position_world), candidate.ballistic.pitch);
    const auto jacobian = ballistic_solver.positionJacobian(request, candidate.ballistic);
    if (jacobian.valid) {
      const Eigen::Vector2d rates = jacobian.angles_position * vehicle.velocity;
      if (rates.allFinite()) {
        result.yaw_rate = rates[0];
        result.pitch_rate = rates[1];
      }
    }
  }
  return result;
}

}  // namespace L4Planning
