#include "runtime/gimbal_pose_predictor.hpp"

#include "l3_planning/tiny_mpc.hpp"
#include "l5_telemetry/math.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <utility>

namespace runtime {
namespace {

constexpr double kMaxMeasuredRateRadS = 15.0;
constexpr double kMinDiffDtS = 0.001;
constexpr double kMaxDiffDtS = 0.15;
constexpr double kMaxPitchBiasRad = 1.0 * std::numbers::pi / 180.0;

double elapsedSeconds(
  std::chrono::steady_clock::time_point end,
  std::chrono::steady_clock::time_point begin) noexcept
{
  return std::chrono::duration<double>(end - begin).count();
}

std::chrono::steady_clock::time_point addSeconds(
  std::chrono::steady_clock::time_point base,
  double seconds) noexcept
{
  return base + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                  std::chrono::duration<double>(seconds));
}

bool validAxisCommandFollow(
  double delta_meas,
  double measured_rate,
  double error_rad,
  double idle_check_error_rad) noexcept
{
  if (std::abs(error_rad) <= idle_check_error_rad) {
    return true;
  }
  const double direction = error_rad > 0.0 ? 1.0 : -1.0;
  // 朝着指令方向移动或保持明显运动时认为下位机处于跟随状态。
  return (delta_meas * direction >= 0.001) || (std::abs(measured_rate) >= 0.15);
}

}  // namespace

GimbalPosePredictor::GimbalPosePredictor(GimbalPosePredictorConfig config)
  : config_(std::move(config))
{
  config_.horizon = std::clamp<std::size_t>(config_.horizon, 2, L4Planning::kTinyMpcHorizon);
  config_.max_predict_seconds = std::max(0.0, config_.max_predict_seconds);
  config_.max_command_age_seconds = std::max(0.0, config_.max_command_age_seconds);
}

void GimbalPosePredictor::onMeasurement(
  const Eigen::Quaterniond& q_world_barrel,
  TimePoint timestamp)
{
  if (!q_world_barrel.coeffs().allFinite() || q_world_barrel.squaredNorm() < 1e-12) {
    return;
  }
  const Eigen::Vector3d ypr =
    L6Telemetry::eulers(q_world_barrel.normalized().toRotationMatrix(), 2, 1, 0);
  if (!ypr.allFinite()) {
    return;
  }

  const double yaw = L6Telemetry::limit_rad(ypr[0]);
  // 右手系 Ry pitch 向下为正，预测器内部统一按向上为正计算，输出时再转回 Ry 约定。
  const double pitch_up = -ypr[1];
  const double roll = L6Telemetry::limit_rad(ypr[2]);

  std::lock_guard<std::mutex> lock(mutex_);
  if (has_measurement_ && timestamp <= anchor_time_) {
    return;
  }

  if (has_measurement_) {
    const double dt = elapsedSeconds(timestamp, anchor_time_);
    const double delta_yaw = L6Telemetry::limit_rad(yaw - meas_yaw_rad_);
    const double delta_pitch = pitch_up - meas_pitch_up_rad_;

    if (dt > kMaxDiffDtS) {
      meas_yaw_rate_rad_s_ = 0.0;
      meas_pitch_up_rate_rad_s_ = 0.0;
      yaw_non_responding_count_ = 0;
      pitch_non_responding_count_ = 0;
    } else if (dt >= kMinDiffDtS) {
      const double raw_yaw_rate = std::clamp(
        delta_yaw / dt, -kMaxMeasuredRateRadS, kMaxMeasuredRateRadS);
      const double raw_pitch_rate = std::clamp(
        delta_pitch / dt, -kMaxMeasuredRateRadS, kMaxMeasuredRateRadS);
      const double alpha = dt / (std::max(config_.velocity_filter_tau_s, 1e-4) + dt);
      meas_yaw_rate_rad_s_ = (1.0 - alpha) * meas_yaw_rate_rad_s_ + alpha * raw_yaw_rate;
      meas_pitch_up_rate_rad_s_ = (1.0 - alpha) * meas_pitch_up_rate_rad_s_ + alpha * raw_pitch_rate;

      if (command_.valid && elapsedSeconds(timestamp, command_.issued_at) <= config_.max_command_age_seconds) {
        double cmd_yaw = 0.0;
        double cmd_pitch_up = 0.0;
        double cmd_yaw_rate = 0.0;
        double cmd_pitch_rate = 0.0;
        sampleCommandAtLocked(timestamp, cmd_yaw, cmd_pitch_up, cmd_yaw_rate, cmd_pitch_rate);
        const double yaw_err = L6Telemetry::limit_rad(cmd_yaw - yaw);
        const double pitch_err = cmd_pitch_up - pitch_up;

        if (validAxisCommandFollow(delta_yaw, meas_yaw_rate_rad_s_, yaw_err, config_.idle_check_error_rad)) {
          yaw_non_responding_count_ = 0;
        } else {
          yaw_non_responding_count_ = std::min(
            yaw_non_responding_count_ + 1, config_.max_non_responding_updates + 1);
        }

        if (validAxisCommandFollow(delta_pitch, meas_pitch_up_rate_rad_s_, pitch_err, config_.idle_check_error_rad)) {
          pitch_non_responding_count_ = 0;
        } else {
          pitch_non_responding_count_ = std::min(
            pitch_non_responding_count_ + 1, config_.max_non_responding_updates + 1);
        }

        // 低速稳态下缓慢吸收 pitch 重力静差，避免预测阶段把稳态静差当成阶跃指令。
        if (std::abs(meas_pitch_up_rate_rad_s_) < 0.2 && std::abs(pitch_err) < config_.idle_check_error_rad) {
          const double bias_alpha = dt / (0.25 + dt);
          pitch_bias_rad_ = std::clamp(
            (1.0 - bias_alpha) * pitch_bias_rad_ + bias_alpha * (pitch_up - cmd_pitch_up),
            -kMaxPitchBiasRad, kMaxPitchBiasRad);
        }
      } else {
        yaw_non_responding_count_ = 0;
        pitch_non_responding_count_ = 0;
      }
    }
  } else {
    meas_yaw_rate_rad_s_ = 0.0;
    meas_pitch_up_rate_rad_s_ = 0.0;
    pitch_bias_rad_ = 0.0;
    yaw_non_responding_count_ = 0;
    pitch_non_responding_count_ = 0;
  }

  has_measurement_ = true;
  anchor_time_ = timestamp;
  meas_yaw_rad_ = yaw;
  meas_pitch_up_rad_ = pitch_up;
  meas_roll_rad_ = roll;
  rebuildRolloutLocked();
}

void GimbalPosePredictor::updatePlan(
  const L4Planning::AimPlan& plan,
  double command_yaw_offset_rad,
  double command_pitch_offset_rad,
  TimePoint issued_at)
{
  if (!plan.valid) {
    return;
  }

  CommandTrajectory next;
  next.issued_at = issued_at;
  if (plan.using_MPC && !plan.samples.empty()) {
    next.points.reserve(plan.samples.size());
    for (const auto& sample : plan.samples) {
      if (!std::isfinite(sample.yaw) || !std::isfinite(sample.pitch) ||
          !std::isfinite(sample.yaw_rate) || !std::isfinite(sample.pitch_rate)) {
        continue;
      }
      CommandTrajectory::Point point;
      point.execute_time = sample.execute_time != TimePoint{} ? sample.execute_time : issued_at;
      point.yaw_rad = L6Telemetry::limit_rad(sample.yaw + command_yaw_offset_rad);
      // 串口偏置按下位机向下为正定义，换算到向上为正时取反叠加。
      point.pitch_up_rad = sample.pitch - command_pitch_offset_rad;
      point.yaw_rate_rad_s = sample.yaw_rate;
      point.pitch_up_rate_rad_s = sample.pitch_rate;
      next.points.push_back(point);
    }
  } else if (std::isfinite(plan.yaw) && std::isfinite(plan.pitch)) {
    CommandTrajectory::Point point;
    point.execute_time = plan.generated_at != TimePoint{} ? plan.generated_at : issued_at;
    point.yaw_rad = L6Telemetry::limit_rad(plan.yaw + command_yaw_offset_rad);
    point.pitch_up_rad = plan.pitch - command_pitch_offset_rad;
    point.yaw_rate_rad_s = std::isfinite(plan.yaw_rate) ? plan.yaw_rate : 0.0;
    point.pitch_up_rate_rad_s = std::isfinite(plan.pitch_rate) ? plan.pitch_rate : 0.0;
    next.points.push_back(point);
  }

  if (next.points.empty()) {
    return;
  }
  next.valid = true;

  std::lock_guard<std::mutex> lock(mutex_);
  command_ = std::move(next);
  if (has_measurement_) {
    rebuildRolloutLocked();
  }
}

void GimbalPosePredictor::updateDirectCommand(
  const L1Sensor::SerialCommand& mcu_command,
  TimePoint issued_at)
{
  if (!std::isfinite(mcu_command.yaw) || !std::isfinite(mcu_command.pitch)) {
    return;
  }

  CommandTrajectory next;
  next.issued_at = issued_at;
  CommandTrajectory::Point point;
  point.execute_time = issued_at;
  point.yaw_rad = L6Telemetry::limit_rad(mcu_command.yaw);
  point.pitch_up_rad = -mcu_command.pitch;
  point.yaw_rate_rad_s = std::isfinite(mcu_command.yaw_velocity) ? mcu_command.yaw_velocity : 0.0;
  point.pitch_up_rate_rad_s = std::isfinite(mcu_command.pitch_velocity) ? -mcu_command.pitch_velocity : 0.0;
  next.points.push_back(point);
  next.valid = true;

  std::lock_guard<std::mutex> lock(mutex_);
  command_ = std::move(next);
  if (has_measurement_) {
    rebuildRolloutLocked();
  }
}

void GimbalPosePredictor::clearCommand()
{
  std::lock_guard<std::mutex> lock(mutex_);
  command_ = {};
  yaw_non_responding_count_ = 0;
  pitch_non_responding_count_ = 0;
  if (has_measurement_) {
    rebuildRolloutLocked();
  }
}

void GimbalPosePredictor::reset()
{
  std::lock_guard<std::mutex> lock(mutex_);
  has_measurement_ = false;
  anchor_time_ = {};
  meas_yaw_rad_ = 0.0;
  meas_pitch_up_rad_ = 0.0;
  meas_roll_rad_ = 0.0;
  meas_yaw_rate_rad_s_ = 0.0;
  meas_pitch_up_rate_rad_s_ = 0.0;
  pitch_bias_rad_ = 0.0;
  yaw_non_responding_count_ = 0;
  pitch_non_responding_count_ = 0;
  command_ = {};
  yaw_rollout_ = {};
  pitch_rollout_ = {};
  rollout_used_mpc_ = false;
}

std::optional<GimbalPosePredictor::TimePoint>
GimbalPosePredictor::latestMeasurementTime() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  if (!has_measurement_) {
    return std::nullopt;
  }
  return anchor_time_;
}

std::optional<PredictedGimbalPose>
GimbalPosePredictor::predictAt(TimePoint timestamp) const
{
  std::lock_guard<std::mutex> lock(mutex_);
  if (!has_measurement_) {
    return std::nullopt;
  }

  const double dt = elapsedSeconds(timestamp, anchor_time_);
  if (!std::isfinite(dt) || dt < 0.0 || dt > config_.max_predict_seconds) {
    return std::nullopt;
  }

  double delta_yaw = 0.0;
  double yaw_rate = meas_yaw_rate_rad_s_;
  evaluateAxis(
    yaw_rollout_, 0.0, meas_yaw_rate_rad_s_,
    config_.free_velocity_decay_tau_s, dt, delta_yaw, yaw_rate);

  double pitch_up = meas_pitch_up_rad_;
  double pitch_up_rate = meas_pitch_up_rate_rad_s_;
  evaluateAxis(
    pitch_rollout_, meas_pitch_up_rad_, meas_pitch_up_rate_rad_s_,
    config_.free_velocity_decay_tau_s, dt, pitch_up, pitch_up_rate);

  PredictedGimbalPose result;
  result.yaw_rad = L6Telemetry::limit_rad(meas_yaw_rad_ + delta_yaw);
  result.pitch_down_rad = -pitch_up;
  result.roll_rad = meas_roll_rad_;
  result.yaw_rate_rad_s = yaw_rate;
  result.pitch_up_rate_rad_s = pitch_up_rate;
  result.lead_seconds = dt;
  result.used_mpc = rollout_used_mpc_;
  result.rotation = L6Telemetry::rpyToQuaternion(
    result.roll_rad, result.pitch_down_rad, result.yaw_rad);
  return result;
}

void GimbalPosePredictor::sampleCommandAtLocked(
  TimePoint time_point,
  double& yaw_rad,
  double& pitch_up_rad,
  double& yaw_rate_rad_s,
  double& pitch_up_rate_rad_s) const
{
  const auto& pts = command_.points;
  if (pts.size() == 1) {
    const double dt = std::clamp(elapsedSeconds(time_point, pts.front().execute_time), -0.05, 0.15);
    yaw_rad = L6Telemetry::limit_rad(pts.front().yaw_rad + pts.front().yaw_rate_rad_s * dt);
    pitch_up_rad = pts.front().pitch_up_rad + pts.front().pitch_up_rate_rad_s * dt;
    yaw_rate_rad_s = pts.front().yaw_rate_rad_s;
    pitch_up_rate_rad_s = pts.front().pitch_up_rate_rad_s;
    return;
  }

  if (time_point <= pts.front().execute_time) {
    const auto& p = pts.front();
    yaw_rad = p.yaw_rad;
    pitch_up_rad = p.pitch_up_rad;
    yaw_rate_rad_s = p.yaw_rate_rad_s;
    pitch_up_rate_rad_s = p.pitch_up_rate_rad_s;
    return;
  }
  if (time_point >= pts.back().execute_time) {
    const auto& p = pts.back();
    yaw_rad = p.yaw_rad;
    pitch_up_rad = p.pitch_up_rad;
    yaw_rate_rad_s = p.yaw_rate_rad_s;
    pitch_up_rate_rad_s = p.pitch_up_rate_rad_s;
    return;
  }

  const auto upper = std::lower_bound(
    pts.begin(), pts.end(), time_point,
    [](const CommandTrajectory::Point& p, TimePoint t) {
      return p.execute_time < t;
    });
  if (upper == pts.begin() || upper == pts.end()) {
    const auto& p = pts.front();
    yaw_rad = p.yaw_rad;
    pitch_up_rad = p.pitch_up_rad;
    yaw_rate_rad_s = p.yaw_rate_rad_s;
    pitch_up_rate_rad_s = p.pitch_up_rate_rad_s;
    return;
  }
  const auto& before = *(upper - 1);
  const auto& after = *upper;
  const double span = elapsedSeconds(after.execute_time, before.execute_time);
  const double ratio = span > 1e-6
    ? std::clamp(elapsedSeconds(time_point, before.execute_time) / span, 0.0, 1.0)
    : 0.0;
  yaw_rad = L6Telemetry::limit_rad(
    before.yaw_rad + ratio * L6Telemetry::limit_rad(after.yaw_rad - before.yaw_rad));
  pitch_up_rad = before.pitch_up_rad + ratio * (after.pitch_up_rad - before.pitch_up_rad);
  yaw_rate_rad_s = before.yaw_rate_rad_s + ratio * (after.yaw_rate_rad_s - before.yaw_rate_rad_s);
  pitch_up_rate_rad_s =
    before.pitch_up_rate_rad_s + ratio * (after.pitch_up_rate_rad_s - before.pitch_up_rate_rad_s);
}

bool GimbalPosePredictor::shouldTrackCommandAxisLocked(
  double error_rad,
  int non_responding_count) const noexcept
{
  if (!std::isfinite(error_rad)) {
    return false;
  }
  if (std::abs(error_rad) > config_.max_follow_error_rad) {
    return false;
  }
  if (std::abs(error_rad) > config_.idle_check_error_rad &&
      non_responding_count >= config_.max_non_responding_updates) {
    return false;
  }
  return true;
}

void GimbalPosePredictor::rebuildRolloutLocked()
{
  yaw_rollout_ = {};
  pitch_rollout_ = {};
  rollout_used_mpc_ = false;

  if (!has_measurement_ || !command_.valid) {
    return;
  }
  const double command_age = elapsedSeconds(anchor_time_, command_.issued_at);
  if (!std::isfinite(command_age) || command_age > config_.max_command_age_seconds) {
    return;
  }

  const std::size_t horizon = config_.horizon;
  L4Planning::TinyMpcAxisReference yaw_ref{};
  L4Planning::TinyMpcAxisReference pitch_ref{};

  double cmd_yaw_0 = 0.0;
  double cmd_pitch_0 = 0.0;
  double cmd_yaw_rate_0 = 0.0;
  double cmd_pitch_rate_0 = 0.0;
  sampleCommandAtLocked(anchor_time_, cmd_yaw_0, cmd_pitch_0, cmd_yaw_rate_0, cmd_pitch_rate_0);
  const double initial_yaw_err = L6Telemetry::limit_rad(cmd_yaw_0 - meas_yaw_rad_);
  const double initial_pitch_err = (cmd_pitch_0 + pitch_bias_rad_) - meas_pitch_up_rad_;

  const bool track_yaw = shouldTrackCommandAxisLocked(initial_yaw_err, yaw_non_responding_count_);
  const bool track_pitch = shouldTrackCommandAxisLocked(initial_pitch_err, pitch_non_responding_count_);
  if (!track_yaw && !track_pitch) {
    return;
  }

  double prev_unwrapped_delta_yaw = initial_yaw_err;
  for (std::size_t k = 0; k < horizon; ++k) {
    const TimePoint step_time = addSeconds(anchor_time_, static_cast<double>(k) * L4Planning::kTinyMpcStepSeconds);
    double cy = 0.0;
    double cp = 0.0;
    double cy_rate = 0.0;
    double cp_rate = 0.0;
    sampleCommandAtLocked(step_time, cy, cp, cy_rate, cp_rate);
    const double raw_delta_yaw = L6Telemetry::limit_rad(cy - meas_yaw_rad_);
    const double unwrapped_delta_yaw = k == 0
      ? raw_delta_yaw
      : prev_unwrapped_delta_yaw + L6Telemetry::limit_rad(raw_delta_yaw - prev_unwrapped_delta_yaw);
    prev_unwrapped_delta_yaw = unwrapped_delta_yaw;

    yaw_ref.angle[k] = unwrapped_delta_yaw;
    yaw_ref.angular_velocity[k] = cy_rate;
    pitch_ref.angle[k] = cp + pitch_bias_rad_;
    pitch_ref.angular_velocity[k] = cp_rate;
  }

  const auto solveAxis = [&](const L4Planning::TinyMpcAxisReference& ref,
                             double angle_weight,
                             double velocity_weight,
                             double min_acc,
                             double max_acc,
                             const Eigen::Vector2d& init_state) -> SolvedAxisTrajectory {
    L4Planning::TinyMpcAxisConfig axis_cfg{};
    axis_cfg.angle_weight = angle_weight;
    axis_cfg.velocity_weight = velocity_weight;
    axis_cfg.acceleration_weight = config_.acceleration_weight;
    axis_cfg.min_acceleration = min_acc;
    axis_cfg.max_acceleration = max_acc;
    axis_cfg.rho = 1.0;
    axis_cfg.max_iterations = 20;
    axis_cfg.primal_tolerance = 1e-3;
    axis_cfg.dual_tolerance = 1e-3;
    axis_cfg.horizon = horizon;
    axis_cfg.use_initial_state = true;
    axis_cfg.initial_state = init_state;
    axis_cfg.initial_angle_weight = config_.initial_angle_weight;
    axis_cfg.initial_velocity_weight = config_.initial_velocity_weight;

    const auto solution = L4Planning::solveTinyMpcAxis(ref, axis_cfg);
    SolvedAxisTrajectory out;
    if (!solution.valid) {
      return out;
    }
    out.horizon = horizon;
    out.angle.assign(solution.angle.begin(), solution.angle.begin() + static_cast<std::ptrdiff_t>(horizon));
    out.velocity.assign(solution.angular_velocity.begin(), solution.angular_velocity.begin() + static_cast<std::ptrdiff_t>(horizon));
    out.acceleration.assign(solution.acceleration.begin(), solution.acceleration.begin() + static_cast<std::ptrdiff_t>(horizon));
    out.valid = true;
    return out;
  };

  if (track_yaw) {
    yaw_rollout_ = solveAxis(
      yaw_ref,
      config_.yaw_angle_weight,
      config_.yaw_velocity_weight,
      config_.min_yaw_acceleration,
      config_.max_yaw_acceleration,
      Eigen::Vector2d{0.0, meas_yaw_rate_rad_s_});
  }
  if (track_pitch) {
    pitch_rollout_ = solveAxis(
      pitch_ref,
      config_.pitch_angle_weight,
      config_.pitch_velocity_weight,
      config_.min_pitch_acceleration,
      config_.max_pitch_acceleration,
      Eigen::Vector2d{meas_pitch_up_rad_, meas_pitch_up_rate_rad_s_});
  }
  rollout_used_mpc_ = yaw_rollout_.valid || pitch_rollout_.valid;
}

void GimbalPosePredictor::evaluateAxis(
  const SolvedAxisTrajectory& trajectory,
  double init_angle,
  double init_rate,
  double decay_tau_s,
  double dt_seconds,
  double& out_angle,
  double& out_rate) noexcept
{
  if (trajectory.valid && trajectory.horizon >= 2) {
    constexpr double kStep = L4Planning::kTinyMpcStepSeconds;
    const std::size_t max_segment = trajectory.horizon - 2;
    const std::size_t segment = std::min<std::size_t>(
      static_cast<std::size_t>(std::floor(dt_seconds / kStep)), max_segment);
    const double local_dt = dt_seconds - static_cast<double>(segment) * kStep;
    const double acc = trajectory.acceleration[segment];
    out_angle = trajectory.angle[segment]
      + trajectory.velocity[segment] * local_dt
      + 0.5 * acc * local_dt * local_dt;
    out_rate = trajectory.velocity[segment] + acc * local_dt;
    return;
  }

  // 无有效跟随参考时，按指数阻尼角速度平滑外推，避免开环匀速发散。
  if (decay_tau_s > 1e-4) {
    const double decay = std::exp(-dt_seconds / decay_tau_s);
    out_angle = init_angle + init_rate * decay_tau_s * (1.0 - decay);
    out_rate = init_rate * decay;
  } else {
    out_angle = init_angle + init_rate * dt_seconds;
    out_rate = init_rate;
  }
}

}  // namespace runtime
