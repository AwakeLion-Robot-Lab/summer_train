#include "l3_planning/dynamic_window_policy.hpp"

#include "l2_estimation/armor/vehicle_model.hpp"
#include "l2_estimation/target_state.hpp"
#include "sensor/serial/robot_state.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <numbers>

namespace L4Planning {
namespace {

constexpr double kDegreesToRadians = std::numbers::pi / 180.0;

[[nodiscard]] double sigmoid(double x) noexcept
{
  if (x >= 0.0) {
    const double z = std::exp(-x);
    return 1.0 / (1.0 + z);
  }
  const double z = std::exp(x);
  return z / (1.0 + z);
}

[[nodiscard]] Eigen::VectorXd silu(const Eigen::VectorXd& v)
{
  Eigen::VectorXd out(v.size());
  for (Eigen::Index i = 0; i < v.size(); ++i) {
    out[i] = v[i] * sigmoid(v[i]);
  }
  return out;
}

[[nodiscard]] bool readVector(const YAML::Node& node, Eigen::VectorXd& out)
{
  if (!node || !node.IsSequence() || node.size() == 0) return false;
  out.resize(static_cast<Eigen::Index>(node.size()));
  for (std::size_t i = 0; i < node.size(); ++i) {
    const double v = node[i].as<double>();
    if (!std::isfinite(v)) return false;
    out[static_cast<Eigen::Index>(i)] = v;
  }
  return true;
}

[[nodiscard]] bool readMatrix(const YAML::Node& node, Eigen::MatrixXd& out)
{
  if (!node || !node.IsSequence() || node.size() == 0) return false;
  const std::size_t rows = node.size();
  if (!node[0].IsSequence() || node[0].size() == 0) return false;
  const std::size_t cols = node[0].size();
  out.resize(static_cast<Eigen::Index>(rows), static_cast<Eigen::Index>(cols));
  for (std::size_t r = 0; r < rows; ++r) {
    if (!node[r].IsSequence() || node[r].size() != cols) return false;
    for (std::size_t c = 0; c < cols; ++c) {
      const double v = node[r][c].as<double>();
      if (!std::isfinite(v)) return false;
      out(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) = v;
    }
  }
  return true;
}

}  // namespace

DynamicWindowFeatures extractDynamicWindowFeatures(
  const L3Estimation::TargetState& target,
  const L1Sensor::RobotState& robot_state,
  const Eigen::Vector3d& barrel_translation,
  double system_delay_s) noexcept
{
  DynamicWindowFeatures f;
  const Eigen::Vector3d center_barrel = target.center + barrel_translation;
  const double horiz_dist = std::hypot(center_barrel.x(), center_barrel.y());
  const double slant_dist = center_barrel.norm();
  if (!center_barrel.allFinite() || horiz_dist <= 1e-4) {
    return f;
  }

  f.inv_center_dist = 1.0 / horiz_dist;
  const double r1 = std::max(0.0, target.radius);
  const double r2 = target.armor_count == 4
    ? std::max(0.0, target.radius + target.radius_offset)
    : r1;
  f.mean_radius = 0.5 * (r1 + r2);
  f.radius_diff = std::abs(r2 - r1);

  if (target.armor_count == 3 || target.armor_count == 4) {
    double zmin = target.armorHeightOffset(0);
    double zmax = zmin;
    for (int id = 1; id < target.armor_count; ++id) {
      const double dz = target.armorHeightOffset(id);
      zmin = std::min(zmin, dz);
      zmax = std::max(zmax, dz);
    }
    f.max_height_diff = std::abs(zmax - zmin);
  } else {
    f.max_height_diff = std::abs(target.height_offset);
  }

  const double horiz_sq = horiz_dist * horiz_dist;
  const double center_bearing_rate =
    (center_barrel.x() * target.velocity.y() - center_barrel.y() * target.velocity.x()) / horiz_sq;
  const double rel_yaw_rate = target.yaw_rate - center_bearing_rate;
  f.abs_relative_yaw_rate = std::isfinite(rel_yaw_rate) ? std::abs(rel_yaw_rate) : 0.0;
  f.abs_center_bearing_rate = std::isfinite(center_bearing_rate) ? std::abs(center_bearing_rate) : 0.0;
  f.radial_velocity = target.velocity.allFinite()
    ? (center_barrel.x() * target.velocity.x() + center_barrel.y() * target.velocity.y()) / horiz_dist
    : 0.0;

  f.geom_half_swing = std::atan2(f.mean_radius, horiz_dist);
  f.peak_yaw_rate = f.mean_radius * f.abs_relative_yaw_rate * f.inv_center_dist;
  f.peak_yaw_accel = f.mean_radius * f.abs_relative_yaw_rate * f.abs_relative_yaw_rate * f.inv_center_dist;
  f.pitch_jump_angle = f.max_height_diff * f.inv_center_dist;

  const double bullet_speed = (std::isfinite(robot_state.bullet_speed) && robot_state.bullet_speed > 1.0)
    ? robot_state.bullet_speed : 25.0;
  const double fly_time = slant_dist / bullet_speed;
  const double safe_delay = (std::isfinite(system_delay_s) && system_delay_s >= 0.0) ? system_delay_s : 0.02;
  f.total_time_horizon = fly_time + safe_delay;

  f.armor_count = target.armor_count > 0 ? target.armor_count : 4;
  const auto name = static_cast<L3Estimation::ArmorName>(target.robot_id);
  f.is_large_armor = (L3Estimation::armorTypeOf(name) == L3Estimation::ArmorType::Big);
  f.target_kind = (f.armor_count == 3) ? 1.0 : (f.is_large_armor ? 0.5 : 0.0);
  return f;
}

bool DynamicWindowMlpModel::loadFromFile(const std::string& path) noexcept
{
  loaded = false;
  loaded_path.clear();
  if (path.empty()) return false;
  try {
    if (!std::filesystem::exists(path)) return false;
    const YAML::Node root = YAML::LoadFile(path);
    Eigen::VectorXd mean, std_v, xmin, xmax, nb1, nb2, nb3;
    Eigen::MatrixXd nw1, nw2, nw3;
    if (!readVector(root["input_mean"], mean)
        || !readVector(root["input_std"], std_v)
        || !readVector(root["input_min"], xmin)
        || !readVector(root["input_max"], xmax)
        || !readMatrix(root["w1"], nw1) || !readVector(root["b1"], nb1)
        || !readMatrix(root["w2"], nw2) || !readVector(root["b2"], nb2)
        || !readMatrix(root["w3"], nw3) || !readVector(root["b3"], nb3)) {
      return false;
    }
    if (mean.size() != kInputDim || std_v.size() != kInputDim
        || xmin.size() != kInputDim || xmax.size() != kInputDim) {
      return false;
    }
    if (nw1.cols() != kInputDim || nw1.rows() != nb1.size()
        || nw2.cols() != nw1.rows() || nw2.rows() != nb2.size()
        || nw3.cols() != nw2.rows() || nw3.rows() != kOutputDim || nb3.size() != kOutputDim) {
      return false;
    }
    for (Eigen::Index i = 0; i < kInputDim; ++i) {
      if (std_v[i] <= 1e-9 || xmin[i] > xmax[i]) return false;
    }
    input_mean = std::move(mean);
    input_std = std::move(std_v);
    input_min = std::move(xmin);
    input_max = std::move(xmax);
    w1 = std::move(nw1);
    b1 = std::move(nb1);
    w2 = std::move(nw2);
    b2 = std::move(nb2);
    w3 = std::move(nw3);
    b3 = std::move(nb3);
    loaded = true;
    loaded_path = path;
    return true;
  } catch (...) {
    loaded = false;
    return false;
  }
}

Eigen::Vector3d DynamicWindowMlpModel::inferRaw(
  const std::array<double, kInputDim>& x) const noexcept
{
  if (!loaded) return Eigen::Vector3d::Constant(0.5);
  Eigen::VectorXd in(kInputDim);
  for (int i = 0; i < kInputDim; ++i) {
    const double v = std::isfinite(x[static_cast<std::size_t>(i)]) ? x[static_cast<std::size_t>(i)] : input_mean[i];
    const double clamped = std::clamp(v, input_min[i], input_max[i]);
    in[i] = (clamped - input_mean[i]) / input_std[i];
  }
  const Eigen::VectorXd h1 = silu(w1 * in + b1);
  const Eigen::VectorXd h2 = silu(w2 * h1 + b2);
  const Eigen::VectorXd logits = w3 * h2 + b3;
  return Eigen::Vector3d{sigmoid(logits[0]), sigmoid(logits[1]), sigmoid(logits[2])};
}

DynamicWindow DynamicWindowPolicy::update(
  const DynamicWindowConfig& config,
  const DynamicWindowFeatures& features,
  double dt_seconds)
{
  DynamicWindow result;
  if (!config.enable) {
    reset();
    return result;
  }

  const int armor_count = features.armor_count >= 2 ? features.armor_count : 4;
  const double armor_spacing = 2.0 * std::numbers::pi / static_cast<double>(armor_count);
  const double max_enter = config.max_enter_angle_deg * kDegreesToRadians;
  const double max_leave = config.max_leave_angle_deg * kDegreesToRadians;
  const double full_span = std::min(armor_spacing, max_enter + max_leave);
  const double min_span = std::min(full_span, config.min_window_deg * kDegreesToRadians);

  // 对输入相对转速做 3 帧中值滤波，抑制 ESKF 瞬态跳变毛刺（override 模式直通）。
  DynamicWindowFeatures filtered = features;
  if (!config.override_enable && std::isfinite(features.abs_relative_yaw_rate)) {
    rate_history_[static_cast<std::size_t>(rate_history_count_ % 3)] = features.abs_relative_yaw_rate;
    ++rate_history_count_;
    if (rate_history_count_ >= 3) {
      std::array<double, 3> sorted = rate_history_;
      std::sort(sorted.begin(), sorted.end());
      filtered.abs_relative_yaw_rate = sorted[1];
      filtered.peak_yaw_rate = filtered.mean_radius * filtered.abs_relative_yaw_rate * filtered.inv_center_dist;
      filtered.peak_yaw_accel = filtered.mean_radius * filtered.abs_relative_yaw_rate
        * filtered.abs_relative_yaw_rate * filtered.inv_center_dist;
    }
  }

  double enter = std::min(max_enter, full_span * std::clamp(config.analytic_enter_bias, 0.2, 0.8));
  double leave = std::min(max_leave, full_span - enter);
  double wait_phase = -0.75 * enter;

  if (config.override_enable) {
    enter = config.override_enter_deg * kDegreesToRadians;
    leave = config.override_leave_deg * kDegreesToRadians;
    wait_phase = config.override_wait_deg * kDegreesToRadians;
  } else if (std::isfinite(filtered.abs_relative_yaw_rate)
      && filtered.abs_relative_yaw_rate > 0.05
      && filtered.inv_center_dist > 0.0) {
    double weight = 0.0;
    if (config.mode == DynamicWindowMode::Mlp && !config.model_path.empty()) {
      if (attempted_model_path_ != config.model_path) {
        attempted_model_path_ = config.model_path;
        (void)mlp_.loadFromFile(config.model_path);
      }
      if (mlp_.loaded) {
        const Eigen::Vector3d u = mlp_.inferRaw(filtered.packFeatures());
        if (u.allFinite()) {
          const double span = std::clamp(u[0] * armor_spacing, min_span, full_span);
          const double bias = 0.2 + 0.6 * u[1];
          enter = std::clamp(bias * span, 0.0, max_enter);
          leave = std::clamp(span - enter, 0.0, max_leave);
          wait_phase = -(1.0 - u[2]) * enter;
          // 转过一个板间距时仍保留跟板范围，达到两个板间距再完全采用网络输出。
          const double horizon = std::max(config.gimbal_response_s, 2.0 * filtered.total_time_horizon);
          const double phase = filtered.abs_relative_yaw_rate * horizon / armor_spacing;
          const double t = std::clamp((phase - 0.5) / 1.5, 0.0, 1.0);
          weight = t * t * (3.0 - 2.0 * t);
        }
      }
    }
    if (weight < 1.0) {
      const double velocity_ratio = filtered.peak_yaw_rate
        / std::max(config.analytic_vel_budget_rad_s, 1e-6);
      const double acceleration_ratio = filtered.peak_yaw_accel
        / std::max(config.analytic_acc_budget_rad_s2, 1e-6);
      const double load = std::max(velocity_ratio, acceleration_ratio);
      const double scale = load <= 1.0 ? 1.0 : 1.0 / std::pow(load, 0.85);
      const double span = std::clamp(full_span * scale, min_span, full_span);
      const double bias = std::clamp(config.analytic_enter_bias, 0.2, 0.8);
      const double analytic_enter = std::clamp(span * bias, 0.0, max_enter);
      enter = std::lerp(analytic_enter, enter, weight);
      leave = std::lerp(std::clamp(span - analytic_enter, 0.0, max_leave), leave, weight);
      wait_phase = std::lerp(-0.75 * analytic_enter, wait_phase, weight);
    }
  } else {
    // 静止或极低速：旁路到最大静态安全窗口。
    enter = max_enter;
    leave = max_leave;
    wait_phase = 0.0;
  }

  if (!config.override_enable) {
    const double safe_dt = std::clamp(std::isfinite(dt_seconds) ? dt_seconds : 0.01, 0.0, 0.2);
    const double max_delta = config.max_rate_deg_per_s * kDegreesToRadians * safe_dt;
    const double alpha = config.smooth_tau_s > 0.0
      ? 1.0 - std::exp(-safe_dt / config.smooth_tau_s)
      : 1.0;
    if (initialized_) {
      enter = previous_.enter_angle_rad
        + std::clamp((enter - previous_.enter_angle_rad) * alpha, -max_delta, max_delta);
      leave = previous_.leave_angle_rad
        + std::clamp((leave - previous_.leave_angle_rad) * alpha, -max_delta, max_delta);
      wait_phase = previous_.wait_phase_rad
        + std::clamp((wait_phase - previous_.wait_phase_rad) * alpha, -max_delta, max_delta);
    }
  }

  result.enter_angle_rad = std::max(0.0, enter);
  result.leave_angle_rad = std::max(0.0, leave);
  result.wait_phase_rad = std::clamp(wait_phase, -result.enter_angle_rad, 0.0);
  result.swing_amp_rad = result.enter_angle_rad + result.leave_angle_rad;
  const double collapse_enter = config.center_lock_collapse_deg * kDegreesToRadians;
  const double collapse_exit = (config.center_lock_collapse_deg + 4.0) * kDegreesToRadians;
  if (config.override_enable) {
    result.center_lock = result.swing_amp_rad < collapse_enter;
  } else if (prev_center_lock_) {
    result.center_lock = result.swing_amp_rad < collapse_exit;
  } else {
    result.center_lock = result.swing_amp_rad < collapse_enter;
  }
  prev_center_lock_ = result.center_lock;
  result.active = true;
  previous_ = result;
  initialized_ = true;
  return result;
}

void DynamicWindowPolicy::reset() noexcept
{
  previous_ = {};
  initialized_ = false;
  prev_center_lock_ = false;
  rate_history_ = {0.0, 0.0, 0.0};
  rate_history_count_ = 0;
}

}  // namespace L4Planning
