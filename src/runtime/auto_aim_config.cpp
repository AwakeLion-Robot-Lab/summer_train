#include "runtime/auto_aim_config.hpp"

#include "l5_telemetry/logger.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>

namespace runtime {
namespace {

template <typename T>
void readValue(
  const YAML::Node& section,
  const char* key,
  T& value)
{
  if (!section || !section[key]) {
    return;
  }

  try {
    value = section[key].as<T>();
  } catch (const YAML::Exception& error) {
    L6Telemetry::logWarn("auto-aim config invalid field", key, error.what());
  }
}

// 可选项只在键存在且能解析时赋值，“没写”和“写了”要分得开。
template <typename T>
void readValue(const YAML::Node& section, const char* key, std::optional<T>& value)
{
  if (!section || !section[key]) {
    return;
  }

  try {
    value = section[key].as<T>();
  } catch (const YAML::Exception& error) {
    L6Telemetry::logWarn("auto-aim config invalid field", key, error.what());
  }
}

void readMillisecondsAsSeconds(
  const YAML::Node& section,
  const char* key,
  double& seconds)
{
  double milliseconds = seconds * 1e3;
  readValue(section, key, milliseconds);
  seconds = milliseconds * 1e-3;
}

void readDegrees(
  const YAML::Node& section,
  const char* key,
  double& radians)
{
  double degrees = radians * 180.0 / std::numbers::pi;
  readValue(section, key, degrees);
  radians = degrees * std::numbers::pi / 180.0;
}

void readVector3(
  const YAML::Node& section,
  const char* key,
  Eigen::Vector3d& value)
{
  if (!section || !section[key]) {
    return;
  }
  try {
    const YAML::Node vector = section[key];
    if (!vector.IsSequence() || vector.size() != 3) {
      throw std::runtime_error("expected a three-element sequence");
    }
    Eigen::Vector3d parsed;
    parsed << vector[0].as<double>(), vector[1].as<double>(), vector[2].as<double>();
    value = parsed;
  } catch (const std::exception& error) {
    L6Telemetry::logWarn("auto-aim config invalid field", key, error.what());
  }
}

bool positiveFinite(double value) noexcept
{
  return std::isfinite(value) && value > 0.0;
}

bool nonNegativeFinite(double value) noexcept
{
  return std::isfinite(value) && value >= 0.0;
}

void readNumberedPoints(const YAML::Node& node, std::span<std::optional<cv::Point3d>> points,
                        const std::string& path) {
  if (!node.IsMap()) throw std::runtime_error(path + " must map point IDs to [x, y, z]");
  for (const auto& entry : node) {
    const int id=entry.first.as<int>();
    if (id<0 || std::size_t(id)>=points.size() || points[id])
      throw std::runtime_error(path + " contains an invalid or repeated point ID: " + std::to_string(id));
    const auto value=entry.second;
    if (!value.IsSequence() || value.size()!=3)
      throw std::runtime_error(path + " point coordinates must contain three values in metres");
    const cv::Point3d point(value[0].as<double>(), value[1].as<double>(), value[2].as<double>());
    if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z))
      throw std::runtime_error(path + " point coordinates must be finite");
    points[id]=point;
  }
}

void readRuneNumberedAnchors(const YAML::Node& node, Rune::Geometry& geometry) {
  if (!node) return;
  const std::string path="rune.geometry.numbered_anchors_m";
  if (!node.IsMap()) throw std::runtime_error(path + " must be a map");
  const std::array<std::string,3> states{"inactive", "small_activated", "big_activated"};
  std::array<bool,3> seen{};
  for (const auto& entry : node) {
    const auto state=entry.first.as<std::string>();
    const auto it=std::find(states.begin(),states.end(),state);
    if (it==states.end()) throw std::runtime_error(path + " contains an unknown state: " + state);
    const auto index=std::size_t(it-states.begin());
    if (seen[index] || !entry.second.IsMap())
      throw std::runtime_error(path + "." + state + " must be a single map of point groups");
    seen[index]=true;
    auto& anchors=geometry.numbered_anchors[index];
    for (const auto& group : entry.second) {
      const auto name=group.first.as<std::string>();
      if (name=="gaps") readNumberedPoints(group.second,anchors.gaps,path+"."+state+".gaps");
      else if (name=="fan") readNumberedPoints(group.second,anchors.fan,path+"."+state+".fan");
      else throw std::runtime_error(path + "." + state + " contains an unknown point group: " + name);
    }
  }
}

void normalize(AutoAimConfig& config)
{
  const L3Estimation::ArmorConfig armor_defaults;
  if (!positiveFinite(config.armor.small_width)) {
    config.armor.small_width = armor_defaults.small_width;
  }
  if (!positiveFinite(config.armor.big_width)) {
    config.armor.big_width = armor_defaults.big_width;
  }
  if (!positiveFinite(config.armor.height)) {
    config.armor.height = armor_defaults.height;
  }

  // 创新降权的门限和方差倍率必须有限且为正。
  if (!positiveFinite(config.ieskf_target.corner_nis_gate))
    config.ieskf_target.corner_nis_gate = 9.21;
  if (!(std::isfinite(config.ieskf_target.corner_max_variance_scale) &&
        config.ieskf_target.corner_max_variance_scale >= 1.0))
    config.ieskf_target.corner_max_variance_scale = 25.0;

  // 精修参数越界会让它静默失效（阈值 255 时二值图全黑，一块灯条也找不到）
  // 或者全盘接受（端点距离无穷大时任何传统解都覆盖网络角点），都不会报错。
  const L2Perception::ArmorRefinerConfig refiner_defaults;
  if (!(config.refiner.binary_threshold > 0.0 &&
        config.refiner.binary_threshold < 255.0)) {
    config.refiner.binary_threshold = refiner_defaults.binary_threshold;
  }
  if (!positiveFinite(config.refiner.min_lightbar_length_px)) {
    config.refiner.min_lightbar_length_px = refiner_defaults.min_lightbar_length_px;
  }
  if (!positiveFinite(config.refiner.max_endpoint_distance_px)) {
    config.refiner.max_endpoint_distance_px = refiner_defaults.max_endpoint_distance_px;
  }
  if (!(config.refiner.min_lightbar_ratio > 0.0F &&
        config.refiner.min_lightbar_ratio < config.refiner.max_lightbar_ratio)) {
    config.refiner.min_lightbar_ratio = refiner_defaults.min_lightbar_ratio;
    config.refiner.max_lightbar_ratio = refiner_defaults.max_lightbar_ratio;
  }
  if (!(config.refiner.max_angle_error_deg > 0.0F &&
        config.refiner.max_angle_error_deg <= 90.0F)) {
    config.refiner.max_angle_error_deg = refiner_defaults.max_angle_error_deg;
  }

  // L2 阈值越界不会报错，只会静默失效：颜色比 <= 1 会让红蓝判定区间重叠。
  // 整板模型的置信度阈值在 applyThresholds 里挡。
  const L2Perception::LightFinderConfig light_finder_defaults;
  if (!(config.light_finder.max_angle_deg > 0.0F && config.light_finder.max_angle_deg <= 90.0F)) {
    config.light_finder.max_angle_deg = light_finder_defaults.max_angle_deg;
  }
  if (!(std::isfinite(config.light_finder.min_length) && config.light_finder.min_length >= 0.0F)) {
    config.light_finder.min_length = light_finder_defaults.min_length;
  }
  // 判重半径不能大到把同一块板的两根灯条并掉。
  // 外扩太大会把相邻板的灯条也当成已检出板的（3 m 处两者相距约 4 倍灯长）。
  if (!(config.light_finder.armor_margin >= 0.0F && config.light_finder.armor_margin < 2.0F)) {
    config.light_finder.armor_margin = light_finder_defaults.armor_margin;
  }
  if (!(std::isfinite(config.light_finder.color_ratio_threshold) &&
        config.light_finder.color_ratio_threshold > 1.0)) {
    config.light_finder.color_ratio_threshold = light_finder_defaults.color_ratio_threshold;
  }

  // 剖面搜索的几个量都必须为正：半宽或外扩为 0 时搜不到任何东西，却不会报错，
  // 看起来就像侧边灯条这一路"没收益"。
  auto & finder = config.light_finder;
  if (!(positiveFinite(finder.profile_half_width_ratio) &&
        positiveFinite(finder.profile_half_width_min_px))) {
    finder.profile_half_width_ratio = light_finder_defaults.profile_half_width_ratio;
    finder.profile_half_width_min_px = light_finder_defaults.profile_half_width_min_px;
  }
  if (!positiveFinite(finder.profile_extend_ratio)) {
    finder.profile_extend_ratio = light_finder_defaults.profile_extend_ratio;
  }
  if (!(finder.profile_min_contrast > 0.0F && finder.profile_min_contrast < 255.0F)) {
    finder.profile_min_contrast = light_finder_defaults.profile_min_contrast;
  }
  if (!(finder.profile_saturation > 0.0F && finder.profile_saturation <= 255.0F)) {
    finder.profile_saturation = light_finder_defaults.profile_saturation;
  }
  if (!(finder.profile_diff_gain > 0.0F && finder.profile_diff_gain <= 1.0F)) {
    finder.profile_diff_gain = light_finder_defaults.profile_diff_gain;
  }
  // 端点门槛低于拟合用的半高会把光晕行算进灯条，到 1 则一格都走不出去。
  if (!(finder.profile_end_level >= 0.5F && finder.profile_end_level < 1.0F)) {
    finder.profile_end_level = light_finder_defaults.profile_end_level;
  }
  if (!positiveFinite(finder.profile_max_residual_px)) {
    finder.profile_max_residual_px = light_finder_defaults.profile_max_residual_px;
  }

  // 整车 IESKF：状态机按真实时间计，过程噪声在车体系表达，端点观测的噪声
  // 是 sigma（px）而非方差。
  const L3Estimation::EskfTrackerConfig ieskf_tracker_defaults;
  config.ieskf_tracker.tracking_thres =
    std::max(config.ieskf_tracker.tracking_thres, 1);
  if (!positiveFinite(config.ieskf_tracker.lost_time_thres)) {
    config.ieskf_tracker.lost_time_thres = ieskf_tracker_defaults.lost_time_thres;
  }
  if (!positiveFinite(config.ieskf_tracker.lost_time_thres_outpost)) {
    config.ieskf_tracker.lost_time_thres_outpost =
      ieskf_tracker_defaults.lost_time_thres_outpost;
  }
  config.ieskf_tracker.lost_time_thres_outpost = std::max(
    config.ieskf_tracker.lost_time_thres_outpost,
    config.ieskf_tracker.lost_time_thres);
  if (!positiveFinite(config.ieskf_tracker.max_frame_gap)) {
    config.ieskf_tracker.max_frame_gap = ieskf_tracker_defaults.max_frame_gap;
  }
  if (!positiveFinite(config.ieskf_tracker.temp_lost_predict_time)) {
    config.ieskf_tracker.temp_lost_predict_time =
      ieskf_tracker_defaults.temp_lost_predict_time;
  }

  const L3Estimation::EskfTargetConfig ieskf_target_defaults;
  config.ieskf_target.iteration_num = std::max(config.ieskf_target.iteration_num, 1);
  for (int axis = 0; axis < 3; ++axis) {
    if (!positiveFinite(config.ieskf_target.noise.body_acceleration[axis])) {
      config.ieskf_target.noise.body_acceleration[axis] =
        ieskf_target_defaults.noise.body_acceleration[axis];
    }
    if (!positiveFinite(config.ieskf_target.noise.outpost_body_acceleration[axis])) {
      config.ieskf_target.noise.outpost_body_acceleration[axis] =
        ieskf_target_defaults.noise.outpost_body_acceleration[axis];
    }
  }
  for (const auto& [value, fallback] : {
         std::pair{&config.ieskf_target.noise.yaw_acceleration,
                   ieskf_target_defaults.noise.yaw_acceleration},
         std::pair{&config.ieskf_target.noise.outpost_yaw_acceleration,
                   ieskf_target_defaults.noise.outpost_yaw_acceleration},
         std::pair{&config.ieskf_target.noise.radius,
                   ieskf_target_defaults.noise.radius},
         std::pair{&config.ieskf_target.noise.height,
                   ieskf_target_defaults.noise.height},
         std::pair{&config.ieskf_target.noise.outpost_height,
                   ieskf_target_defaults.noise.outpost_height},
         std::pair{&config.ieskf_target.noise.roll_pitch,
                   ieskf_target_defaults.noise.roll_pitch},
         std::pair{&config.ieskf_target.sigma_min_px,
                   ieskf_target_defaults.sigma_min_px},
         std::pair{&config.ieskf_target.isolated_light_sigma_scale,
                   ieskf_target_defaults.isolated_light_sigma_scale},
         std::pair{&config.ieskf_target.armor_lights_depth_diff_sigma,
                   ieskf_target_defaults.armor_lights_depth_diff_sigma},
         std::pair{&config.ieskf_target.light_match_length_ratio_gate,
                   ieskf_target_defaults.light_match_length_ratio_gate},
         std::pair{&config.ieskf_target.light_match_angle_gate,
                   ieskf_target_defaults.light_match_angle_gate},
         std::pair{&config.ieskf_target.light_match_chi2_gate,
                   ieskf_target_defaults.light_match_chi2_gate},
         std::pair{&config.ieskf_target.match_gate,
                   ieskf_target_defaults.match_gate},
         std::pair{&config.ieskf_target.match_gate_not_all_init,
                   ieskf_target_defaults.match_gate_not_all_init},
         std::pair{&config.ieskf_target.initial_radius,
                   ieskf_target_defaults.initial_radius},
         std::pair{&config.ieskf_target.initial_radius_outpost,
                   ieskf_target_defaults.initial_radius_outpost},
         std::pair{&config.ieskf_target.initial_radius_base,
                   ieskf_target_defaults.initial_radius_base}}) {
    if (!positiveFinite(*value)) {
      *value = fallback;
    }
  }
  // 两个按长度缩放的系数允许取 0：此时 sigma 恒为 sigma_min_px，即 rmcs 的
  // 常数 R，而 sigma_min_px 已保证为正，R 不会退化。
  for (const auto& [value, fallback] : {
         std::pair{&config.ieskf_target.sigma_along_by_length,
                   ieskf_target_defaults.sigma_along_by_length},
         std::pair{&config.ieskf_target.sigma_perp_by_length,
                   ieskf_target_defaults.sigma_perp_by_length},
         std::pair{&config.ieskf_target.match_chi2_gate,
                   ieskf_target_defaults.match_chi2_gate},
         std::pair{&config.ieskf_target.weight_center_error,
                   ieskf_target_defaults.weight_center_error},
         std::pair{&config.ieskf_target.weight_angle_error,
                   ieskf_target_defaults.weight_angle_error},
         std::pair{&config.ieskf_target.weight_side_length_error,
                   ieskf_target_defaults.weight_side_length_error}}) {
    if (!nonNegativeFinite(*value)) {
      *value = fallback;
    }
  }
  config.ieskf_target.match_gate_not_all_init = std::max(
    config.ieskf_target.match_gate_not_all_init,
    config.ieskf_target.match_gate);
  // 端点观测和 PnP 必须引用同一套物理板尺寸。
  config.ieskf_target.armor = config.armor;

  const L5Control::FireConfig fire_defaults;
  if (!positiveFinite(config.fire.armor_width_small)) {
    config.fire.armor_width_small = fire_defaults.armor_width_small;
  }
  if (!positiveFinite(config.fire.armor_width_big)) {
    config.fire.armor_width_big = fire_defaults.armor_width_big;
  }
  if (!positiveFinite(config.fire.armor_height)) {
    config.fire.armor_height = fire_defaults.armor_height;
  }
  if (!std::isfinite(config.fire.hit_margin_ratio) ||
      config.fire.hit_margin_ratio <= 0.0 ||
      config.fire.hit_margin_ratio > 1.0) {
    config.fire.hit_margin_ratio = fire_defaults.hit_margin_ratio;
  }
  if (!positiveFinite(config.fire.min_yaw_tolerance)) {
    config.fire.min_yaw_tolerance = fire_defaults.min_yaw_tolerance;
  }
  if (!positiveFinite(config.fire.min_pitch_tolerance)) {
    config.fire.min_pitch_tolerance = fire_defaults.min_pitch_tolerance;
  }
  const RuntimeSafetyConfig runtime_defaults;
  if (!std::isfinite(config.runtime.command_jump_threshold) ||
      config.runtime.command_jump_threshold < 0.0) {
    config.runtime.command_jump_threshold =
      runtime_defaults.command_jump_threshold;
  }

  config.debug.overlay_every = std::max(config.debug.overlay_every, 1);
}

}  // namespace

AutoAimConfig loadAutoAimConfig(const std::string& path)
{
  AutoAimConfig config;
  if (!std::filesystem::exists(path)) {
    L6Telemetry::logWarn("auto-aim config not found, using defaults", path);
    return config;
  }

  const YAML::Node root = YAML::LoadFile(path);
  if (root["mode"]) {
    const int mode = root["mode"].as<int>();
    if (mode < 1 || mode > 4) {
      throw std::runtime_error(
        "mode must be 1 (armor), 2 (small rune), 3 (big rune), or 4 (heavy armor)");
    }
    config.mode = static_cast<AimMode>(mode);
  }
  const YAML::Node heavy = root["heavy"];
  if (heavy) {
    if (!heavy.IsMap()) {
      throw std::runtime_error("heavy must be a map");
    }
    const YAML::Node center_aim = heavy["center_aim"];
    if (center_aim) {
      if (!center_aim.IsMap()) {
        throw std::runtime_error("heavy.center_aim must be a map");
      }
      readValue(center_aim, "enter_spin_rps", config.heavy.center_aim.enter_spin_rps);
      readValue(center_aim, "exit_spin_rps", config.heavy.center_aim.exit_spin_rps);
      readValue(center_aim, "max_center_angle_deg", config.heavy.center_aim.max_center_angle_deg);
      readValue(
        center_aim, "use_ballistic_plate_hit_gate",
        config.heavy.center_aim.use_ballistic_plate_hit_gate);
      readValue(center_aim, "settle_yaw_deg", config.heavy.center_aim.settle_yaw_deg);
      readValue(center_aim, "settle_pitch_deg", config.heavy.center_aim.settle_pitch_deg);
      readValue(center_aim, "lock_stable_frames", config.heavy.center_aim.lock_stable_frames);
    }

    const YAML::Node ballistic = heavy["ballistic"];
    if (ballistic) {
      if (!ballistic.IsMap()) {
        throw std::runtime_error("heavy.ballistic must be a map");
      }
      readValue(ballistic, "bullet_diameter_m", config.heavy.bullet_diameter_m);
      readValue(
        ballistic, "quadratic_drag_coefficient_per_m",
        config.heavy.quadratic_drag_coefficient_per_m);
      readValue(
        ballistic, "linear_drag_coefficient_per_s",
        config.heavy.linear_drag_coefficient_per_s);
      readValue(ballistic, "enable_air_resistance", config.heavy.enable_air_resistance);
      readValue(ballistic, "default_bullet_speed_mps", config.heavy.default_bullet_speed_mps);
      readValue(ballistic, "min_bullet_speed_mps", config.heavy.min_bullet_speed_mps);
      readValue(ballistic, "max_bullet_speed_mps", config.heavy.max_bullet_speed_mps);
      readValue(ballistic, "speed_outlier_jump_mps", config.heavy.speed_outlier_jump_mps);
      readValue(ballistic, "speed_filter_window", config.heavy.speed_filter_window);
      if (ballistic["muzzle_offset_barrel_m"]) {
        const YAML::Node offset = ballistic["muzzle_offset_barrel_m"];
        if (!offset.IsSequence() || offset.size() != 3) {
          throw std::runtime_error(
            "heavy.ballistic.muzzle_offset_barrel_m must be a 3-element sequence [L_x, d_y, d_z]");
        }
        config.heavy.muzzle_offset_barrel_m = Eigen::Vector3d{
          offset[0].as<double>(), offset[1].as<double>(), offset[2].as<double>()};
      }
    }

    const YAML::Node latency = heavy["latency"];
    if (latency) {
      if (!latency.IsMap()) {
        throw std::runtime_error("heavy.latency must be a map");
      }
      if (latency["fire_delay_s"]) {
        const double delay = latency["fire_delay_s"].as<double>();
        config.heavy.high_speed_fire_delay_s = delay;
        config.heavy.low_speed_fire_delay_s = delay;
      }
      readValue(latency, "high_speed_fire_delay_s", config.heavy.high_speed_fire_delay_s);
      readValue(latency, "low_speed_fire_delay_s", config.heavy.low_speed_fire_delay_s);
      readValue(latency, "decision_speed_rad_s", config.heavy.decision_speed_rad_s);
    }

    const YAML::Node mpc = heavy["mpc"];
    if (mpc) {
      if (!mpc.IsMap()) {
        throw std::runtime_error("heavy.mpc must be a map");
      }
      readValue(mpc, "enable", config.heavy.mpc_enable);
      readValue(mpc, "max_iterations", config.heavy.mpc_max_iterations);
      readValue(mpc, "yaw_min_acceleration_rad_s2", config.heavy.yaw_min_acceleration_rad_s2);
      readValue(mpc, "yaw_max_acceleration_rad_s2", config.heavy.yaw_max_acceleration_rad_s2);
      readValue(mpc, "pitch_min_acceleration_rad_s2", config.heavy.pitch_min_acceleration_rad_s2);
      readValue(mpc, "pitch_max_acceleration_rad_s2", config.heavy.pitch_max_acceleration_rad_s2);
    }

    const YAML::Node heavy_fire = heavy["fire"];
    if (heavy_fire) {
      if (!heavy_fire.IsMap()) {
        throw std::runtime_error("heavy.fire must be a map");
      }
      readValue(heavy_fire, "stop_fire_on_temp_lost", config.heavy.stop_fire_on_temp_lost);
      readValue(heavy_fire, "stop_fire_on_aim_error", config.heavy.stop_fire_on_aim_error);
      readValue(heavy_fire, "hit_margin_ratio", config.heavy.hit_margin_ratio);
      readValue(
        heavy_fire, "bullet_radius_margin_scale", config.heavy.bullet_radius_margin_scale);
      readDegrees(heavy_fire, "min_yaw_tolerance_deg", config.heavy.min_yaw_tolerance);
      readDegrees(heavy_fire, "min_pitch_tolerance_deg", config.heavy.min_pitch_tolerance);
    }
  }
  const YAML::Node rune = root["rune"];
  if (rune) {
    const auto detector = rune["detector"];
    if (detector && !detector.IsMap()) throw std::runtime_error("rune.detector must be a map");
    if (detector && detector["backend"] && detector["backend"].as<std::string>() != "scut")
      throw std::runtime_error("rune.detector.backend supports only scut");
    config.rune.scut_detector = Rune::ScutContourConfig::fromYaml(
        detector ? detector["scut"] : YAML::Node{}, rune["geometry"]);
    config.rune.image_refiner = Rune::ImageRefinerConfig::fromYaml(rune["image_refiner"]);
    if (const auto tracking=rune["big_sector_tracking"]) {
      if (!tracking.IsMap()) throw std::runtime_error("rune.big_sector_tracking must be a map");
      auto& filter=config.rune.estimator.filter;
      readValue(tracking,"hold_ms",filter.big_sector_hold_ms);
      readValue(tracking,"confirmation_ms",filter.big_sector_confirmation_ms);
      if (filter.big_sector_hold_ms<=0 || filter.big_sector_confirmation_ms<=0)
        throw std::runtime_error("rune.big_sector_tracking times must be positive milliseconds");
    }
    const auto geometry = rune["geometry"];
    if (geometry) {
      if (geometry["radius_m"]) config.rune.geometry.radius_m = geometry["radius_m"].as<double>();
      if (geometry["armor_half_width_m"]) config.rune.geometry.armor_half_width_m = geometry["armor_half_width_m"].as<double>();
      if (geometry["armor_half_height_m"]) config.rune.geometry.armor_half_height_m = geometry["armor_half_height_m"].as<double>();
      if (geometry["center_r_z_offset_m"]) config.rune.geometry.center_r_z_offset_m = geometry["center_r_z_offset_m"].as<double>();
      for (const double value : {config.rune.geometry.radius_m,
                                config.rune.geometry.armor_half_width_m,
                                config.rune.geometry.armor_half_height_m}) {
        if (!std::isfinite(value) || value < 0) throw std::runtime_error("rune.geometry must contain finite, non-negative measured dimensions");
      }
      if (!std::isfinite(config.rune.geometry.center_r_z_offset_m) ||
          (config.rune.geometry.radius_m > 0 &&
           std::abs(config.rune.geometry.center_r_z_offset_m) >= config.rune.geometry.radius_m)) {
        throw std::runtime_error("rune.geometry.center_r_z_offset_m must be finite and smaller than radius_m");
      }
      readRuneNumberedAnchors(geometry["numbered_anchors_m"],config.rune.geometry);
    }
    if (rune["mpc_enable"]) config.rune.mpc_enable = rune["mpc_enable"].as<bool>();
    if (rune["small_warmup_s"]) config.rune.planning.small_warmup_s = rune["small_warmup_s"].as<double>();
    if (rune["big_warmup_s"]) config.rune.planning.big_warmup_s = rune["big_warmup_s"].as<double>();
    const auto fire = rune["fire"];
    if (fire) {
      if (fire["aim_settle_s"]) config.rune.fire.aim_settle_s = fire["aim_settle_s"].as<double>();
      if (fire["idle_duration_s"]) config.rune.fire.idle_duration_s = fire["idle_duration_s"].as<double>();
      if (fire["shoot_duration_s"]) config.rune.fire.shoot_duration_s = fire["shoot_duration_s"].as<double>();
      if (fire["min_shot_interval_s"]) config.rune.fire.min_shot_interval_s = fire["min_shot_interval_s"].as<double>();
      if (fire["max_yaw_error_rad"]) config.rune.fire.max_yaw_error_rad = fire["max_yaw_error_rad"].as<double>();
      if (fire["max_pitch_error_rad"]) config.rune.fire.max_pitch_error_rad = fire["max_pitch_error_rad"].as<double>();
    }
  }
  const YAML::Node inference = root["inference"];
  if (!inference) {
    L6Telemetry::logWarn("auto-aim inference config missing, using defaults", path);
  } else {
    if (inference["backend"]) {
      const std::string name = inference["backend"].as<std::string>();
      const auto backend = L2Perception::parseBackend(name);
      if (!backend) {
        throw std::runtime_error(
          "inference.backend must be 'openvino' or 'tensorrt'; got " + name);
      }
      config.inference_backend = *backend;
    }
    if (inference["model_path"]) {
      config.model_path = inference["model_path"].as<std::string>();
    }
    if (inference["device"]) {
      config.inference_device = inference["device"].as<std::string>();
    }

    // 后端调度参数。只影响编译期的算子调度，不改变数值结果——所以调这些
    // 不需要重新验证识别精度，但必须重新测帧耗时。
    //
    // 后三项只有 CPU 插件认识，device 是 GPU 时后端会静默跳过（GPU 插件收到
    // 会抛异常而不是忽略，过滤逻辑在 openvino_backend.cpp 里）。
    readValue(inference, "latency_hint", config.inference.latency_hint);
    readValue(inference, "num_threads", config.inference.inference_num_threads);
    if (inference["scheduling_core_type"]) {
      const std::string type = inference["scheduling_core_type"].as<std::string>();
      if (type == "any") {
        config.inference.scheduling_core_type = L2Perception::SchedulingCoreType::Any;
      } else if (type == "pcore") {
        config.inference.scheduling_core_type =
          L2Perception::SchedulingCoreType::PCoreOnly;
      } else if (type == "ecore") {
        config.inference.scheduling_core_type =
          L2Perception::SchedulingCoreType::ECoreOnly;
      } else {
        throw std::runtime_error(
          "inference.scheduling_core_type must be 'any', 'pcore' or 'ecore'; got " + type);
      }
    }
    // 缺省表示不下发该属性，保持 OpenVINO 默认；写 true/false 才显式指定。
    if (inference["enable_hyper_threading"]) {
      config.inference.enable_hyper_threading =
        inference["enable_hyper_threading"].as<bool>();
    }

    // 模型格式参数。这两项改错会直接改变推理结果，不是性能项：颜色顺序要和
    // 训练时一致，归一化除数要和导出时一致。宿主侧输入恒为 uint8 NHWC BGR。
    if (inference["model_color_order"]) {
      const std::string order = inference["model_color_order"].as<std::string>();
      if (order == "rgb" || order == "RGB") {
        config.inference.model_color_order = L2Perception::ModelColorOrder::Rgb;
      } else if (order == "bgr" || order == "BGR") {
        config.inference.model_color_order = L2Perception::ModelColorOrder::Bgr;
      } else {
        throw std::runtime_error(
          "inference.model_color_order must be 'rgb' or 'bgr'; got " + order);
      }
    }
    readValue(
      inference, "normalization_divisor", config.inference.normalization_divisor);
    if (!(config.inference.normalization_divisor > 0.0F)) {
      throw std::runtime_error("inference.normalization_divisor must be positive");
    }

    // 输出契约只能整组由 layout 选；阈值在预设之上覆盖，顺序不能反。auto 时
    // 预设要等模型加载后才定，这里只记下来，makeDetector 再覆盖一次。
    const YAML::Node decoder = inference["decoder"];
    if (decoder && decoder["layout"]) {
      const std::string layout = decoder["layout"].as<std::string>();
      if (layout == "auto") {
        config.auto_layout = true;
      } else {
        const auto preset = L2Perception::decoderPreset(layout);
        if (!preset) {
          throw std::runtime_error(
            "inference.decoder.layout must be 'auto', 'yolov5_22' or 'yolov8_21'; got " +
            layout);
        }
        config.decoder = *preset;
      }
    }
    DecoderThresholds& thresholds = config.decoder_thresholds;
    readValue(decoder, "confidence_threshold", thresholds.confidence_threshold);
    readValue(decoder, "minimum_confidence", thresholds.minimum_confidence);
    readValue(decoder, "nms_iou_threshold", thresholds.nms_iou_threshold);
    readValue(decoder, "nms_score_threshold", thresholds.nms_score_threshold);
    applyThresholds(thresholds, config.decoder);
  }

  // 三个单列字段是同一份配置的一部分，回填进去，构造 Backend 时只传一个结构体。
  config.inference.model_path = config.model_path;
  config.inference.device = config.inference_device;

  const YAML::Node armor = root["armor"];
  readValue(armor, "small_width_m", config.armor.small_width);
  readValue(armor, "big_width_m", config.armor.big_width);
  readValue(armor, "height_m", config.armor.height);

  const YAML::Node refiner = root["refiner"];
  readValue(refiner, "enable", config.refiner.enable);
  readValue(refiner, "binary_threshold", config.refiner.binary_threshold);
  readValue(refiner, "min_lightbar_length_px", config.refiner.min_lightbar_length_px);
  readValue(refiner, "max_angle_error_deg", config.refiner.max_angle_error_deg);
  readValue(refiner, "min_lightbar_ratio", config.refiner.min_lightbar_ratio);
  readValue(refiner, "max_lightbar_ratio", config.refiner.max_lightbar_ratio);
  readValue(refiner, "max_endpoint_distance_px", config.refiner.max_endpoint_distance_px);

  const YAML::Node light_finder = root["light_finder"];
  readValue(light_finder, "max_angle_deg", config.light_finder.max_angle_deg);
  readValue(light_finder, "min_length_px", config.light_finder.min_length);
  readValue(light_finder, "armor_margin", config.light_finder.armor_margin);
  readValue(
    light_finder, "color_ratio_threshold", config.light_finder.color_ratio_threshold);
  readValue(
    light_finder, "profile_half_width_ratio", config.light_finder.profile_half_width_ratio);
  readValue(
    light_finder, "profile_half_width_min_px", config.light_finder.profile_half_width_min_px);
  readValue(light_finder, "profile_extend_ratio", config.light_finder.profile_extend_ratio);
  readValue(light_finder, "profile_min_contrast", config.light_finder.profile_min_contrast);
  readValue(light_finder, "profile_saturation", config.light_finder.profile_saturation);
  readValue(light_finder, "profile_diff_gain", config.light_finder.profile_diff_gain);
  readValue(light_finder, "profile_end_level", config.light_finder.profile_end_level);
  readValue(
    light_finder, "profile_max_residual_px", config.light_finder.profile_max_residual_px);

  const YAML::Node ieskf = root["ieskf"];
  readValue(ieskf, "robust_corners", config.ieskf_target.robust_corners);
  readValue(ieskf, "corner_nis_gate", config.ieskf_target.corner_nis_gate);
  readValue(ieskf, "corner_max_variance_scale", config.ieskf_target.corner_max_variance_scale);
  readValue(ieskf, "tracking_thres", config.ieskf_tracker.tracking_thres);
  readValue(ieskf, "lost_time_thres", config.ieskf_tracker.lost_time_thres);
  readValue(
    ieskf, "lost_time_thres_outpost", config.ieskf_tracker.lost_time_thres_outpost);
  readMillisecondsAsSeconds(ieskf, "max_frame_gap_ms", config.ieskf_tracker.max_frame_gap);
  readMillisecondsAsSeconds(
    ieskf, "temp_lost_predict_ms", config.ieskf_tracker.temp_lost_predict_time);
  readValue(ieskf, "init_roi", config.ieskf_tracker.init_roi);
  readValue(ieskf, "iteration_num", config.ieskf_target.iteration_num);
  readVector3(
    ieskf, "body_acceleration", config.ieskf_target.noise.body_acceleration);
  readValue(
    ieskf, "yaw_acceleration", config.ieskf_target.noise.yaw_acceleration);
  readVector3(
    ieskf, "outpost_body_acceleration",
    config.ieskf_target.noise.outpost_body_acceleration);
  readValue(
    ieskf, "outpost_yaw_acceleration",
    config.ieskf_target.noise.outpost_yaw_acceleration);
  readValue(ieskf, "radius_noise", config.ieskf_target.noise.radius);
  readValue(ieskf, "height_noise", config.ieskf_target.noise.height);
  readValue(
    ieskf, "outpost_height_noise", config.ieskf_target.noise.outpost_height);
  readValue(ieskf, "roll_pitch_noise", config.ieskf_target.noise.roll_pitch);
  readValue(
    ieskf, "sigma_along_by_length", config.ieskf_target.sigma_along_by_length);
  readValue(
    ieskf, "sigma_perp_by_length", config.ieskf_target.sigma_perp_by_length);
  readValue(ieskf, "sigma_min_px", config.ieskf_target.sigma_min_px);
  readValue(
    ieskf, "isolated_light_sigma_scale",
    config.ieskf_target.isolated_light_sigma_scale);
  readValue(
    ieskf, "armor_lights_depth_diff_sigma",
    config.ieskf_target.armor_lights_depth_diff_sigma);
  readValue(
    ieskf, "enable_lights_measure",
    config.ieskf_target.enable_lights_measure);
  readValue(
    ieskf, "light_match_length_ratio_gate",
    config.ieskf_target.light_match_length_ratio_gate);
  readValue(
    ieskf, "light_match_angle_gate",
    config.ieskf_target.light_match_angle_gate);
  readValue(
    ieskf, "light_match_chi2_gate", config.ieskf_target.light_match_chi2_gate);
  readValue(
    ieskf, "light_match_require_jumped",
    config.ieskf_target.light_match_require_jumped);
  readValue(ieskf, "match_gate", config.ieskf_target.match_gate);
  readValue(
    ieskf, "match_gate_not_all_init", config.ieskf_target.match_gate_not_all_init);
  readValue(ieskf, "match_chi2_gate", config.ieskf_target.match_chi2_gate);
  readValue(
    ieskf, "weight_center_error", config.ieskf_target.weight_center_error);
  readValue(
    ieskf, "weight_angle_error", config.ieskf_target.weight_angle_error);
  readValue(
    ieskf, "weight_side_length_error", config.ieskf_target.weight_side_length_error);
  readValue(ieskf, "initial_radius", config.ieskf_target.initial_radius);
  readValue(
    ieskf, "initial_radius_outpost", config.ieskf_target.initial_radius_outpost);
  readValue(
    ieskf, "initial_radius_base", config.ieskf_target.initial_radius_base);

  const YAML::Node fire = root["fire"];
  readValue(fire, "shoot_enable", config.fire.shoot_enable);
  // 装甲板、大小符共用顶层开火开关；rune.fire 只保留专用门限和节拍。
  config.rune.fire.shoot_enable = config.fire.shoot_enable;
  config.rune.planning.shoot_enable = config.fire.shoot_enable;
  readValue(fire, "stop_fire_on_temp_lost", config.fire.stop_fire_on_temp_lost);
  readValue(fire, "stop_fire_on_aim_error", config.fire.stop_fire_on_aim_error);
  readValue(fire, "armor_width_small_m", config.fire.armor_width_small);
  readValue(fire, "armor_width_big_m", config.fire.armor_width_big);
  readValue(fire, "armor_height_m", config.fire.armor_height);
  readValue(fire, "hit_margin_ratio", config.fire.hit_margin_ratio);
  readDegrees(
    fire, "min_yaw_tolerance_deg", config.fire.min_yaw_tolerance);
  readDegrees(
    fire, "min_pitch_tolerance_deg", config.fire.min_pitch_tolerance);

  const YAML::Node runtime = root["runtime"];
  readDegrees(
    runtime, "command_jump_deg", config.runtime.command_jump_threshold);
  readValue(runtime, "armor_pipeline", config.runtime.armor_pipeline);
  readValue(runtime, "pose_detection_overlap", config.runtime.pose_detection_overlap);
  readValue(runtime, "pipeline_max_result_age_ms", config.runtime.pipeline_max_result_age_ms);
  if (!std::isfinite(config.runtime.pipeline_max_result_age_ms) ||
      config.runtime.pipeline_max_result_age_ms <= 0.0) {
    throw std::runtime_error("runtime.pipeline_max_result_age_ms must be positive and finite");
  }

  const YAML::Node debug = root["debug"];
  readValue(debug, "overlay", config.debug.overlay);
  readValue(debug, "overlay_every", config.debug.overlay_every);
  readValue(debug, "plot", config.debug.plot);
  readValue(debug, "plot_host", config.debug.plot_host);
  readValue(debug, "plot_port", config.debug.plot_port);

  normalize(config);

  L6Telemetry::logInfo(
    "auto-aim config loaded", path,
    std::string{L2Perception::backendName(config.inference_backend)},
    config.model_path.string(), config.inference_device);
  return config;
}

void applyHeavyModeOverrides(
  const AutoAimConfig& auto_aim_config,
  L4Planning::PlannerTuning& planner_tuning,
  L5Control::FireConfig& fire_config)
{
  if (auto_aim_config.mode != AimMode::HeavyArmor) {
    return;
  }
  const HeavyArmorConfig& heavy = auto_aim_config.heavy;

  // 1) 发射延迟覆写
  planner_tuning.latency.high_speed_fire_delay = heavy.high_speed_fire_delay_s;
  planner_tuning.latency.low_speed_fire_delay = heavy.low_speed_fire_delay_s;
  if (heavy.decision_speed_rad_s) {
    planner_tuning.latency.decision_speed = *heavy.decision_speed_rad_s;
  }

  // 2) 42mm 大弹丸弹道与弹速滤波覆写
  planner_tuning.default_bullet_speed = heavy.default_bullet_speed_mps;
  planner_tuning.bullet_speed_filter.min_speed_mps = heavy.min_bullet_speed_mps;
  planner_tuning.bullet_speed_filter.max_speed_mps = heavy.max_bullet_speed_mps;
  planner_tuning.bullet_speed_filter.outlier_jump_mps = heavy.speed_outlier_jump_mps;
  planner_tuning.bullet_speed_filter.window_size = heavy.speed_filter_window;

  auto& planner = planner_tuning.planner;
  planner.bullet_diameter = heavy.bullet_diameter_m;
  planner.bullet_radius_margin_scale = heavy.bullet_radius_margin_scale;
  planner.enable_air_resistance = heavy.enable_air_resistance.value_or(true);
  planner.quadratic_drag_coefficient = heavy.quadratic_drag_coefficient_per_m;
  if (heavy.linear_drag_coefficient_per_s) {
    planner.linear_drag_coefficient = *heavy.linear_drag_coefficient_per_s;
  }
  if (heavy.muzzle_offset_barrel_m) {
    planner.muzzle_offset_barrel = *heavy.muzzle_offset_barrel_m;
  }

  // 3) 锁心等板规划覆写：始终瞄准预测车辆中心正前缘，关闭板内偏心瞄点
  planner.center_aim = heavy.center_aim;
  planner.center_aim.enable = true;
  planner.in_plate_aim.enable = false;
  planner.in_plate_aim.hit_margin_ratio = heavy.hit_margin_ratio;
  if (planner.in_plate_aim.aim_margin_ratio > planner.in_plate_aim.hit_margin_ratio) {
    planner.in_plate_aim.aim_margin_ratio = planner.in_plate_aim.hit_margin_ratio;
  }
  const double effective_aim_ratio =
    planner.in_plate_aim.aim_margin_ratio > 0.0
      ? planner.in_plate_aim.aim_margin_ratio
      : planner.in_plate_aim.hit_margin_ratio;
  const double min_plate_half =
    0.5 * std::min({planner.in_plate_aim.small_width,
                    planner.in_plate_aim.large_width,
                    planner.in_plate_aim.height})
    * effective_aim_ratio;
  if (std::isfinite(min_plate_half) && min_plate_half > 0.0
      && planner.in_plate_aim.edge_margin >= min_plate_half) {
    planner.in_plate_aim.edge_margin = 0.5 * min_plate_half;
  }

  // 4) 重装云台 MPC 覆写
  planner.enable_mpc = heavy.mpc_enable;
  planner.mpc_max_iterations = heavy.mpc_max_iterations;
  planner.min_yaw_acceleration = heavy.yaw_min_acceleration_rad_s2;
  planner.max_yaw_acceleration = heavy.yaw_max_acceleration_rad_s2;
  planner.min_pitch_acceleration = heavy.pitch_min_acceleration_rad_s2;
  planner.max_pitch_acceleration = heavy.pitch_max_acceleration_rad_s2;

  // 5) L5 重装火控覆写（保留顶层 fire.shoot_enable，持续置 shoot=1）
  fire_config.stop_fire_on_temp_lost = heavy.stop_fire_on_temp_lost;
  fire_config.stop_fire_on_aim_error = heavy.stop_fire_on_aim_error;
  fire_config.hit_margin_ratio = heavy.hit_margin_ratio;
  fire_config.bullet_diameter = heavy.bullet_diameter_m;
  fire_config.bullet_radius_margin_scale = heavy.bullet_radius_margin_scale;
  fire_config.use_ballistic_plate_hit_gate = heavy.center_aim.use_ballistic_plate_hit_gate;
  fire_config.min_yaw_tolerance = heavy.min_yaw_tolerance;
  fire_config.min_pitch_tolerance = heavy.min_pitch_tolerance;

  // 6) 覆写后统一重校验，避免非法重装参数流入实机运行
  L4Planning::validatePlannerTuning(planner_tuning);
  if (!std::isfinite(fire_config.hit_margin_ratio)
      || fire_config.hit_margin_ratio <= 0.0
      || fire_config.hit_margin_ratio > 1.0
      || !std::isfinite(fire_config.bullet_diameter)
      || fire_config.bullet_diameter < 0.0
      || !std::isfinite(fire_config.bullet_radius_margin_scale)
      || fire_config.bullet_radius_margin_scale < 0.0
      || !positiveFinite(fire_config.min_yaw_tolerance)
      || !positiveFinite(fire_config.min_pitch_tolerance)) {
    throw std::invalid_argument("heavy fire configuration contains invalid values");
  }
}

void applyThresholds(
  const DecoderThresholds& thresholds, L2Perception::ArmorDecoderConfig& decoder)
{
  // 越界不会报错，只会静默失效：置信度阈值 >= 1 一块板也检不出。越界时保留
  // 预设值而不是某个固定数：两种模型的置信度分布不同，回退值不能混用。
  for (const auto& [value, target] : {
         std::pair{thresholds.confidence_threshold, &decoder.confidence_threshold},
         std::pair{thresholds.minimum_confidence, &decoder.minimum_confidence},
         std::pair{thresholds.nms_iou_threshold, &decoder.nms_iou_threshold},
         std::pair{thresholds.nms_score_threshold, &decoder.nms_score_threshold}}) {
    if (value && *value >= 0.0F && *value <= 1.0F) {
      *target = *value;
    }
  }
}

}  // namespace runtime
