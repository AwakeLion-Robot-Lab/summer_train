#pragma once

#include "l1_perception/armor/armor_decoder.hpp"
#include "l1_perception/armor/armor_refiner.hpp"
#include "l1_perception/armor/light_detector.hpp"
#include "l1_perception/inference/inference_backend.hpp"
#include "l2_estimation/armor/eskf_tracker.hpp"
#include "l2_estimation/armor/types.hpp"
#include "l3_planning/planner_config.hpp"
#include "l4_control/fire_decision.hpp"
#include "runtime/rune_runtime.hpp"

#include <Eigen/Core>
#include <filesystem>
#include <numbers>
#include <optional>
#include <string>

namespace runtime {

enum class AimMode { Armor = 1, SmallRune = 2, BigRune = 3, HeavyArmor = 4 };

[[nodiscard]] constexpr bool isArmorMode(AimMode mode) noexcept {
  return mode == AimMode::Armor || mode == AimMode::HeavyArmor;
}

[[nodiscard]] constexpr L1Sensor::WorkMode workMode(AimMode mode) {
  switch (mode) {
  case AimMode::Armor:
  case AimMode::HeavyArmor:
    return L1Sensor::WorkMode::AutoAim;
  case AimMode::SmallRune: return L1Sensor::WorkMode::SmallBuff;
  case AimMode::BigRune: return L1Sensor::WorkMode::BigBuff;
  }
  return L1Sensor::WorkMode::Idle;
}

// 重装模式（mode: 4，42mm / 45g 大弹丸 + 高速锁车心等板 / 低速与静止跟板）专用覆写配置。
struct HeavyArmorConfig {
  L4Planning::CenterAimConfig center_aim{
    .enable = true,
    .enter_spin_rps = 0.15,
    .exit_spin_rps = 0.12,
    .max_center_angle_deg = 12.0,
    .use_ballistic_plate_hit_gate = true,
    .settle_yaw_deg = 1.5,
    .settle_pitch_deg = 1.5,
    .lock_stable_frames = 2,
  };

  double bullet_diameter_m{0.042};
  double quadratic_drag_coefficient_per_m{0.00886};
  std::optional<double> linear_drag_coefficient_per_s;
  std::optional<bool> enable_air_resistance;
  double default_bullet_speed_mps{16.0};
  double min_bullet_speed_mps{10.0};
  double max_bullet_speed_mps{20.0};
  double speed_outlier_jump_mps{2.0};
  int speed_filter_window{3};
  std::optional<Eigen::Vector3d> muzzle_offset_barrel_m;

  double high_speed_fire_delay_s{0.080};
  double low_speed_fire_delay_s{0.080};
  std::optional<double> decision_speed_rad_s;

  bool mpc_enable{false};
  int mpc_max_iterations{50};
  double yaw_min_acceleration_rad_s2{-25.0};
  double yaw_max_acceleration_rad_s2{25.0};
  double pitch_min_acceleration_rad_s2{-40.0};
  double pitch_max_acceleration_rad_s2{40.0};

  bool stop_fire_on_temp_lost{true};
  bool stop_fire_on_aim_error{true};
  double hit_margin_ratio{0.85};
  double bullet_radius_margin_scale{1.0};
  double min_yaw_tolerance{1.0 * std::numbers::pi / 180.0};
  double min_pitch_tolerance{1.0 * std::numbers::pi / 180.0};
};

// 调试叠加层。实机默认全关：cv::imshow 在 1440x1080 上要几毫秒，直接计入
// image_to_plan；而且比赛用的 NUC 上根本没有显示器，无条件 namedWindow 会抛。
struct DebugConfig {
  bool overlay{false};
  // 每 N 帧画一次。画面只是用来目视对齐，不必每帧都画。
  int overlay_every{1};

  // PlotJuggler 遥测与 GUI 叠加层独立开关。
  bool plot{false};
  std::string plot_host{"127.0.0.1"};
  int plot_port{9870};

};

// runtime 调度与相邻控制命令的跳变保护；选板和开火规则由 L4/L5 负责。
struct RuntimeSafetyConfig {
  double command_jump_threshold{10.0 * std::numbers::pi / 180.0};
  bool armor_pipeline{true};
  bool pose_detection_overlap{true};
  double pipeline_max_result_age_ms{100.0};
};

// inference.decoder 里显式写出的阈值。layout 为 auto 时预设要等模型加载、按
// 输出形状认出来之后才定，阈值得在那之后覆盖上去，所以单独留一份。
struct DecoderThresholds {
  std::optional<float> confidence_threshold;
  std::optional<float> minimum_confidence;
  std::optional<float> nms_iou_threshold;
  std::optional<float> nms_score_threshold;
};

struct AutoAimConfig {
  AimMode mode{AimMode::Armor};
  HeavyArmorConfig heavy;
  RuneRuntimeConfig rune;
  // 整板检测模型，输出契约由 decoder 的 layout 指定。
  std::filesystem::path model_path{"model/armor_model/yolov5.xml"};
  std::string inference_device{"CPU"};
  L2Perception::InferenceBackendKind inference_backend{
    L2Perception::InferenceBackendKind::OpenVino};

  // 后端调度和模型格式参数。字段含义见 InferenceModelConfig，那里是唯一的
  // 权威定义，这里只负责从 YAML 搬运，不复制默认值以外的语义。
  //
  // model_path / device / backend 单列在上面是因为 runtime 自己也要用它们
  // 打日志和选后端；其余的只在构造 Backend 时透传，所以整个结构体直接放这。
  L2Perception::InferenceModelConfig inference;

  // 整板模型的输出契约与筛选阈值（inference.decoder），输出形状在构造
  // ArmorDetector 时核对。
  L2Perception::ArmorDecoderConfig decoder;
  // layout: auto 时为 true：decoder 里的契约作废，makeDetector 按模型输出形状
  // 选预设，再套上 decoder_thresholds。
  bool auto_layout{false};
  DecoderThresholds decoder_thresholds;
  // 整板网络四点的传统角点精修，参数沿用 9db3949。
  L2Perception::ArmorRefinerConfig refiner;
  // 侧边灯条：传统二值化检测的门限与判色阈值。这一路不走网络。
  L2Perception::LightFinderConfig light_finder;


  L3Estimation::ArmorConfig armor;
  L3Estimation::EskfTrackerConfig ieskf_tracker;
  L3Estimation::EskfTargetConfig ieskf_target;
  L5Control::FireConfig fire;
  RuntimeSafetyConfig runtime;
  DebugConfig debug;
};

// 缺失字段保留各层的安全默认值；特别是 shoot_enable 默认为 false。
[[nodiscard]] AutoAimConfig loadAutoAimConfig(const std::string& path);

// mode == HeavyArmor 时将 heavy 节的差异参数覆写到 planner_tuning 与 fire_config 并重新校验。
// 其他模式保持原样不做修改。
void applyHeavyModeOverrides(
  const AutoAimConfig& auto_aim_config,
  L4Planning::PlannerTuning& planner_tuning,
  L5Control::FireConfig& fire_config);

// 把写了的阈值盖到 decoder 上。越界的值（不在 [0, 1]）丢掉、保留预设的。
void applyThresholds(
  const DecoderThresholds& thresholds, L2Perception::ArmorDecoderConfig& decoder);

}  // namespace runtime
