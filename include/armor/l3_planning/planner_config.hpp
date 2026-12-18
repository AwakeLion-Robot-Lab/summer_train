#pragma once

#include "l3_planning/latency_compensator.hpp"
#include "l3_planning/state.hpp"
#include "l3_planning/types.hpp"

#include <string>

namespace L4Planning {

// 下位机实测弹速门限与击发事件抗异常滤波参数。
struct BulletSpeedFilterConfig {
  double min_speed_mps{10.0};     // 低于此值判为未击发/卡弹异常
  double max_speed_mps{35.0};     // 高于此值判为传感器/协议异常
  double outlier_jump_mps{3.0};   // 相对当前中位数单发跳变超阈值则拒收
  int window_size{5};             // 有效击发样本中位数滑窗长度（>= 1）
};

// 需要现场标定或调参的 L4 配置集合。
struct PlannerTuning {
  PlannerConfig planner;
  LatencyConfig latency;
  ArmorScoreWeights armor_score_weights;
  // 下位机弹速无效时用于弹道跟随和开火判定的配置回退值。
  // 运行时仍会记录正在使用回退值，便于排查下位机弹速。
  double default_bullet_speed{27.0}; // m/s
  BulletSpeedFilterConfig bullet_speed_filter;
  double facing_angle_good{5.0}; // degree
  double facing_angle_bad{25.0}; // degree
};

// 校验整套 L4 配置合法性；非法值或矛盾区间抛出 std::invalid_argument。
void validatePlannerTuning(const PlannerTuning& tuning);

// 从 YAML 加载 L4 人工调节参数。字段缺失时沿用结构体默认值；字段类型
// 错误或组合不合法时抛出异常，避免带着危险参数继续运行。
[[nodiscard]] PlannerTuning loadPlannerTuning(
  const std::string& config_path);

}  // namespace L4Planning
