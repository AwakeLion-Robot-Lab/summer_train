#pragma once

#include "l3_planning/types.hpp"

#include <Eigen/Core>

#include <array>
#include <string>

namespace L1Sensor {
struct RobotState;
}

namespace L3Estimation {
struct TargetState;
}

namespace L4Planning {

// 从目标状态、自身状态与延迟信息提取 13 维左右旋对称动态窗口特征。
[[nodiscard]] DynamicWindowFeatures extractDynamicWindowFeatures(
  const L3Estimation::TargetState& target,
  const L1Sensor::RobotState& robot_state,
  const Eigen::Vector3d& barrel_translation,
  double system_delay_s) noexcept;

// 纯 Eigen 轻量 MLP（13 -> H1 -> H2 -> 3，SiLU + 物理硬约束输出头）。
struct DynamicWindowMlpModel {
  static constexpr int kInputDim = 13;
  static constexpr int kOutputDim = 3;

  Eigen::VectorXd input_mean;
  Eigen::VectorXd input_std;
  Eigen::VectorXd input_min;
  Eigen::VectorXd input_max;

  Eigen::MatrixXd w1;
  Eigen::VectorXd b1;
  Eigen::MatrixXd w2;
  Eigen::VectorXd b2;
  Eigen::MatrixXd w3;
  Eigen::VectorXd b3;

  bool loaded{false};
  std::string loaded_path{};

  [[nodiscard]] bool loadFromFile(const std::string& path) noexcept;
  [[nodiscard]] Eigen::Vector3d inferRaw(const std::array<double, kInputDim>& x) const noexcept;
};

class DynamicWindowPolicy {
public:
  [[nodiscard]] DynamicWindow update(
    const DynamicWindowConfig& config,
    const DynamicWindowFeatures& features,
    double dt_seconds);

  void reset() noexcept;

  [[nodiscard]] bool mlpLoaded() const noexcept { return mlp_.loaded; }

private:
  DynamicWindow previous_{};
  bool initialized_{false};
  bool prev_center_lock_{false};
  std::array<double, 3> rate_history_{0.0, 0.0, 0.0};
  int rate_history_count_{0};
  DynamicWindowMlpModel mlp_{};
  std::string attempted_model_path_{};
};

}  // namespace L4Planning
