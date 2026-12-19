#pragma once

#include "l2_estimation/armor/eskf_target.hpp"

#include <Eigen/Core>

#include <array>
#include <chrono>
#include <optional>

namespace L3Estimation {

// 规划使用的只读状态副本：两组半径通过半径差表达，四板车使用奇偶两组高度差。
enum StateIndex : int {
  XC = 0,
  VX = 1,
  YC = 2,
  VY = 3,
  ZC = 4,
  VZ = 5,
  YAW = 6,
  YAW_RATE = 7,
  RADIUS = 8,
  RADIUS_OFFSET = 9,
  HEIGHT_OFFSET = 10,
  STATE_DIM = 11
};

using StateVector = Eigen::Matrix<double, STATE_DIM, 1>;
using StateCovariance = Eigen::Matrix<double, STATE_DIM, STATE_DIM>;

struct TargetState {
  int robot_id{-1};
  int armor_count{4};
  Eigen::Vector3d center{Eigen::Vector3d::Zero()};
  Eigen::Vector3d velocity{Eigen::Vector3d::Zero()};
  double yaw{0.0};
  double yaw_rate{0.0};
  double radius{0.0};
  double radius_offset{0.0};
  double height_offset{0.0}; // 1/3 号板相对 0/2 号板的高度差
  std::array<double, 3> three_armor_height_offsets{0.0, 0.0, 0.0};
  StateCovariance covariance{StateCovariance::Identity()};
  std::chrono::steady_clock::time_point timestamp{};
  // L4 owns an independent filter value. It must never predict on L3's live
  // tracker instance.
  std::optional<EskfTarget> filter_state;

  double armorHeightOffset(int id) const {
    if (armor_count == 3) return three_armor_height_offsets.at(id);
    return (id % 2 != 0) ? height_offset : 0.0;
  }
};

}  // namespace L3Estimation
