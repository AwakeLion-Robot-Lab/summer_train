#pragma once

#include "vision_tools/calibration/high_precision_calibrator.hpp"

#include <Eigen/Geometry>
#include <opencv2/core.hpp>

#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

namespace vision_tools {

struct HandEyePoseSample {
  std::string filename;
  Eigen::Quaterniond q_world_barrel{Eigen::Quaterniond::Identity()};
  Eigen::Vector3d t_world_barrel{Eigen::Vector3d::Zero()};
};

struct HandEyeCalibratorOptions {
  std::filesystem::path input_directory;
  std::filesystem::path poses_file;  // Defaults to <input_directory>/poses.txt
  std::filesystem::path camera_yaml; // YAML containing `calibration:` intrinsics
  CalibrationPatternType pattern_type{CalibrationPatternType::Checkerboard};
  cv::Size pattern_size{11, 8};
  double square_size_mm{15.0};
  std::size_t min_views{8};
  std::string method{"auto"};  // auto / tsai / park / horaud / andreff / daniilidis
};

struct HandEyeMethodScore {
  std::string method;
  double board_rotation_rms_deg{};
  double board_translation_rms_mm{};
  double reprojection_rms_px{};
  bool valid{};
};

struct HandEyeCalibratorResult {
  Eigen::Matrix3d R_barrel_camera{Eigen::Matrix3d::Identity()};
  Eigen::Vector3d t_barrel_camera{Eigen::Vector3d::Zero()};
  // Mounting angular offset relative to nominal optical->barrel rotation,
  // expressed as ZYX (yaw, pitch, roll) in degrees in the barrel frame.
  Eigen::Vector3d install_rpy_deg{Eigen::Vector3d::Zero()};
  std::string selected_method;
  std::size_t total_samples{};
  std::size_t used_samples{};
  double board_rotation_rms_deg{};
  double board_translation_rms_mm{};
  double reprojection_rms_px{};
  double translation_condition_number{};
  bool quality_passed{};
  std::vector<std::string> warnings;
  std::vector<HandEyeMethodScore> method_scores;
  std::string yaml_snippet;
};

// Nominal rotation mapping OpenCV optical frame (z forward, x right, y down)
// to RoboMaster barrel frame (x forward, y left, z up).
Eigen::Matrix3d nominalOpticalToBarrelRotation() noexcept;

// Builds a valid SO(3) rotation from nominal optical->barrel plus small
// mounting angles (roll, pitch, yaw) in degrees in the barrel frame.
Eigen::Matrix3d composeBarrelCameraRotation(
  double roll_deg, double pitch_deg, double yaw_deg) noexcept;

// Extracts mounting offset (roll_deg, pitch_deg, yaw_deg) relative to nominal
// optical->barrel rotation.
Eigen::Vector3d decomposeBarrelCameraOffsetDeg(
  const Eigen::Matrix3d& R_barrel_camera) noexcept;

// Solves T_barrel_camera from paired (T_world_barrel, T_camera_board) observations.
HandEyeCalibratorResult solveHandEyeFromPoses(
  const std::vector<Eigen::Isometry3d>& T_world_barrel_list,
  const std::vector<Eigen::Isometry3d>& T_camera_board_list,
  const std::string& method = "auto");

// Runs full image-to-extrinsic hand-eye calibration from a directory of board
// images and a poses.txt file (`filename qw qx qy qz [tx ty tz]`).
HandEyeCalibratorResult calibrateHandEyeDirectory(
  const HandEyeCalibratorOptions& options);

std::string formatHandEyeResultJson(const HandEyeCalibratorResult& result);

}  // namespace vision_tools
