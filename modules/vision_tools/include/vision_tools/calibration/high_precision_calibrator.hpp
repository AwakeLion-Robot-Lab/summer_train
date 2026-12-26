#pragma once

#include <array>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace vision_tools {

enum class CalibrationPatternType {
  Checkerboard,
  SymmetricCircles,
  AsymmetricCircles,
};

std::string toString(CalibrationPatternType pattern);
CalibrationPatternType parseCalibrationPatternType(const std::string& text);

struct CoverageMetrics {
  double x_progress{};
  double y_progress{};
  double size_progress{};
  double skew_progress{};
  // Top-left, top-right, bottom-left, bottom-right outer corner coverage flags.
  std::array<bool, 4> corner_quadrants{};
  int grid_cols{6};
  int grid_rows{4};
  std::vector<int> grid_counts;
  double min_area_ratio{};
  double max_area_ratio{};
  double scale_ratio{};
  double center_span_x{};
  double center_span_y{};
};

struct ScannedImageInfo {
  std::filesystem::path path;
  bool detected{};
  bool quality_passed{};
  double sharpness{};
  double contrast{};
  double board_area_ratio{};
  double center_x_norm{};
  double center_y_norm{};
  double skew{};
  std::string rejection_reason;
};

struct DatasetScanResult {
  cv::Size image_size{};
  std::size_t discovered_images{};
  std::size_t detected_images{};
  std::size_t quality_images{};
  CoverageMetrics coverage;
  std::vector<ScannedImageInfo> images;
};

struct CameraCalibratorOptions {
  std::filesystem::path input_directory;
  std::filesystem::path output_root{"calibration_results"};
  CalibrationPatternType pattern_type{CalibrationPatternType::Checkerboard};
  cv::Size pattern_size{10, 7};
  double square_size{15.0};
  std::size_t max_views{1000};
  std::size_t min_views{20};
  double max_sharpness{5.0};
  double min_contrast{30.0};
  double min_board_area_ratio{0.005};
  int bootstrap_iterations{0};
  bool use_releasing_object{false};
  bool preview{false};
  std::function<void(const std::string&)> progress;
};

struct CameraCalibratorResult {
  std::filesystem::path output_directory;
  cv::Size image_size{};
  cv::Mat camera_matrix;
  cv::Mat distortion_coefficients;
  std::string distortion_model;
  std::size_t discovered_images{};
  std::size_t detected_images{};
  std::size_t quality_images{};
  std::size_t selected_images{};
  std::size_t used_images{};
  double rms{};
  double cross_validation_rms{};
  double per_view_p95{};
  double standard_rms{};
  double max_board_deviation{};
  bool used_releasing_object{};
  CoverageMetrics coverage;
  bool quality_passed{};
  std::vector<std::string> warnings;
};

// Fast pre-calibration scan: detects corners, evaluates image quality, and
// computes ROS-style 4D coverage (X/Y/Size/Skew) + spatial heatmap grid.
DatasetScanResult scanCalibrationImages(
  const CameraCalibratorOptions& options);

// Formats DatasetScanResult as JSON for Web/CLI tooling.
std::string formatScanResultJson(const DatasetScanResult& scan);

// Batch-calibrates a pinhole camera from camera_capture saver images.
// The pattern dimensions are OpenCV inner-corner counts for checkerboards
// (an 11x8-square checkerboard is 10x7 here), or circle counts for circle grids.
// A unique result directory is created below options.output_root.
CameraCalibratorResult calibrateCameraImages(
  const CameraCalibratorOptions& options);

}  // namespace vision_tools
