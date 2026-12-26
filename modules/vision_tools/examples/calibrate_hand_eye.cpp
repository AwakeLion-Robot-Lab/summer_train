#include "vision_tools/calibration/hand_eye_calibrator.hpp"

#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

#include <opencv2/core.hpp>

namespace {

const char* kCommandLineKeys =
  "{help h usage ? |                          | 显示命令行帮助}"
  "{@input-dir     |                          | 包含标定板图像与 poses.txt 的目录}"
  "{poses          |                          | 姿态文件路径，默认 <input-dir>/poses.txt}"
  "{camera-yaml c  | config/camera_config.yaml | 含相机内参的 YAML 路径}"
  "{pattern        | checkerboard             | 标定板类型: checkerboard / symmetric_circles / asymmetric_circles}"
  "{cols           | 11                       | 棋盘格内角点列数}"
  "{rows           | 8                        | 棋盘格内角点行数}"
  "{square-size    | 15.0                     | 棋盘格单格边长（mm）}"
  "{min-views      | 8                        | 最少有效视角数}"
  "{method         | auto                     | 求解器: auto / tsai / park / horaud / andreff / daniilidis}"
  "{json           | false                    | 以 JSON 格式输出结果（供 Web 工作台调用）}";

int run(int argc, char* argv[])
{
  cv::CommandLineParser parser(argc, argv, kCommandLineKeys);
  parser.about(
    "使用多视角标定板图像与对应云台姿态 (q_world_barrel) 标定相机到枪管外参 T_barrel_camera。");
  if (parser.has("help")) {
    parser.printMessage();
    return 0;
  }

  vision_tools::HandEyeCalibratorOptions options;
  options.input_directory = parser.get<std::string>(0);
  options.poses_file = parser.get<std::string>("poses");
  options.camera_yaml = parser.get<std::string>("camera-yaml");
  options.pattern_type =
    vision_tools::parseCalibrationPatternType(parser.get<std::string>("pattern"));
  options.pattern_size = {parser.get<int>("cols"), parser.get<int>("rows")};
  options.square_size_mm = parser.get<double>("square-size");
  const int min_views = parser.get<int>("min-views");
  options.method = parser.get<std::string>("method");
  const bool as_json = parser.get<bool>("json");
  if (!parser.check()) {
    parser.printErrors();
    return 2;
  }
  if (min_views < 4) {
    throw std::invalid_argument("min-views must be at least 4");
  }
  options.min_views = static_cast<std::size_t>(min_views);

  const auto result = vision_tools::calibrateHandEyeDirectory(options);
  if (as_json) {
    std::cout << vision_tools::formatHandEyeResultJson(result) << '\n';
    return 0;
  }

  std::cout << std::fixed << std::setprecision(4)
            << "Hand-eye calibration finished\n"
            << "  method: " << result.selected_method << '\n'
            << "  used views: " << result.used_samples << " / " << result.total_samples << '\n'
            << "  PnP reprojection RMS: " << result.reprojection_rms_px << " px\n"
            << "  world board rotation RMS: " << result.board_rotation_rms_deg << " deg\n"
            << "  world board translation RMS: " << result.board_translation_rms_mm << " mm\n"
            << "  install offset (roll, pitch, yaw deg): ["
            << result.install_rpy_deg.x() << ", "
            << result.install_rpy_deg.y() << ", "
            << result.install_rpy_deg.z() << "]\n"
            << "  quality: " << (result.quality_passed ? "PASS" : "WARN") << '\n';
  for (const auto& warning : result.warnings) {
    std::cout << "  warning: " << warning << '\n';
  }
  std::cout << "\n" << result.yaml_snippet;
  return 0;
}

}  // namespace

int main(int argc, char* argv[])
{
  try {
    return run(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << "hand_eye_calibrator failed: " << error.what() << '\n';
    return 1;
  }
}
