#include "sensor/camera/camera.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

#include "hikrobot/hikrobot.hpp"
#include "l5_telemetry/logger.hpp"
#include "mindvision/mindvision.hpp"
#include "yaml.hpp"

namespace L1Sensor {

Camera::Camera(const std::string &config_path) {
  const auto config = tools::load(config_path);
  const auto camera_name = tools::read<std::string>(config, "camera_name");
  const auto exposure_ms = tools::read<double>(config, "exposure_ms");
  const auto vid_pid = tools::read<std::string>(config, "vid_pid");

  if (const auto calibration = config["calibration"]) {
    calibration_ =
        loadCameraCalibration(calibration, config_path + ": calibration");
    L6Telemetry::logInfo("camera calibration loaded", config_path, "image",
                         calibration_->image_size.width,
                         calibration_->image_size.height,
                         "distortion_coefficients",
                         calibration_->distortion_coefficients.total());
  }

  if (camera_name == "hikrobot") {
    const auto gain = tools::read<double>(config, "gain");
    double readout_delay_ms = 0.0;
    if (const auto node = config["readout_delay_ms"]) {
      readout_delay_ms = node.as<double>();
      if (!std::isfinite(readout_delay_ms) || readout_delay_ms < 0.0) {
        throw std::runtime_error("camera readout_delay_ms must be finite and >= 0");
      }
    }
    std::string balance_white_mode = "once";
    if (const auto node = config["balance_white_mode"]) {
      balance_white_mode = node.as<std::string>();
    }
    camera_ = std::make_unique<io::HikRobot>(
        exposure_ms, gain, vid_pid, readout_delay_ms, std::move(balance_white_mode));
    return;
  }

  if (camera_name == "mindvision") {
    const auto gamma = tools::read<double>(config, "gamma");
    camera_ = std::make_unique<io::MindVision>(exposure_ms, gamma, vid_pid);
    return;
  }

  throw std::runtime_error("Unsupported camera_name: " + camera_name);
}

bool Camera::read(cv::Mat &img,
                  std::chrono::steady_clock::time_point &timestamp,
                  std::chrono::milliseconds timeout) {
  if (!camera_) {
    throw std::runtime_error("Camera backend is not initialized.");
  }
  return camera_->read(img, timestamp, timeout);
}

void Camera::stop() {
  if (camera_) {
    camera_->stop();
  }
}

const std::optional<CameraCalibration> &Camera::calibration() const noexcept {
  return calibration_;
}

} // namespace L1Sensor
