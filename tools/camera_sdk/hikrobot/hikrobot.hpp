#ifndef IO__HIKROBOT_HPP
#define IO__HIKROBOT_HPP

#include <atomic>
#include <chrono>
#include <opencv2/opencv.hpp>
#include <string>
#include <thread>

#include "MvCameraControl.h"
#include "latest_buffer.hpp"
#include "sensor/camera/camera.hpp"


namespace io
{
class HikRobot : public L1Sensor::CameraBase
{
public:
  HikRobot(double exposure_ms, double gain, const std::string & vid_pid,
           double readout_delay_ms = 0.0,
           std::string balance_white_mode = "once");
  ~HikRobot() override;
  bool read(
    cv::Mat & img,
    std::chrono::steady_clock::time_point & timestamp,
    std::chrono::milliseconds timeout) override;
  void stop() override;

private:
  struct CameraData
  {
    cv::Mat raw_bayer;
    cv::ColorConversionCodes conversion{cv::COLOR_BayerBG2BGR};
    std::chrono::steady_clock::time_point timestamp;
  };

  double exposure_us_;
  double gain_;
  double readout_delay_us_;
  std::string balance_white_mode_;

  std::thread daemon_thread_;
  std::atomic<bool> daemon_quit_;

  void * handle_;
  std::thread capture_thread_;
  std::atomic<bool> capturing_;
  std::atomic<bool> capture_quit_;
  tools::LatestBuffer<CameraData> buffer;

  int vid_, pid_;

  void capture_start();
  void capture_stop();

  void set_float_value(const std::string & name, double value);
  void set_bool_value(const std::string & name, bool value);
  void set_enum_value(const std::string & name, unsigned int value);

  void set_vid_pid(const std::string & vid_pid);
  void reset_usb() const;
};

}  // namespace io

#endif  // IO__HIKROBOT_HPP
