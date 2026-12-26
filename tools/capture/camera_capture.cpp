#include "l1_sensor/camera/camera.hpp"
#include "l6_telemetry/fps_counter.hpp"
#include "l6_telemetry/logger.hpp"
#include "vision_tools/calibration/timed_image_saver.hpp"
#include "vision_tools/web/web_cmd.hpp"
#include "vision_tools/web/web_sink.hpp"
#include "yaml.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

namespace {

constexpr const char* kWindowName = "calibration_capture";

std::atomic<bool> g_stop_requested{false};

void handleSignal(int)
{
  g_stop_requested.store(true);
}

const char* kCommandLineKeys =
  "{help h usage ? |                           | Show command line help}"
  "{@config-path   | config/camera_config.yaml | Camera YAML path}"
  "{output-dir o   | calibration_images        | Image output directory}"
  "{fps f          | 1.0                       | Auto-capture saved images per second}"
  "{mode m         | auto                      | Capture mode: auto or manual}"
  "{headless       | false                     | Disable local OpenCV preview window}"
  "{web-ipc        |                           | Optional WebSink/WebCmd IPC prefix (e.g. /dev/shm/newvision_calib)}"
  "{exposure-ms    | -1.0                      | Optional initial exposure override in ms}"
  "{gain           | -1.0                      | Optional initial gain override in dB}";

bool shouldExit(int key) noexcept
{
  return key == 27 || key == 'q' || key == 'Q';
}

void drawStatus(
  cv::Mat& preview,
  const vision_tools::TimedImageSaver& saver,
  const std::string& mode,
  double exposure_ms,
  double gain)
{
  const cv::Scalar text_color{0, 255, 0};
  cv::putText(
    preview,
    "Mode: " + mode + "  Saved: " + std::to_string(saver.savedCount()),
    {20, 35},
    cv::FONT_HERSHEY_SIMPLEX,
    0.75,
    text_color,
    2,
    cv::LINE_AA);
  cv::putText(
    preview,
    "Exp: " + std::to_string(exposure_ms).substr(0, 5) + " ms  Gain: "
      + std::to_string(gain).substr(0, 5) + " dB  Output: "
      + saver.sessionDirectory().filename().string(),
    {20, 70},
    cv::FONT_HERSHEY_SIMPLEX,
    0.58,
    text_color,
    2,
    cv::LINE_AA);
}

int runCapture(int argc, char* argv[])
{
  cv::CommandLineParser parser(argc, argv, kCommandLineKeys);
  parser.about("Capture raw camera frames for calibration (auto or manual shutter, optional Web preview & live exposure/gain control)");
  if (parser.has("help")) {
    parser.printMessage();
    return 0;
  }

  const std::string config_path = parser.get<std::string>(0);
  const std::string output_dir = parser.get<std::string>("output-dir");
  double fps = parser.get<double>("fps");
  std::string mode = parser.get<std::string>("mode");
  const bool headless = parser.get<bool>("headless");
  const std::string web_ipc = parser.get<std::string>("web-ipc");
  const double exposure_override = parser.get<double>("exposure-ms");
  const double gain_override = parser.get<double>("gain");
  if (!parser.check()) {
    parser.printErrors();
    return 2;
  }
  if (config_path.empty()) {
    throw std::invalid_argument("camera config path is empty");
  }
  if (mode != "auto" && mode != "manual") {
    throw std::invalid_argument("mode must be 'auto' or 'manual'");
  }

  // Read initial exposure/gain defaults from camera YAML for accurate telemetry.
  double current_exposure_ms = 1.0;
  double current_gain = 10.0;
  try {
    const auto cfg = tools::load(config_path);
    if (cfg["exposure_ms"]) {
      current_exposure_ms = cfg["exposure_ms"].as<double>();
    }
    if (cfg["gain"]) {
      current_gain = cfg["gain"].as<double>();
    }
  } catch (const std::exception&) {
    // Keep defaults if YAML cannot be queried here; Camera constructor validates it.
  }

  bool has_initial_override = false;
  if (std::isfinite(exposure_override) && exposure_override > 0.0) {
    current_exposure_ms = exposure_override;
    has_initial_override = true;
  }
  if (std::isfinite(gain_override) && gain_override >= 0.0) {
    current_gain = gain_override;
    has_initial_override = true;
  }

  vision_tools::TimedImageSaver saver{
    vision_tools::TimedImageSaverConfig{
      .fps = fps,
      .output_dir = std::filesystem::path{output_dir}}};
  L1Sensor::Camera camera{config_path};

  std::unique_ptr<L6Telemetry::WebSink> web_sink;
  std::unique_ptr<L6Telemetry::WebCmd> web_cmd;
  if (!web_ipc.empty()) {
    web_sink = std::make_unique<L6Telemetry::WebSink>(20, "", 0, web_ipc);
    web_cmd = std::make_unique<L6Telemetry::WebCmd>(web_ipc + "_cmd.json");
  }

  L6Telemetry::logInfo(
    "camera capture started",
    "config", config_path,
    "mode", mode,
    "fps", fps,
    "headless", headless,
    "output", saver.sessionDirectory().string());
  std::cout << "[camera_capture] session=" << saver.sessionDirectory().filename().string()
            << " mode=" << mode << " fps=" << fps << std::endl;

  if (!headless) {
    cv::namedWindow(kWindowName, cv::WINDOW_NORMAL);
  }

  bool auto_paused = false;
  bool exposure_supported = true;
  bool pending_exposure_apply = has_initial_override;
  std::uint64_t last_snap_seq = 0;
  std::uint64_t frame_seq = 0;
  int frame_width = 0;
  int frame_height = 0;
  L6Telemetry::FpsCounter fps_counter;
  const auto started_at = std::chrono::steady_clock::now();
  auto last_status_publish = std::chrono::steady_clock::time_point{};
  auto last_web_frame = std::chrono::steady_clock::time_point{};
  auto last_exposure_retry = std::chrono::steady_clock::time_point{};

  const auto publishWebStatus = [&](bool force) {
    if (!web_sink) return;
    const auto now = std::chrono::steady_clock::now();
    if (!force && last_status_publish != std::chrono::steady_clock::time_point{}
        && std::chrono::duration<double>(now - last_status_publish).count() < 0.15) {
      return;
    }
    last_status_publish = now;
    const auto stats = camera.stats();
    web_sink->writeLog("capture", {
      {"session", saver.sessionDirectory().filename().string()},
      {"mode", mode},
      {"auto_paused", auto_paused},
      {"fps", saver.fps()},
      {"exposure_ms", current_exposure_ms},
      {"gain", current_gain},
      {"exposure_supported", exposure_supported},
      {"saved_count", saver.savedCount()},
      {"last_saved", saver.lastSavedFilename()},
      {"snap_seq_ack", last_snap_seq},
      {"frame_width", frame_width},
      {"frame_height", frame_height},
      {"camera_fps", fps_counter.fps()},
      {"captured_frames", stats.captured_frames},
      {"dropped_frames", stats.dropped_frames},
    });
  };

  const auto pollWebCommands = [&]() -> bool {
    if (!web_cmd) return false;
    if (!web_cmd->poll()) return false;
    bool snap_now = false;
    const auto cmd = web_cmd->snapshot();

    if (const auto stop_val = L6Telemetry::lookupPath(cmd, "stop");
        stop_val && stop_val->is_boolean() && stop_val->get<bool>()) {
      g_stop_requested.store(true);
      return false;
    }
    if (const auto mode_val = L6Telemetry::lookupPath(cmd, "mode");
        mode_val && mode_val->is_string()) {
      const auto next_mode = mode_val->get<std::string>();
      if (next_mode == "auto" || next_mode == "manual") {
        mode = next_mode;
      }
    }
    if (const auto paused_val = L6Telemetry::lookupPath(cmd, "auto_paused");
        paused_val && paused_val->is_boolean()) {
      auto_paused = paused_val->get<bool>();
    }
    if (const auto fps_val = L6Telemetry::lookupPath(cmd, "fps");
        fps_val && fps_val->is_number()) {
      const double next_fps = fps_val->get<double>();
      if (std::isfinite(next_fps) && next_fps > 0.0 && next_fps <= 30.0) {
        fps = next_fps;
        saver.setFps(fps);
      }
    }

    double next_exp = current_exposure_ms;
    double next_gain = current_gain;
    bool exp_gain_changed = false;
    if (const auto exp_val = L6Telemetry::lookupPath(cmd, "exposure_ms");
        exp_val && exp_val->is_number()) {
      const double val = exp_val->get<double>();
      if (std::isfinite(val) && val > 0.0 && val <= 500.0
          && std::abs(val - current_exposure_ms) > 1e-6) {
        next_exp = val;
        exp_gain_changed = true;
      }
    }
    if (const auto gain_val = L6Telemetry::lookupPath(cmd, "gain");
        gain_val && gain_val->is_number()) {
      const double val = gain_val->get<double>();
      if (std::isfinite(val) && val >= 0.0 && val <= 48.0
          && std::abs(val - current_gain) > 1e-6) {
        next_gain = val;
        exp_gain_changed = true;
      }
    }
    if (exp_gain_changed) {
      current_exposure_ms = next_exp;
      current_gain = next_gain;
      pending_exposure_apply = true;
    }

    if (const auto snap_val = L6Telemetry::lookupPath(cmd, "snap_seq");
        snap_val && snap_val->is_number_unsigned()) {
      const auto seq = snap_val->get<std::uint64_t>();
      if (seq > last_snap_seq) {
        last_snap_seq = seq;
        snap_now = true;
      }
    }
    return snap_now;
  };

  // Publish initial session metadata immediately so Web UI discovers the folder right away.
  publishWebStatus(true);

  cv::Mat frame;
  std::chrono::steady_clock::time_point timestamp;
  bool pending_manual_snap = false;

  while (!g_stop_requested.load()) {
    if (pollWebCommands()) {
      pending_manual_snap = true;
    }
    if (g_stop_requested.load()) {
      break;
    }

    // Apply exposure/gain (retrying briefly while HikRobot/MindVision finishes opening).
    if (pending_exposure_apply) {
      const auto now = std::chrono::steady_clock::now();
      if (last_exposure_retry == std::chrono::steady_clock::time_point{}
          || std::chrono::duration<double>(now - last_exposure_retry).count() >= 0.2) {
        last_exposure_retry = now;
        if (camera.setExposureGain(current_exposure_ms, current_gain)) {
          exposure_supported = true;
          pending_exposure_apply = false;
          publishWebStatus(true);
        } else if (frame_seq > 5) {
          // Camera is already delivering frames yet driver refused setExposureGain.
          exposure_supported = false;
          pending_exposure_apply = false;
          publishWebStatus(true);
        }
      }
    }

    if (!camera.read(frame, timestamp, std::chrono::milliseconds{40})) {
      publishWebStatus(false);
      if (!headless && shouldExit(cv::waitKey(1))) {
        break;
      }
      continue;
    }

    ++frame_seq;
    frame_width = frame.cols;
    frame_height = frame.rows;
    const auto now = std::chrono::steady_clock::now();
    fps_counter.update(now);

    bool saved_this_frame = false;
    if (pending_manual_snap) {
      saved_this_frame = saver.saveNow(frame, timestamp);
      pending_manual_snap = false;
    } else if (mode == "auto" && !auto_paused) {
      saved_this_frame = saver.save(frame, timestamp);
    }

    if (web_sink) {
      // Stream preview at ~25 FPS to keep browser responsive with minimal CPU load.
      if (last_web_frame == std::chrono::steady_clock::time_point{}
          || std::chrono::duration<double>(now - last_web_frame).count() >= 0.04) {
        last_web_frame = now;
        const double elapsed_sec =
          std::chrono::duration<double>(now - started_at).count();
        web_sink->writeFrame(frame, frame_seq, elapsed_sec);
      }
      publishWebStatus(saved_this_frame);
    }

    if (!headless) {
      cv::Mat preview;
      cv::resize(frame, preview, {}, 0.5, 0.5, cv::INTER_AREA);
      drawStatus(preview, saver, mode, current_exposure_ms, current_gain);
      cv::imshow(kWindowName, preview);
      const int key = cv::waitKey(1);
      if (shouldExit(key)) {
        break;
      }
      if (key == ' ') {
        saver.saveNow(frame, timestamp);
      }
    }
  }

  camera.stop();
  if (!headless) {
    cv::destroyWindow(kWindowName);
  }
  publishWebStatus(true);
  L6Telemetry::logInfo(
    "camera capture stopped",
    "saved", saver.savedCount(),
    "output", saver.sessionDirectory().string());
  return 0;
}

}  // namespace

int main(int argc, char* argv[])
{
  std::signal(SIGINT, handleSignal);
  std::signal(SIGTERM, handleSignal);
  L6Telemetry::initLogger();
  try {
    const int result = runCapture(argc, argv);
    L6Telemetry::flushLogger();
    return result;
  } catch (const std::exception& error) {
    cv::destroyAllWindows();
    L6Telemetry::logError("camera capture failed", error.what());
    L6Telemetry::flushLogger();
    return 1;
  }
}
