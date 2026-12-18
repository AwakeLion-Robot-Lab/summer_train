#include "plotjuggler_recorder/plotjuggler_recorder.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef __linux__
#include <X11/Xlib.h>
#include <X11/keysym.h>
#include <poll.h>
#include <termios.h>
#include <unistd.h>
#endif

namespace tools::plotjuggler {
namespace {

void writeOptionalDouble(std::ostream& out, const std::optional<double>& value) {
  if (value && std::isfinite(*value)) {
    out << *value;
  }
}

std::string formatTimestampStem(std::chrono::system_clock::time_point now) {
  const auto millis_since_epoch =
    std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch());
  const auto seconds =
    std::chrono::duration_cast<std::chrono::seconds>(millis_since_epoch);
  const auto millis = (millis_since_epoch - seconds).count();
  const std::time_t raw_time = std::chrono::system_clock::to_time_t(now);
  std::tm local_tm{};
#ifdef _WIN32
  localtime_s(&local_tm, &raw_time);
#else
  localtime_r(&raw_time, &local_tm);
#endif

  std::ostringstream name;
  name << "gimbal_cmd_"
       << std::put_time(&local_tm, "%Y%m%d_%H%M%S")
       << '_' << std::setw(3) << std::setfill('0') << millis;
  return name.str();
}

std::filesystem::path uniqueCsvPath(const std::filesystem::path& output_dir) {
  const std::string stem = formatTimestampStem(std::chrono::system_clock::now());
  std::filesystem::path candidate = output_dir / (stem + ".csv");
  std::size_t suffix = 1;
  while (std::filesystem::exists(candidate)) {
    candidate = output_dir / (stem + "_" + std::to_string(suffix) + ".csv");
    ++suffix;
  }
  return candidate;
}

#ifdef __linux__
bool isX11KeyPressed(const char (&keymap)[32], KeyCode keycode) noexcept {
  if (keycode == 0) {
    return false;
  }
  const auto index = static_cast<unsigned int>(keycode);
  return (keymap[index / 8U] & (1 << (index % 8U))) != 0;
}

class TerminalCbreakGuard {
public:
  TerminalCbreakGuard() {
    if (::isatty(STDIN_FILENO) != 1) {
      return;
    }
    if (::tcgetattr(STDIN_FILENO, &original_) != 0) {
      return;
    }
    termios raw = original_;
    // 关闭行缓冲与回显以直接读取 Ctrl+P (0x10)，保留 ISIG 以确保 Ctrl+C 正常生效。
    raw.c_lflag &= ~static_cast<tcflag_t>(ICANON | ECHO);
    raw.c_cc[VMIN] = 0;
    raw.c_cc[VTIME] = 0;
    if (::tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0) {
      active_ = true;
    }
  }

  ~TerminalCbreakGuard() {
    if (active_) {
      (void)::tcsetattr(STDIN_FILENO, TCSANOW, &original_);
    }
  }

  TerminalCbreakGuard(const TerminalCbreakGuard&) = delete;
  TerminalCbreakGuard& operator=(const TerminalCbreakGuard&) = delete;

  bool active() const noexcept { return active_; }

private:
  termios original_{};
  bool active_{false};
};
#endif

}  // namespace

GimbalCommandRecorder::GimbalCommandRecorder(
  std::filesystem::path output_dir,
  std::size_t max_samples)
  : output_dir_(std::move(output_dir)),
    max_samples_(max_samples == 0 ? 1 : max_samples)
{
}

void GimbalCommandRecorder::record(const GimbalCommandSample& sample) {
  if (!std::isfinite(sample.t_seconds)) {
    return;
  }
  const bool has_any_angle =
    sample.gimbal_yaw_deg.has_value() || sample.gimbal_pitch_deg.has_value() ||
    sample.cmd_yaw_deg.has_value() || sample.cmd_pitch_deg.has_value();
  if (!has_any_angle) {
    return;
  }

  std::lock_guard<std::mutex> lock(mutex_);
  if (samples_.size() >= max_samples_) {
    samples_.pop_front();
  }
  samples_.push_back(sample);
}

std::size_t GimbalCommandRecorder::size() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return samples_.size();
}

void GimbalCommandRecorder::clear() {
  std::lock_guard<std::mutex> lock(mutex_);
  samples_.clear();
}

const std::filesystem::path& GimbalCommandRecorder::outputDir() const noexcept {
  return output_dir_;
}

SaveResult GimbalCommandRecorder::saveCsv() const {
  std::vector<GimbalCommandSample> snapshot;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    snapshot.assign(samples_.begin(), samples_.end());
  }

  std::filesystem::create_directories(output_dir_);
  const std::filesystem::path final_path = uniqueCsvPath(output_dir_);
  std::filesystem::path temp_path = final_path;
  temp_path += ".tmp";

  {
    std::ofstream out(temp_path, std::ios::out | std::ios::trunc);
    if (!out.is_open()) {
      throw std::runtime_error("failed to open output CSV file: " + temp_path.string());
    }
    out << "t,cmd/yaw,cmd/pitch,gimbal/yaw,gimbal/pitch\n";
    out << std::fixed << std::setprecision(6);

    if (!snapshot.empty()) {
      const double t0 = snapshot.front().t_seconds;
      for (const auto& sample : snapshot) {
        const double relative_t = sample.t_seconds >= t0 ? (sample.t_seconds - t0) : 0.0;
        out << relative_t << ',';
        writeOptionalDouble(out, sample.cmd_yaw_deg);
        out << ',';
        writeOptionalDouble(out, sample.cmd_pitch_deg);
        out << ',';
        writeOptionalDouble(out, sample.gimbal_yaw_deg);
        out << ',';
        writeOptionalDouble(out, sample.gimbal_pitch_deg);
        out << '\n';
      }
    }

    out.flush();
    if (!out.good()) {
      throw std::runtime_error("failed to write output CSV file: " + temp_path.string());
    }
  }

  std::filesystem::rename(temp_path, final_path);
  return SaveResult{final_path, snapshot.size()};
}

bool isOpenCvCtrlP(int key) noexcept {
  if (key < 0) {
    return false;
  }
  const int low = key & 0xFF;
  if (low == 0x10) {
    return true;
  }
  constexpr int kQtCtrlMask = 0x04000000;
  constexpr int kGtkCtrlMask = 0x00040000;
  const bool has_ctrl = (key & (kQtCtrlMask | kGtkCtrlMask)) != 0;
  return has_ctrl && (low == 'p' || low == 'P');
}

CtrlPHotkeyMonitor::CtrlPHotkeyMonitor(
  bool enable_system_inputs,
  std::chrono::milliseconds debounce)
  : enable_system_inputs_(enable_system_inputs),
    debounce_(debounce)
{
  if (enable_system_inputs_) {
    worker_ = std::jthread([this](std::stop_token stop_token) { run(stop_token); });
  }
}

CtrlPHotkeyMonitor::~CtrlPHotkeyMonitor() {
  stop();
}

void CtrlPHotkeyMonitor::notifyPressed() noexcept {
  const auto now = std::chrono::steady_clock::now();
  std::lock_guard<std::mutex> lock(trigger_mutex_);
  if (has_triggered_once_ && now - last_trigger_ < debounce_) {
    return;
  }
  has_triggered_once_ = true;
  last_trigger_ = now;
  triggered_.store(true, std::memory_order_release);
}

bool CtrlPHotkeyMonitor::takeTriggered() noexcept {
  return triggered_.exchange(false, std::memory_order_acq_rel);
}

void CtrlPHotkeyMonitor::stop() {
  if (worker_.joinable()) {
    worker_.request_stop();
    worker_.join();
  }
}

void CtrlPHotkeyMonitor::run(std::stop_token stop_token) {
#ifdef __linux__
  TerminalCbreakGuard terminal_guard;
  Display* display = ::XOpenDisplay(nullptr);
  KeyCode ctrl_left = 0;
  KeyCode ctrl_right = 0;
  KeyCode key_p = 0;
  if (display != nullptr) {
    ctrl_left = ::XKeysymToKeycode(display, XK_Control_L);
    ctrl_right = ::XKeysymToKeycode(display, XK_Control_R);
    key_p = ::XKeysymToKeycode(display, XK_p);
  }

  if (display == nullptr && !terminal_guard.active()) {
    return;
  }

  bool prev_x11_ctrl_p = false;
  while (!stop_token.stop_requested()) {
    if (display != nullptr && key_p != 0 && (ctrl_left != 0 || ctrl_right != 0)) {
      char keymap[32]{};
      ::XQueryKeymap(display, keymap);
      const bool ctrl_down =
        isX11KeyPressed(keymap, ctrl_left) || isX11KeyPressed(keymap, ctrl_right);
      const bool p_down = isX11KeyPressed(keymap, key_p);
      const bool combo_down = ctrl_down && p_down;
      if (combo_down && !prev_x11_ctrl_p) {
        notifyPressed();
      }
      prev_x11_ctrl_p = combo_down;
    }

    if (terminal_guard.active()) {
      pollfd pfd{};
      pfd.fd = STDIN_FILENO;
      pfd.events = POLLIN;
      const int ready = ::poll(&pfd, 1, 20);
      if (ready > 0 && (pfd.revents & POLLIN) != 0) {
        std::uint8_t byte = 0;
        const ssize_t read_bytes = ::read(STDIN_FILENO, &byte, 1);
        if (read_bytes == 1 && byte == 0x10U) {
          notifyPressed();
        }
      }
    } else {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
  }

  if (display != nullptr) {
    ::XCloseDisplay(display);
  }
#else
  (void)stop_token;
#endif
}

}  // namespace tools::plotjuggler
