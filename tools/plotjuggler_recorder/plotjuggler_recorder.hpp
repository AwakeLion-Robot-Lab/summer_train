#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <deque>
#include <filesystem>
#include <mutex>
#include <thread>

#include "plotjuggler_recorder/plotjuggler_telemetry.hpp"

namespace tools::plotjuggler {

inline constexpr const char* kDefaultOutputDir =
  "/home/rm/rebuild/summer_train/logs/poltjuggler";

struct SaveResult {
  std::filesystem::path file_path;
  std::size_t sample_count{0};
};

// 在内存中缓存 PlotJuggler 对齐后的 cmd 与 gimbal 采样，触发时导出为 PlotJuggler 可直接导入的 CSV。
class GimbalCommandRecorder {
public:
  explicit GimbalCommandRecorder(
    std::filesystem::path output_dir = kDefaultOutputDir,
    std::size_t max_samples = 120000);

  void record(const GimbalCommandSample& sample);
  std::size_t size() const;
  void clear();

  const std::filesystem::path& outputDir() const noexcept;
  SaveResult saveCsv() const;

private:
  std::filesystem::path output_dir_;
  std::size_t max_samples_;
  mutable std::mutex mutex_;
  std::deque<GimbalCommandSample> samples_;
};

// 判断 OpenCV waitKey / waitKeyEx 返回值是否为 Ctrl+P。
bool isOpenCvCtrlP(int key) noexcept;

// 监听 Ctrl+P 快捷键：同时支持全局 X11 按键状态、终端 stdin (0x10) 以及 OpenCV 窗口上报。
class CtrlPHotkeyMonitor {
public:
  explicit CtrlPHotkeyMonitor(
    bool enable_system_inputs = true,
    std::chrono::milliseconds debounce = std::chrono::milliseconds(300));
  ~CtrlPHotkeyMonitor();

  CtrlPHotkeyMonitor(const CtrlPHotkeyMonitor&) = delete;
  CtrlPHotkeyMonitor& operator=(const CtrlPHotkeyMonitor&) = delete;

  // 供 OpenCV 调试窗口等外部事件源在检测到 Ctrl+P 时调用。
  void notifyPressed() noexcept;

  // 取出一次待处理的保存触发标志。
  bool takeTriggered() noexcept;

  void stop();

private:
  void run(std::stop_token stop_token);

  bool enable_system_inputs_{true};
  std::chrono::milliseconds debounce_;
  std::mutex trigger_mutex_;
  std::chrono::steady_clock::time_point last_trigger_{};
  bool has_triggered_once_{false};
  std::atomic<bool> triggered_{false};
  std::jthread worker_;
};

}  // namespace tools::plotjuggler
