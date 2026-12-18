#pragma once

#include "latest_buffer.hpp"
#include "plotjuggler_recorder/plotjuggler_recorder.hpp"

#include <atomic>
#include <chrono>
#include <exception>
#include <string>
#include <thread>
#include <utility>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>

namespace runtime {

// 独立显示线程：把 cv::imshow / cv::waitKey(1) 移出控制主循环，避免 X11/Wayland
// 渲染阻塞瞄准规划与串口下发；采用 LatestBuffer，仅显示最新帧，不积压队列。
class AsyncDisplayWindow {
public:
  explicit AsyncDisplayWindow(std::string window_name)
    : window_name_(std::move(window_name))
    , worker_([this](std::stop_token stop) { run(stop); }) {}

  ~AsyncDisplayWindow() { stop(); }

  AsyncDisplayWindow(const AsyncDisplayWindow&) = delete;
  AsyncDisplayWindow& operator=(const AsyncDisplayWindow&) = delete;

  void submit(cv::Mat frame) {
    if (!frame.empty() && !buffer_.closed()) {
      (void)buffer_.write(std::move(frame));
    }
  }

  bool quitRequested() const noexcept {
    return quit_requested_.load(std::memory_order_relaxed);
  }

  bool takeSaveRequested() noexcept {
    return save_requested_.exchange(false, std::memory_order_relaxed);
  }

  bool takePlotSaveRequested() noexcept {
    return plot_save_requested_.exchange(false, std::memory_order_relaxed);
  }

  void stop() {
    buffer_.close();
    worker_.request_stop();
    if (worker_.joinable()) {
      worker_.join();
    }
  }

private:
  void run(std::stop_token stop) {
    bool window_created = false;
    try {
      cv::namedWindow(window_name_, cv::WINDOW_NORMAL);
      window_created = true;
      while (!stop.stop_requested()) {
        cv::Mat frame;
        const auto status = buffer_.readFor(frame, std::chrono::milliseconds(16));
        if (status == tools::LatestBuffer<cv::Mat>::ReadStatus::Closed) {
          break;
        }
        if (status == tools::LatestBuffer<cv::Mat>::ReadStatus::Value && !frame.empty()) {
          cv::imshow(window_name_, frame);
        }
        const int key = cv::waitKeyEx(1);
        if (tools::plotjuggler::isOpenCvCtrlP(key)) {
          plot_save_requested_.store(true, std::memory_order_relaxed);
        } else if (key >= 0) {
          const int low = key & 0xFF;
          if (low == 's' || low == 'S') {
            save_requested_.store(true, std::memory_order_relaxed);
          } else if (low == 27 || low == 'q' || low == 'Q') {
            quit_requested_.store(true, std::memory_order_relaxed);
          }
        }
      }
    } catch (...) {
      // 无头环境或窗口被外部销毁时静默退出显示线程，不中断主控线程。
    }
    if (window_created) {
      try {
        cv::destroyWindow(window_name_);
      } catch (...) {
      }
    }
  }

  std::string window_name_;
  tools::LatestBuffer<cv::Mat> buffer_;
  std::atomic<bool> quit_requested_{false};
  std::atomic<bool> save_requested_{false};
  std::atomic<bool> plot_save_requested_{false};
  std::jthread worker_;
};

}  // namespace runtime
