#pragma once

#include <Eigen/Geometry>
#include <chrono>
#include <cstdint>
#include <deque>
#include <stdexcept>
#include <opencv2/core/mat.hpp>

namespace capture {

// Keep receiving images while the serial history catches up with exposure
// times. Both a timeout and a capacity bound memory when serial data stops.
class PendingPoseFrames {
public:
  using Clock = std::chrono::steady_clock;

  explicit PendingPoseFrames(std::chrono::milliseconds wait, std::size_t capacity = 32)
    : wait_(wait), capacity_(capacity)
  {
    if (wait.count() < 0 || capacity == 0) {
      throw std::invalid_argument("pose queue needs a nonnegative timeout and positive capacity");
    }
  }

  void push(const cv::Mat& image, Clock::time_point timestamp, Clock::time_point now)
  {
    if (frames_.size() >= capacity_) {
      frames_.pop_front();
      ++overflow;
    }
    frames_.push_back({image.clone(), timestamp, now + wait_});
  }

  template <typename Lookup, typename Save>
  void drain(Clock::time_point now, Lookup lookup, Save save)
  {
    while (!frames_.empty()) {
      const auto& frame = frames_.front();
      if (const auto pose = lookup(frame.timestamp)) {
        if (save(frame.image, *pose, frame.timestamp)) ++submitted;
      } else if (now >= frame.deadline) {
        ++missing_pose;
      } else {
        break;
      }
      frames_.pop_front();
    }
  }

  std::size_t size() const { return frames_.size(); }

  std::uint64_t submitted = 0;
  std::uint64_t missing_pose = 0;
  std::uint64_t overflow = 0;

private:
  struct Frame {
    cv::Mat image;
    Clock::time_point timestamp;
    Clock::time_point deadline;
  };
  std::chrono::milliseconds wait_;
  std::size_t capacity_;
  std::deque<Frame> frames_;
};

}  // namespace capture
