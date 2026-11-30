#pragma once

#include "l3_planning/planner_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <deque>
#include <optional>
#include <vector>

namespace L4Planning {

struct BulletSpeedUpdate {
  double speed{0.0};
  bool using_fallback{true};
  bool shot_accepted{false};
  bool sample_rejected{false};
};

// 下位机实测弹速门限与击发事件抗卡弹滑窗中位数滤波器。
// 仅在原始弹速跳变（新击发事件）时入窗，防止高频重复上报同一发坏弹速度冲刷历史；
// 单发超门限跳变（如卡弹低速）直接拒收，连续 2 发同新区间则自动适应档位/限速切换。
class BulletSpeedEstimator {
public:
  explicit BulletSpeedEstimator(
    double default_speed = 25.0,
    BulletSpeedFilterConfig config = {}) noexcept
    : default_speed_(default_speed),
      config_(config),
      current_estimate_(default_speed)
  {
  }

  void reset() noexcept
  {
    window_.clear();
    last_raw_.reset();
    pending_outlier_.reset();
    current_estimate_ = default_speed_;
    has_valid_sample_ = false;
  }

  [[nodiscard]] BulletSpeedUpdate update(double raw_speed)
  {
    BulletSpeedUpdate result;
    const bool finite_positive = std::isfinite(raw_speed) && raw_speed > 0.0;
    const bool in_range = finite_positive
      && raw_speed >= config_.min_speed_mps
      && raw_speed <= config_.max_speed_mps;
    if (!in_range) {
      result.speed = current_estimate_;
      result.using_fallback = !has_valid_sample_;
      result.sample_rejected = finite_positive;
      return result;
    }

    constexpr double kNewShotEpsilon = 1e-3;
    const bool new_shot = !last_raw_.has_value()
      || std::abs(raw_speed - *last_raw_) > kNewShotEpsilon;
    if (!new_shot) {
      result.speed = current_estimate_;
      result.using_fallback = !has_valid_sample_;
      return result;
    }
    last_raw_ = raw_speed;

    if (has_valid_sample_
        && std::abs(raw_speed - current_estimate_) > config_.outlier_jump_mps) {
      if (pending_outlier_.has_value()
          && std::abs(raw_speed - *pending_outlier_) <= config_.outlier_jump_mps) {
        // 连续 2 发落在同一新速度带：判定为合法换挡/限速变化，重置滑窗。
        window_.clear();
        pushWindow(*pending_outlier_);
        pushWindow(raw_speed);
        pending_outlier_.reset();
        recomputeMedian();
        result.speed = current_estimate_;
        result.using_fallback = false;
        result.shot_accepted = true;
        return result;
      }
      pending_outlier_ = raw_speed;
      result.speed = current_estimate_;
      result.using_fallback = false;
      result.sample_rejected = true;
      return result;
    }

    pending_outlier_.reset();
    pushWindow(raw_speed);
    recomputeMedian();
    has_valid_sample_ = true;
    result.speed = current_estimate_;
    result.using_fallback = false;
    result.shot_accepted = true;
    return result;
  }

  [[nodiscard]] double estimate() const noexcept { return current_estimate_; }
  [[nodiscard]] bool hasValidSample() const noexcept { return has_valid_sample_; }

private:
  void pushWindow(double value)
  {
    const std::size_t max_window = static_cast<std::size_t>(std::max(1, config_.window_size));
    window_.push_back(value);
    while (window_.size() > max_window) {
      window_.pop_front();
    }
  }

  void recomputeMedian()
  {
    if (window_.empty()) {
      current_estimate_ = default_speed_;
      return;
    }
    std::vector<double> sorted(window_.begin(), window_.end());
    const std::size_t mid = sorted.size() / 2;
    std::nth_element(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(mid), sorted.end());
    if (sorted.size() % 2 == 1) {
      current_estimate_ = sorted[mid];
    } else {
      const double upper = sorted[mid];
      const double lower = *std::max_element(
        sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(mid));
      current_estimate_ = 0.5 * (lower + upper);
    }
  }

  double default_speed_{25.0};
  BulletSpeedFilterConfig config_{};
  std::deque<double> window_;
  std::optional<double> last_raw_;
  std::optional<double> pending_outlier_;
  double current_estimate_{25.0};
  bool has_valid_sample_{false};
};

}  // namespace L4Planning
