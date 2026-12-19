#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <span>

#include "sensor/serial/robot_state.hpp"

namespace L1Sensor {

// 单次串口 read() 成批读出多包状态帧时，按滑窗估计的实际发包周期将批内前序帧
// 时间戳向过去均摊，避免多包打成同一 steady_clock::now() 破坏姿态 slerp 插值与
// 转速差分。
//
// 约束：
// 1. 批内最后一包始终锚定在 batch_time（= read 返回时刻 - imu_delay），不向前外推；
// 2. 任一包的时间戳严格大于上一批最后一包，保证 gimbal_history_ 单调不丢帧；
// 3. 断流/停顿（gap > max_continuous_gap）自动重置速率窗口，保留上次有效周期作兜底。
class RxBatchTimestampEstimator {
public:
  using Clock = std::chrono::steady_clock;
  using TimePoint = Clock::time_point;
  using Duration = Clock::duration;

  struct Config {
    std::chrono::microseconds min_period{200};          // 5000 Hz 上限
    std::chrono::microseconds max_period{50'000};       // 20 Hz 下限
    std::chrono::milliseconds max_continuous_gap{100};  // 超过视为断流/重连
    std::size_t rate_window_packets{48};                // 约 192 ms @ 250 Hz
    std::chrono::milliseconds rate_window_max_span{500};
  };

  RxBatchTimestampEstimator() = default;
  explicit RxBatchTimestampEstimator(Config config) : config_(config) {}

  void reset() noexcept {
    anchors_.clear();
    total_packets_ = 0;
    last_timestamp_.reset();
    last_valid_period_.reset();
  }

  // 返回当前滑窗估计的包周期；冷启动尚未建立估计时返回空。
  std::optional<Duration> estimatedPeriod() const noexcept {
    return last_valid_period_;
  }

  // 为单次 read() 解出的连续状态帧批次分配单调递增的时间戳。
  // batch_time 应为 read() 返回时刻扣除 imu_delay 后的时间点。
  void assign(std::span<RobotState> states, TimePoint batch_time) {
    if (states.empty()) {
      return;
    }

    const std::size_t count = states.size();
    const auto prev_ts = last_timestamp_;

    if (count == 1) {
      states[0].timestamp = batch_time;
      if (!prev_ts || batch_time > *prev_ts) {
        last_timestamp_ = batch_time;
      }
      updateRateWindow(batch_time, count);
      return;
    }

    // 先按已建立的周期（或本批间隔）计算均摊步长，再把本批记入滑窗，
    // 避免单次丢包后的首批成批到达被自身拉偏步长。
    const auto step = computeBatchStep(prev_ts, batch_time, count);
    if (!step) {
      // 仅在非单调异常（batch_time <= prev_ts 或间隔不足 count 纳秒）时触发；
      // 不伪造未来时间，交由下游单调性检查处理。
      for (auto& state : states) {
        state.timestamp = batch_time;
      }
      return;
    }

    for (std::size_t i = 0; i < count; ++i) {
      const std::size_t steps_back = count - 1 - i;
      states[i].timestamp =
          batch_time - (*step) * static_cast<std::int64_t>(steps_back);
    }
    last_timestamp_ = batch_time;
    updateRateWindow(batch_time, count);
  }

private:
  struct Anchor {
    TimePoint time{};
    std::uint64_t cumulative_packets{0};
  };

  static Duration toDuration(std::chrono::nanoseconds ns) noexcept {
    return std::chrono::duration_cast<Duration>(ns);
  }

  void updateRateWindow(TimePoint batch_time, std::size_t count) {
    if (!anchors_.empty()) {
      const auto gap = batch_time - anchors_.back().time;
      if (gap <= Duration::zero()) {
        return;
      }
      if (gap > config_.max_continuous_gap) {
        // 断流或停顿后重启滑窗，但保留 last_valid_period_ 作为恢复首批的兜底周期。
        anchors_.clear();
      }
    }

    total_packets_ += static_cast<std::uint64_t>(count);
    anchors_.push_back(Anchor{batch_time, total_packets_});

    while (anchors_.size() > 2 &&
           ((total_packets_ - anchors_[1].cumulative_packets) >=
                config_.rate_window_packets ||
            (batch_time - anchors_[1].time) >= config_.rate_window_max_span)) {
      anchors_.pop_front();
    }

    if (anchors_.size() >= 2) {
      const auto span_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                               anchors_.back().time - anchors_.front().time)
                               .count();
      const auto delta_packets =
          anchors_.back().cumulative_packets - anchors_.front().cumulative_packets;
      if (span_ns > 0 && delta_packets > 0) {
        const auto raw_ns = span_ns / static_cast<std::int64_t>(delta_packets);
        const auto min_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(config_.min_period)
                .count();
        const auto max_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(config_.max_period)
                .count();
        // 仅当平均间隔达到合理下限（避免两次紧邻的拆包读拉偏）才更新周期估计。
        if (raw_ns >= min_ns) {
          const auto clamped_ns = std::clamp(raw_ns, min_ns, max_ns);
          last_valid_period_ = toDuration(std::chrono::nanoseconds{clamped_ns});
        }
      }
    }
  }

  std::optional<Duration> computeBatchStep(
      std::optional<TimePoint> prev_ts,
      TimePoint batch_time,
      std::size_t count) const noexcept {
    const auto count_i64 = static_cast<std::int64_t>(count);
    const auto min_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(config_.min_period)
            .count();
    const auto max_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(config_.max_period)
            .count();

    if (!prev_ts) {
      // 刚启动首次 read() 就读出多包：若尚无周期估计，仅以 1 us 保持严格递增，不凭空臆造周期。
      const std::int64_t step_ns = last_valid_period_
          ? std::chrono::duration_cast<std::chrono::nanoseconds>(*last_valid_period_)
                .count()
          : 1'000;
      return toDuration(std::chrono::nanoseconds{std::max<std::int64_t>(1, step_ns)});
    }

    const auto gap_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(batch_time - *prev_ts)
            .count();
    if (gap_ns < count_i64) {
      return std::nullopt;
    }

    // 最大允许步长：保证 states[0] = batch_time - (count - 1) * step 严格晚于 prev_ts，
    // 且在 prev_ts 与 states[0] 之间留出等比例间隔（至少 1 ns）。
    const std::int64_t max_monotonic_step_ns = gap_ns / count_i64;
    if (max_monotonic_step_ns <= 0) {
      return std::nullopt;
    }

    std::int64_t desired_ns = max_monotonic_step_ns;
    if (last_valid_period_) {
      desired_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                       *last_valid_period_)
                       .count();
    } else {
      desired_ns = std::clamp(max_monotonic_step_ns, min_ns, max_ns);
    }

    const std::int64_t step_ns =
        std::max<std::int64_t>(1, std::min(desired_ns, max_monotonic_step_ns));
    return toDuration(std::chrono::nanoseconds{step_ns});
  }

  Config config_{};
  std::deque<Anchor> anchors_;
  std::uint64_t total_packets_{0};
  std::optional<TimePoint> last_timestamp_;
  std::optional<Duration> last_valid_period_;
};

}  // namespace L1Sensor
