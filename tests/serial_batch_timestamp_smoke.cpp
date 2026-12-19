#include "sensor/serial/rx_batch_timestamp.hpp"

#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = L1Sensor::RxBatchTimestampEstimator::Clock;
using TimePoint = L1Sensor::RxBatchTimestampEstimator::TimePoint;

void expect(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error("FAILED: " + message);
  }
}

TimePoint atMs(double ms) {
  return TimePoint{} +
         std::chrono::duration_cast<Clock::duration>(
             std::chrono::duration<double, std::milli>(ms));
}

double toMs(TimePoint tp) {
  return std::chrono::duration<double, std::milli>(tp - TimePoint{}).count();
}

std::vector<L1Sensor::RobotState> makeBatch(std::size_t n) {
  return std::vector<L1Sensor::RobotState>(n);
}

void testSteadySinglePackets() {
  L1Sensor::RxBatchTimestampEstimator est;
  for (int i = 0; i < 20; ++i) {
    auto batch = makeBatch(1);
    const double t_ms = 100.0 + i * 4.0;
    est.assign(batch, atMs(t_ms));
    expect(std::abs(toMs(batch[0].timestamp) - t_ms) < 1e-6,
           "single packet timestamp must equal batch_time");
  }
  expect(est.estimatedPeriod().has_value(), "period should be estimated");
  const double period_ms =
      std::chrono::duration<double, std::milli>(*est.estimatedPeriod()).count();
  expect(std::abs(period_ms - 4.0) < 0.05,
         "250 Hz single-packet stream should estimate ~4.0 ms period");
}

void testMultiPacketBurstExactSpread() {
  L1Sensor::RxBatchTimestampEstimator est;
  // 先送 2 包单包建立 4 ms 周期，再连续送 3 包一组的 12 ms 成批到达。
  auto b0 = makeBatch(1);
  est.assign(b0, atMs(100.0));
  auto b1 = makeBatch(1);
  est.assign(b1, atMs(104.0));

  for (int k = 1; k <= 10; ++k) {
    auto batch = makeBatch(3);
    const double t_end = 104.0 + k * 12.0;
    est.assign(batch, atMs(t_end));
    expect(std::abs(toMs(batch[0].timestamp) - (t_end - 8.0)) < 0.05,
           "batch[0] should be placed at t_end - 8 ms");
    expect(std::abs(toMs(batch[1].timestamp) - (t_end - 4.0)) < 0.05,
           "batch[1] should be placed at t_end - 4 ms");
    expect(std::abs(toMs(batch[2].timestamp) - t_end) < 1e-6,
           "batch[2] must anchor at t_end");
  }
}

void testDroppedPacketBeforeBurstUsesEstimatedPeriod() {
  L1Sensor::RxBatchTimestampEstimator est;
  // 20 包稳态 4 ms -> 周期锁定 4 ms
  for (int i = 0; i < 20; ++i) {
    auto b = makeBatch(1);
    est.assign(b, atMs(100.0 + i * 4.0));
  }
  // t = 176 ms 为上一包；180 ms 丢了一包；184 ms 与 188 ms 两包一起在 188 ms 到达。
  auto burst = makeBatch(2);
  est.assign(burst, atMs(188.0));
  // 应按 4 ms 回推到 184 ms 和 188 ms，而不是按 gap/2 = 6 ms 错放到 182 ms。
  expect(std::abs(toMs(burst[0].timestamp) - 184.0) < 0.15,
         "burst after dropped packet should step by estimated period (4 ms)");
  expect(std::abs(toMs(burst[1].timestamp) - 188.0) < 1e-6,
         "last packet after dropped packet must anchor at batch_time");
}

void testCompressedBurstStaysStrictlyMonotonic() {
  L1Sensor::RxBatchTimestampEstimator est;
  for (int i = 0; i < 15; ++i) {
    auto b = makeBatch(1);
    est.assign(b, atMs(100.0 + i * 4.0));
  }
  // 上一包本该在 156 ms，假定它迟到在 159 ms；随后 160/164/168 三包在 168 ms 到达（gap=9ms < 3*4ms）。
  auto late = makeBatch(1);
  est.assign(late, atMs(159.0));
  auto burst = makeBatch(3);
  est.assign(burst, atMs(168.0));

  expect(burst[0].timestamp > late[0].timestamp,
         "compressed burst[0] must stay strictly after previous timestamp");
  expect(burst[1].timestamp > burst[0].timestamp &&
             burst[2].timestamp > burst[1].timestamp,
         "compressed burst must be strictly increasing");
  expect(std::abs(toMs(burst[0].timestamp) - 162.0) < 0.05 &&
             std::abs(toMs(burst[1].timestamp) - 165.0) < 0.05 &&
             std::abs(toMs(burst[2].timestamp) - 168.0) < 1e-6,
         "compressed burst should evenly share 9 ms gap into 3 ms steps");
}

void testStartupBufferedBurstDoesNotPolluteRate() {
  L1Sensor::RxBatchTimestampEstimator est;
  // 启动首次 read() 一次性读出 8 包旧缓存
  auto startup = makeBatch(8);
  est.assign(startup, atMs(100.0));
  for (std::size_t i = 1; i < startup.size(); ++i) {
    expect(startup[i].timestamp > startup[i - 1].timestamp,
           "startup buffered burst must be strictly increasing");
  }
  expect(std::abs(toMs(startup.back().timestamp) - 100.0) < 1e-6,
         "startup burst last packet must anchor at batch_time");

  // 随后正常 4 ms 到达 1 包和 3 包成批
  auto next1 = makeBatch(1);
  est.assign(next1, atMs(104.0));
  auto next3 = makeBatch(3);
  est.assign(next3, atMs(116.0));
  expect(std::abs(toMs(next3[0].timestamp) - 108.0) < 0.05 &&
             std::abs(toMs(next3[1].timestamp) - 112.0) < 0.05 &&
             std::abs(toMs(next3[2].timestamp) - 116.0) < 1e-6,
         "startup buffered packets must not pollute subsequent 4 ms rate estimate");
}

void testLongPauseResetsWindowAndKeepsFallbackPeriod() {
  L1Sensor::RxBatchTimestampEstimator est;
  for (int i = 0; i < 20; ++i) {
    auto b = makeBatch(1);
    est.assign(b, atMs(100.0 + i * 4.0));
  }
  // 断流 500 ms 后恢复，第一批来了 3 包
  auto resumed = makeBatch(3);
  est.assign(resumed, atMs(676.0));
  expect(std::abs(toMs(resumed[0].timestamp) - 668.0) < 0.05 &&
             std::abs(toMs(resumed[1].timestamp) - 672.0) < 0.05 &&
             std::abs(toMs(resumed[2].timestamp) - 676.0) < 1e-6,
         "first burst after long pause should reuse last valid 4 ms period");

  // 后续继续 4 ms 流，周期估计不能被 500 ms 停顿拉大
  auto after = makeBatch(1);
  est.assign(after, atMs(680.0));
  const double period_ms =
      std::chrono::duration<double, std::milli>(*est.estimatedPeriod()).count();
  expect(std::abs(period_ms - 4.0) < 0.05,
         "long pause must not inflate estimated period");
}

void testAdaptiveRatesAndSplitReadRobustness() {
  // 验证 1000 Hz (1 ms)、500 Hz (2 ms)、100 Hz (10 ms) 都能自适应
  for (double period_ms : {1.0, 2.0, 4.0, 10.0}) {
    L1Sensor::RxBatchTimestampEstimator est;
    for (int i = 0; i < 12; ++i) {
      auto b = makeBatch(1);
      est.assign(b, atMs(100.0 + i * period_ms));
    }
    auto burst = makeBatch(3);
    const double t_end = 100.0 + 14.0 * period_ms;
    est.assign(burst, atMs(t_end));
    expect(std::abs(toMs(burst[0].timestamp) - (t_end - 2.0 * period_ms)) < 0.05 &&
               std::abs(toMs(burst[1].timestamp) - (t_end - period_ms)) < 0.05,
           "estimator must adapt to arbitrary MCU period without hardcoding");
  }

  // 拆包连读（相隔 0.05 ms）不能把周期拉垮
  L1Sensor::RxBatchTimestampEstimator est;
  for (int i = 0; i < 20; ++i) {
    auto b = makeBatch(1);
    est.assign(b, atMs(100.0 + i * 4.0));
  }
  auto s1 = makeBatch(1);
  est.assign(s1, atMs(184.0));
  auto s2 = makeBatch(1);
  est.assign(s2, atMs(184.05));
  const double p_ms =
      std::chrono::duration<double, std::milli>(*est.estimatedPeriod()).count();
  expect(p_ms > 3.5 && p_ms < 4.5,
         "50 us split read must not corrupt 4 ms period estimate");
}

void testNonMonotonicEdgeDoesNotFabricateFuture() {
  L1Sensor::RxBatchTimestampEstimator est;
  auto b0 = makeBatch(1);
  est.assign(b0, atMs(100.0));
  auto bad = makeBatch(2);
  est.assign(bad, atMs(100.0));
  expect(bad[0].timestamp == atMs(100.0) && bad[1].timestamp == atMs(100.0),
         "non-increasing batch_time must not fabricate future timestamps");
}

}  // namespace

int main() {
  testSteadySinglePackets();
  testMultiPacketBurstExactSpread();
  testDroppedPacketBeforeBurstUsesEstimatedPeriod();
  testCompressedBurstStaysStrictlyMonotonic();
  testStartupBufferedBurstDoesNotPolluteRate();
  testLongPauseResetsWindowAndKeepsFallbackPeriod();
  testAdaptiveRatesAndSplitReadRobustness();
  testNonMonotonicEdgeDoesNotFabricateFuture();
  std::cout << "serial_batch_timestamp_smoke PASS\n";
  return 0;
}
