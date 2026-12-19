#include "sensor/serial/serial_worker.hpp"
#include "sensor/serial/pose_preview.hpp"
#include "sensor/serial/rx_batch_timestamp.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <thread>
#include <utility>
#include <vector>

#include "l5_telemetry/logger.hpp"
#include "l5_telemetry/math.hpp"

namespace L1Sensor {

// 创建串口端口和协议解析器，并应用丢包检测开关配置。
SerialWorker::SerialWorker(SerialConfig config)
    : config_(std::move(config)), port_(config_) {
  protocol_.setPacketLossCheckEnable(config_.packet_loss_check_enable);
  protocol_.setCommandFormat(
      config_.command_feedforward
          ? SerialProtocol::CommandFormat::Feedforward
          : SerialProtocol::CommandFormat::Angle);
}

// 析构时停止收发线程，确保线程退出后再释放串口。
SerialWorker::~SerialWorker() { stop(); }

// 启动串口收发线程；串口暂时打不开时，线程内部会持续重连。
bool SerialWorker::start() {
  if (!config_.enable) {
    L6Telemetry::logInfo("serial worker disabled");
    return false;
  }

  std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mutex_);

  // 当前值与期望值相等时改为 true，用来避免重复启动线程。
  bool expected = false;
  if (!running_.compare_exchange_strong(expected, true)) {
    return true;
  }

  try {
    rx_thread_ = std::thread(&SerialWorker::rxLoop, this);
    tx_thread_ = std::thread(&SerialWorker::txLoop, this);
  } catch (const std::exception &e) {
    running_ = false;
    if (rx_thread_.joinable()) {
      rx_thread_.join();
    }
    port_.close();
    L6Telemetry::logError("serial worker start failed", e.what());
    return false;
  }

  L6Telemetry::logInfo("serial worker started", config_.device);
  return true;
}

// 请求线程停止，等待收发线程退出，并关闭串口。
void SerialWorker::stop() {
  std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mutex_);

  if (!running_.exchange(false)) {
    return;
  }
  {
    // 与 wait_until 的谓词检查同步，避免停止通知落在检查与进入等待之间。
    std::lock_guard<std::mutex> lock(state_mutex_);
    pose_cv_.notify_all();
  }
  {
    std::lock_guard<std::mutex> lock(command_mutex_);
    tx_cv_.notify_all();
  }

  if (rx_thread_.joinable()) {
    rx_thread_.join();
  }

  if (tx_thread_.joinable()) {
    tx_thread_.join();
  }

  port_.close();
}

// 返回当前串口 worker 是否处于运行状态。
bool SerialWorker::isRunning() const { return running_.load(); }

// 更新发送线程下一次要发给下位机的控制命令。
void SerialWorker::updateCommand(const SerialCommand &command, bool single_shoot) {
  {
    std::lock_guard<std::mutex> lock(command_mutex_);
    latest_command_ = command;
    constexpr double kDegToRad = std::numbers::pi / 180.0;
    latest_command_.yaw = L6Telemetry::limit_rad(
        latest_command_.yaw + config_.command_yaw_offset_deg * kDegToRad);
    latest_command_.pitch += config_.command_pitch_offset_deg * kDegToRad;
    last_command_update_ = std::chrono::steady_clock::now();
    has_command_ = true;
    command_timed_out_ = false;
    single_shoot_ = single_shoot;
    ++command_generation_;
  }
  tx_cv_.notify_one();
}

// 获取最近一次从串口解析出的机器人状态。
std::optional<RobotState> SerialWorker::latestState() const {
  std::lock_guard<std::mutex> lock(state_mutex_);
  return latest_state_;
}

// 运行时开关 seq 丢包检测。
void SerialWorker::setPacketLossCheckEnable(bool enable) {
  protocol_.setPacketLossCheckEnable(enable);
}

// 查询当前是否启用 seq 丢包检测。
bool SerialWorker::packetLossCheckEnable() const {
  return protocol_.packetLossCheckEnable();
}

// 获取协议层累计检测到的丢包数量。
std::uint64_t SerialWorker::droppedPacketCount() const {
  return protocol_.droppedPacketCount();
}

std::uint64_t SerialWorker::skippedByteCount() const {
  return protocol_.skippedByteCount();
}

// 返回成功完整写入底层串口的控制帧数量；不代表下位机已经执行该命令。
std::uint64_t SerialWorker::sentCommandCount() const {
  return sent_command_count_.load();
}

// 获取最近一次确认完整写入串口的命令，用于运行时诊断和硬件联调。
std::optional<SerialCommand>
SerialWorker::latestSentCommand() const {
  std::lock_guard<std::mutex> lock(sent_command_mutex_);
  return latest_sent_command_;
}

std::optional<SerialCommandTiming> SerialWorker::latestCommandTiming() const {
  std::lock_guard<std::mutex> lock(sent_command_mutex_);
  return latest_command_timing_;
}

// 返回通过 CRC 和协议长度检查后解析出的下位机状态帧数量。
std::uint64_t SerialWorker::receivedStateCount() const {
  return received_state_count_.load();
}

// 返回底层串口未完整写入的控制帧数量。
std::uint64_t SerialWorker::failedCommandCount() const {
  return failed_command_count_.load();
}

// 确保串口打开；如果串口断开，会串行化重连尝试。
bool SerialWorker::ensureOpen() {
  if (port_.isOpen()) {
    return true;
  }

  return port_.open();
}

// 接收线程：读取串口字节、解包 RobotState，并维护云台 RPY 历史。
void SerialWorker::rxLoop() {
  const auto reconnect_interval =
      std::chrono::milliseconds(std::max(config_.reconnect_interval_ms, 1));
  const auto rx_buffer_size = std::max<std::size_t>(config_.rx_buffer_size, 1);
  const auto imu_delay = std::chrono::microseconds(static_cast<long long>(
      std::llround((std::isfinite(config_.imu_delay_ms) && config_.imu_delay_ms > 0.0
                        ? config_.imu_delay_ms
                        : 0.0) *
                   1000.0)));
  std::vector<std::uint8_t> buffer(rx_buffer_size);
  RxBatchTimestampEstimator rx_timestamp_estimator;

  while (running_.load()) {
    const bool was_open = port_.isOpen();
    if (!ensureOpen()) {
      rx_timestamp_estimator.reset();
      std::this_thread::sleep_for(reconnect_interval);
      continue;
    }
    if (!was_open) {
      rx_timestamp_estimator.reset();
    }

    const auto bytes_read = port_.read(buffer);
    if (bytes_read == 0) {
      continue;
    }
    const auto batch_received_at = std::chrono::steady_clock::now();

    auto states = protocol_.feed(
        std::span<const std::uint8_t>{buffer.data(), bytes_read});
    if (states.empty()) {
      continue;
    }

    const auto batch_time = imu_delay > std::chrono::microseconds::zero()
                                ? batch_received_at - imu_delay
                                : batch_received_at;
    rx_timestamp_estimator.assign(states, batch_time);

    received_state_count_.fetch_add(states.size());

    std::vector<TimedGimbalPose> accepted_poses;
    accepted_poses.reserve(states.size());
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      for (const auto &state : states) {
        if (!gimbal_history_.empty() &&
            state.timestamp <= gimbal_history_.back().timestamp) {
          L6Telemetry::logWarn(
              "serial gimbal history timestamp is not increasing");
          continue;
        }

        latest_state_ = state;
        gimbal_history_.push_back(state);
        accepted_poses.push_back(TimedGimbalPose{
            toBarrelPose(L6Telemetry::rpyToQuaternion(
                state.rpy.roll, state.rpy.pitch, state.rpy.yaw)),
            state.timestamp});

        while (gimbal_history_.size() > max_gimbal_history_size_) {
          gimbal_history_.pop_front();
        }
      }
    }
    pose_cv_.notify_all();

    if (!accepted_poses.empty()) {
      GimbalPoseCallback callback;
      {
        std::lock_guard<std::mutex> lock(pose_callback_mutex_);
        callback = gimbal_pose_callback_;
      }
      if (callback) {
        for (const auto &pose : accepted_poses) {
          callback(pose.rotation, pose.timestamp);
        }
      }
    }
  }
}

// 发送线程：新命令到达时立即事件唤醒发送，空闲时按配置频率周期保活重发。
void SerialWorker::txLoop() {
  const int tx_rate_hz = std::max(config_.tx_rate_hz, 1);
  const auto period =
      std::chrono::microseconds(std::max(1, 1'000'000 / tx_rate_hz));
  // 限制连续事件写入的最小间隔，既大幅压缩排队延迟，又避免突发流量冲垮下位机串口。
  const auto min_tx_gap = std::min(period, std::chrono::microseconds(1500));
  const auto command_timeout =
      std::chrono::milliseconds(std::max(config_.command_timeout_ms, 1));
  const auto reconnect_interval =
      std::chrono::milliseconds(std::max(config_.reconnect_interval_ms, 1));

  std::uint64_t timed_generation = 0;
  std::uint64_t last_sent_generation = 0;
  std::chrono::steady_clock::time_point last_write_at{};
  while (running_.load()) {
    if (!ensureOpen()) {
      std::unique_lock<std::mutex> lock(command_mutex_);
      tx_cv_.wait_for(lock, reconnect_interval, [&] { return !running_.load(); });
      continue;
    }

    SerialCommand command{};
    bool command_expired = false;
    bool single_shoot = false;
    std::uint64_t generation = 0;
    std::uint64_t observed_generation = 0;
    std::chrono::steady_clock::time_point queued_at{};
    {
      std::lock_guard<std::mutex> lock(command_mutex_);
      const auto now = std::chrono::steady_clock::now();
      observed_generation = command_generation_;
      const bool command_is_fresh =
          has_command_ && now - last_command_update_ <= command_timeout;
      if (command_is_fresh) {
        command = latest_command_;
        command_timed_out_ = false;
        single_shoot = single_shoot_;
        generation = command_generation_;
        queued_at = last_command_update_;
      } else {
        // 协议没有独立的 hold/valid
        // 位；保留最后设定值以避免云台突跳，强制关火。
        if (has_command_) {
          command = latest_command_;
          if (!command_timed_out_) {
            command_timed_out_ = true;
            command_expired = true;
          }
        }
        command.shoot = false;
      }
    }

    if (command_expired) {
      L6Telemetry::logWarn("serial command expired; sending safe command",
                           command_timeout.count());
    }

    const auto bytes = protocol_.encodeCommand(command);
    const auto write_started_at = std::chrono::steady_clock::now();
    if (port_.write(bytes) == bytes.size()) {
      const auto write_completed_at = std::chrono::steady_clock::now();
      last_write_at = write_completed_at;
      if (single_shoot && command.shoot) {
        std::lock_guard<std::mutex> lock(command_mutex_);
        // 写串口期间可能收到新命令，不能清除新一代命令的射击位。
        if (command_generation_ == generation) latest_command_.shoot = false;
      }
      {
        std::lock_guard<std::mutex> lock(sent_command_mutex_);
        latest_sent_command_ = command;
        if (generation != 0 && generation != timed_generation) {
          latest_command_timing_ = SerialCommandTiming{
              queued_at, write_started_at, write_completed_at};
          timed_generation = generation;
        }
      }
      sent_command_count_.fetch_add(1);
    } else {
      last_write_at = std::chrono::steady_clock::now();
      failed_command_count_.fetch_add(1);
    }
    last_sent_generation = observed_generation;

    const auto next_periodic = last_write_at + period;
    bool woke_for_new_command = false;
    {
      std::unique_lock<std::mutex> lock(command_mutex_);
      woke_for_new_command = tx_cv_.wait_until(lock, next_periodic, [&] {
        return !running_.load() || command_generation_ != last_sent_generation;
      });
    }
    if (!running_.load()) {
      break;
    }
    if (woke_for_new_command) {
      const auto earliest_send = last_write_at + min_tx_gap;
      if (std::chrono::steady_clock::now() < earliest_send) {
        std::unique_lock<std::mutex> lock(command_mutex_);
        tx_cv_.wait_until(lock, earliest_send, [&] { return !running_.load(); });
      }
    }
  }
}

// 把下位机上报的姿态转换成 L3 需要的 barrel -> world。
//
// 本项目 world 直接取 imu_abs（IMU 轴向），barrel 则是独立定义的右手系，
// 因此两者之间就是一次普通的链式复合，而不是相似变换：
//   R_world_barrel = R_world_imu * R_imu_barrel
// 只有当 world 自身也跟着 barrel 一起重标记时（例如 sp_vision）才会退化成
// R_imu_barrel^T * R_world_imu * R_imu_barrel，本项目不采用那套约定。
//
// 这一步必须留在 L1：L3 收到的姿态必须已经是 barrel -> world，否则每个用到
// gimbalPoseAt 的下游都要各自补一遍轴向转换。
Eigen::Quaterniond SerialWorker::toBarrelPose(
    const Eigen::Quaterniond &q_world_imu) const {
  if (!config_.imuBarrelRotationNeeded()) {
    return q_world_imu.normalized();
  }

  const Eigen::Matrix3d R_world_barrel =
      q_world_imu.toRotationMatrix() * config_.R_imu_barrel;
  return Eigen::Quaterniond(R_world_barrel).normalized();
}

bool SerialWorker::waitPose(
    std::chrono::steady_clock::time_point timestamp) const {
  return waitPoseUntil(timestamp, std::chrono::steady_clock::now() +
      std::chrono::milliseconds(config_.pose_wait_ms));
}

std::optional<Eigen::Quaterniond> SerialWorker::roiPosePreview(
    std::chrono::steady_clock::time_point image_time) const {
  std::lock_guard<std::mutex> lock(state_mutex_);
  if (gimbal_history_.size() < 2) return std::nullopt;
  const auto sample = [this](const RobotState& state) {
    return TimedGimbalPose{toBarrelPose(L6Telemetry::rpyToQuaternion(
      state.rpy.roll, state.rpy.pitch, state.rpy.yaw)), state.timestamp};
  };
  return previewRoiPose(sample(gimbal_history_[gimbal_history_.size() - 2]),
                        sample(gimbal_history_.back()), image_time);
}

bool SerialWorker::waitPoseUntil(
    std::chrono::steady_clock::time_point timestamp,
    std::chrono::steady_clock::time_point deadline) const {
  std::unique_lock<std::mutex> lock(state_mutex_);
  pose_cv_.wait_until(lock, deadline, [&] {
        return !running_.load() || (!gimbal_history_.empty() &&
               gimbal_history_.back().timestamp > timestamp);
      });
  return !gimbal_history_.empty() && gimbal_history_.back().timestamp > timestamp;
}

void SerialWorker::setGimbalPoseCallback(GimbalPoseCallback callback) {
  std::lock_guard<std::mutex> lock(pose_callback_mutex_);
  gimbal_pose_callback_ = std::move(callback);
}

bool SerialWorker::hasPoseCovering(
    std::chrono::steady_clock::time_point timestamp) const {
  std::lock_guard<std::mutex> lock(state_mutex_);
  return !gimbal_history_.empty() &&
         gimbal_history_.back().timestamp >= timestamp;
}

// 按时间戳查询云台姿态；找到前后两帧 RPY 后再转四元数并 slerp。
std::optional<Eigen::Quaterniond> SerialWorker::latestGimbalPose() const {
  std::lock_guard<std::mutex> lock(state_mutex_);
  if (gimbal_history_.empty()) {
    return std::nullopt;
  }
  const auto &state = gimbal_history_.back();
  return toBarrelPose(L6Telemetry::rpyToQuaternion(state.rpy.roll,
                                                   state.rpy.pitch,
                                                   state.rpy.yaw));
}

std::uint64_t SerialWorker::poseBeforeHistoryCount() const {
  return pose_before_history_count_.load();
}

std::uint64_t SerialWorker::poseAfterHistoryCount() const {
  return pose_after_history_count_.load();
}

std::optional<Eigen::Quaterniond> SerialWorker::gimbalPoseAt(
    std::chrono::steady_clock::time_point timestamp) const {
  std::lock_guard<std::mutex> lock(state_mutex_);

  if (gimbal_history_.empty()) {
    L6Telemetry::logWarn("gimbal pose history empty");
    return std::nullopt;
  }

  // 先在 IMU 约定下完成 slerp，最后统一右乘一次 R_imu_barrel。
  // 右乘常量与 slerp 可交换（slerp(q1*C, q2*C, t) == slerp(q1, q2, t)*C），
  // 所以插值前转还是插值后转结果一致，转一次更省。
  const auto to_quaternion = [](const RobotState &state) {
    return L6Telemetry::rpyToQuaternion(state.rpy.roll, state.rpy.pitch,
                                        state.rpy.yaw);
  };

  // 两个越界分支都退化为边界姿态。这一路每帧都会走到（相机时间戳没有补
  // 曝光与传输耗时，约等于"现在"，而最新姿态采样平均已有半个采样周期的年龄），
  // 所以逐帧打印会把真正的告警冲掉——这里只累加计数器，频次用
  // poseAfterHistoryCount() 观察，遥测里也发了出去。
  if (timestamp <= gimbal_history_.front().timestamp) {
    pose_before_history_count_.fetch_add(1, std::memory_order_relaxed);
    return toBarrelPose(to_quaternion(gimbal_history_.front()));
  }

  if (timestamp >= gimbal_history_.back().timestamp) {
    pose_after_history_count_.fetch_add(1, std::memory_order_relaxed);
    return toBarrelPose(to_quaternion(gimbal_history_.back()));
  }

  const auto upper = std::lower_bound(
      gimbal_history_.begin(), gimbal_history_.end(), timestamp,
      [](const RobotState &state,
         const std::chrono::steady_clock::time_point &t) {
        return state.timestamp < t;
      });

  if (upper == gimbal_history_.begin() || upper == gimbal_history_.end()) {
    L6Telemetry::logWarn("gimbal pose search invalid");
    return std::nullopt;
  }

  const auto &before = *(upper - 1);
  const auto &after = *upper;

  const double interval =
      std::chrono::duration<double>(after.timestamp - before.timestamp).count();
  if (interval <= 0.0) {
    L6Telemetry::logWarn("gimbal pose interval invalid");
    return toBarrelPose(to_quaternion(before));
  }

  const double elapsed =
      std::chrono::duration<double>(timestamp - before.timestamp).count();
  const double ratio = elapsed / interval;

  return toBarrelPose(L6Telemetry::slerpQuaternion(
      to_quaternion(before), to_quaternion(after), ratio));
}

} // namespace L1Sensor
