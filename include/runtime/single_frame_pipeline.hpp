#pragma once

#include <chrono>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>

namespace runtime {

// One producer, one consumer. Unlike LatestBuffer, publishing keeps at most one
// frame running ahead of the consumer: if the consumer is already parked waiting
// in readFor(), handoff completes without stalling the producer for a round-trip
// wakeup; if the consumer is still busy, the producer waits for consumption
// BEFORE reading/processing another frame. Produce returns nullopt at end of
// input and must have bounded waits.
template<class T>
class SingleFramePipeline {
public:
  enum class ReadStatus { Value, Timeout, Closed };

  template<class Produce>
  explicit SingleFramePipeline(Produce produce)
    : worker_([this, produce = std::move(produce)](std::stop_token stop) mutable {
        try {
          while (!stop.stop_requested()) {
            auto next = produce();
            if (!next) break;
            std::unique_lock lock(mutex_);
            if (slot_ && !cv_.wait(lock, stop, [this] { return !slot_; })) break;
            if (stop.stop_requested()) break;
            const bool direct_handoff = consumer_waiting_;
            slot_ = std::move(*next);
            consumer_waiting_ = false;
            if (direct_handoff) {
              lock.unlock();
              cv_.notify_one();
              continue;
            }
            cv_.notify_one();
            if (!cv_.wait(lock, stop, [this] { return !slot_; })) break;
          }
        } catch (...) {
          std::lock_guard lock(mutex_);
          error_ = std::current_exception();
        }
        {
          std::lock_guard lock(mutex_);
          closed_ = true;
        }
        cv_.notify_all();
      }) {}

  ~SingleFramePipeline() { stop(); }
  SingleFramePipeline(const SingleFramePipeline&) = delete;
  SingleFramePipeline& operator=(const SingleFramePipeline&) = delete;

  template<class Rep, class Period>
  ReadStatus readFor(T& out, std::chrono::duration<Rep, Period> timeout) {
    std::unique_lock lock(mutex_);
    if (!slot_ && !closed_) {
      consumer_waiting_ = true;
      const bool ready = cv_.wait_for(lock, timeout, [this] { return slot_ || closed_; });
      consumer_waiting_ = false;
      if (!ready) return ReadStatus::Timeout;
    }
    if (error_) std::rethrow_exception(error_);
    if (!slot_) return ReadStatus::Closed;
    out = std::move(*slot_);
    slot_.reset();
    lock.unlock();
    cv_.notify_one();
    return ReadStatus::Value;
  }

  // Consumer/lifecycle thread only. Joining before destroying detector/tracker,
  // camera and serial prevents borrowed production dependencies outliving run().
  void stop() {
    worker_.request_stop();
    if (worker_.joinable()) worker_.join();
    std::lock_guard lock(mutex_);
    slot_.reset();
    consumer_waiting_ = false;
  }

private:
  std::mutex mutex_;
  std::condition_variable_any cv_;
  std::optional<T> slot_;
  std::exception_ptr error_;
  bool consumer_waiting_{false};
  bool closed_{false};
  // Last member: all synchronization state exists before the worker starts.
  std::jthread worker_;
};

} // namespace runtime
