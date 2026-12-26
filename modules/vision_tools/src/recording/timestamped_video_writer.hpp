#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <opencv2/core/mat.hpp>

struct AVFormatContext;
struct AVStream;

namespace vision_tools {

// MJPEG packets in Matroska retain nonuniform capture intervals without
// duplicating images or changing the corresponding pose timestamps.
class TimestampedVideoWriter {
public:
  TimestampedVideoWriter() = default;
  ~TimestampedVideoWriter();
  TimestampedVideoWriter(const TimestampedVideoWriter&) = delete;
  TimestampedVideoWriter& operator=(const TimestampedVideoWriter&) = delete;

  void open(const std::filesystem::path& path, cv::Size size, double max_fps);
  void write(const cv::Mat& image, std::chrono::nanoseconds relative_time);
  void close();

private:
  AVFormatContext* context_ = nullptr;
  AVStream* stream_ = nullptr;
  bool header_written_ = false;
  double max_fps_ = 30.0;
  std::int64_t last_pts_ = -1;
};

}  // namespace vision_tools
