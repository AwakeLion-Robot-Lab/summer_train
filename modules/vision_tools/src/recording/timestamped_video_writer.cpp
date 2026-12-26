#include "timestamped_video_writer.hpp"

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <opencv2/imgcodecs.hpp>

extern "C" {
#include <libavcodec/packet.h>
#include <libavformat/avformat.h>
#include <libavutil/error.h>
}

namespace vision_tools {
namespace {

void check(int result, const char* operation)
{
  if (result < 0) {
    char message[AV_ERROR_MAX_STRING_SIZE]{};
    av_strerror(result, message, sizeof(message));
    throw std::runtime_error(std::string(operation) + ": " + message);
  }
}

}  // namespace

TimestampedVideoWriter::~TimestampedVideoWriter()
{
  try {
    close();
  } catch (...) {
    // Explicit close reports errors to Recorder; destruction must not throw.
  }
}

void TimestampedVideoWriter::open(
  const std::filesystem::path& path, cv::Size size, double max_fps)
{
  max_fps_ = max_fps;
  check(avformat_alloc_output_context2(
          &context_, nullptr, "matroska", path.c_str()), "allocate MKV writer");
  if (!context_) throw std::runtime_error("allocate MKV writer failed");
  stream_ = avformat_new_stream(context_, nullptr);
  if (!stream_) throw std::runtime_error("allocate MKV stream failed");
  stream_->time_base = AVRational{1, 1000};
  auto* codec = stream_->codecpar;
  codec->codec_type = AVMEDIA_TYPE_VIDEO;
  codec->codec_id = AV_CODEC_ID_MJPEG;
  codec->width = size.width;
  codec->height = size.height;
  codec->format = AV_PIX_FMT_YUVJ420P;
  check(avio_open(&context_->pb, path.c_str(), AVIO_FLAG_WRITE), "open MKV output");
  check(avformat_write_header(context_, nullptr), "write MKV header");
  header_written_ = true;
}

void TimestampedVideoWriter::write(
  const cv::Mat& image, std::chrono::nanoseconds relative_time)
{
  const auto pts = av_rescale_q(relative_time.count(), AVRational{1, 1000000000},
                              stream_->time_base);
  if (pts <= last_pts_) {
    throw std::runtime_error("MKV capture timestamps must increase at millisecond precision");
  }
  std::vector<unsigned char> jpeg;
  if (!cv::imencode(".jpg", image, jpeg, {cv::IMWRITE_JPEG_QUALITY, 90})) {
    throw std::runtime_error("encode MJPEG frame failed");
  }
  const auto free_packet = [](AVPacket* packet) { av_packet_free(&packet); };
  std::unique_ptr<AVPacket, decltype(free_packet)> packet(av_packet_alloc(), free_packet);
  if (!packet) throw std::runtime_error("allocate video packet failed");
  check(av_new_packet(packet.get(), static_cast<int>(jpeg.size())), "allocate JPEG packet");
  std::copy(jpeg.begin(), jpeg.end(), packet->data);
  packet->pts = packet->dts = pts;
  // PTS determines all inter-frame gaps. The final image is shown for one
  // nominal frame period; it has no following capture to define its duration.
  packet->duration = std::max<std::int64_t>(1, av_rescale_q(
    static_cast<std::int64_t>(1000000000.0 / max_fps_),
    AVRational{1, 1000000000}, stream_->time_base));
  packet->stream_index = stream_->index;
  packet->flags = AV_PKT_FLAG_KEY;
  check(av_interleaved_write_frame(context_, packet.get()), "write MKV frame");
  last_pts_ = pts;
}

void TimestampedVideoWriter::close()
{
  if (!context_) return;
  int result = header_written_ ? av_write_trailer(context_) : 0;
  if (context_->pb) {
    const int close_result = avio_closep(&context_->pb);
    if (result >= 0) result = close_result;
  }
  avformat_free_context(context_);
  context_ = nullptr;
  stream_ = nullptr;
  header_written_ = false;
  check(result, "finalize MKV output");
}

}  // namespace vision_tools
