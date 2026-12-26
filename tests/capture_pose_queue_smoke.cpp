#include "tools/capture/pending_pose_frames.hpp"

#include <chrono>
#include <iostream>
#include <optional>
#include <vector>

int main()
{
  using namespace std::chrono_literals;
  using Clock = capture::PendingPoseFrames::Clock;
  const auto epoch = Clock::time_point{};
  capture::PendingPoseFrames pending{42ms};
  cv::Mat image(4, 4, CV_8UC3, cv::Scalar::all(20));
  for (int ms : {0, 10, 20, 30}) {
    pending.push(image, epoch + std::chrono::milliseconds(ms),
                 epoch + std::chrono::milliseconds(ms));
  }
  image.setTo(cv::Scalar::all(99));  // queued images must own their pixels
  auto now = epoch + 20ms;
  const auto lookup = [&](Clock::time_point timestamp) -> std::optional<Eigen::Quaterniond> {
    if (now < timestamp + 22ms) return std::nullopt;
    return Eigen::Quaterniond::Identity();
  };
  std::vector<Clock::time_point> saved;
  bool pixels_okay = true;
  const auto save = [&](const cv::Mat& frame, const auto&, Clock::time_point timestamp) {
    pixels_okay = pixels_okay && frame.at<cv::Vec3b>(0, 0)[0] == 20;
    saved.push_back(timestamp);
    return true;
  };
  pending.drain(now, lookup, save);
  if (!saved.empty() || pending.size() != 4) return 1;
  now = epoch + 42ms;
  pending.drain(now, lookup, save);
  if (saved.size() != 3 || pending.size() != 1 || pending.missing_pose != 0) return 2;
  // Stop-time drain must retain the last image while its pose arrives.
  now = epoch + 52ms;
  pending.drain(now, lookup, save);
  if (saved.size() != 4 || pending.size() != 0 || !pixels_okay) return 3;
  for (std::size_t i = 0; i < saved.size(); ++i) {
    if (saved[i] != epoch + std::chrono::milliseconds(i * 10)) return 4;
  }

  capture::PendingPoseFrames disconnected{42ms, 2};
  for (int ms : {0, 10, 20}) {
    disconnected.push(image, epoch + std::chrono::milliseconds(ms),
                      epoch + std::chrono::milliseconds(ms));
  }
  const auto no_pose = [](auto) -> std::optional<Eigen::Quaterniond> { return std::nullopt; };
  disconnected.drain(epoch + 100ms, no_pose, save);
  if (disconnected.overflow != 1 || disconnected.missing_pose != 2 ||
      disconnected.size() != 0 || saved.size() != 4) return 5;
  std::cout << "Capture pose queue smoke test passed\n";
  return 0;
}
