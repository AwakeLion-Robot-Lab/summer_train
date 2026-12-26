#pragma once

#include <array>
#include <opencv2/core/types.hpp>
#include <vector>

namespace L2Perception::Buff {

// RuneModel 四点是靶面突出边缘的中心，沿周向排列，可送入现有 PnP。
struct ModelDetection {
  cv::Rect2f box;
  std::array<cv::Point2f, 4> keypoints;
  cv::Point2f center;
  float confidence{};
  int class_id{}; // RuneModel: 0=待打，1=小符已激活，2=大符已激活。
  bool active{};
};

// 源 RuneDetector 的二维输出。靶心 corners 是四个边缘中心，不是外接框角点。
struct Icon {
  cv::Point2f center{};
  double score{0.0};
};

struct Bullseye {
  cv::Point2f center{};
  std::array<cv::Point2f, 4> corners{};
  // 保持源工程语义：RuneModel 用 !active 判断“未激活”。
  bool active{false};
  double score{0.0};
};

struct Detections {
  std::vector<Icon> icons;
  std::vector<Bullseye> bullseyes;
  // 保留网络原始检测用于显示；几何精修失败的框仍可看见，但不送入跟踪。
  std::vector<ModelDetection> model_detections;
};

}  // namespace L2Perception::Buff
