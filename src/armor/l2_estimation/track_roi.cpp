#include "l2_estimation/armor/track_roi.hpp"

#include "l2_estimation/armor/armor_matcher.hpp"

#include <Eigen/Core>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace L3Estimation::Roi {

namespace {

// 保持中心不动按比例放大矩形，再裁回图像范围内。
cv::Rect expandAndClip(const cv::Rect & rect, double ratio, const cv::Rect & image_rect)
{
  const double center_x = rect.x + rect.width * 0.5;
  const double center_y = rect.y + rect.height * 0.5;
  const int width = std::max(1, static_cast<int>(std::round(rect.width * ratio)));
  const int height = std::max(1, static_cast<int>(std::round(rect.height * ratio)));
  cv::Rect expanded(
    static_cast<int>(std::round(center_x - width * 0.5)),
    static_cast<int>(std::round(center_y - height * 0.5)), width, height);
  return expanded & image_rect;
}

}  // namespace

std::optional<cv::Rect> bounds(const Focus & focus, const cv::Size & image_size)
{
  if (focus.target == nullptr || image_size.width <= 0 || image_size.height <= 0) {
    return std::nullopt;
  }

  // 与滤波器同一个外推截止：超过 temp_lost_predict_time 没更新就只推到截止时刻。
  EskfTarget predicted = focus.target->snapshot();
  if (focus.motion_end > predicted.t()) {
    predicted.predict(focus.motion_end);
  }
  const Eigen::VectorXd state = predicted.rawState();

  std::vector<cv::Point2f> points;
  points.reserve(static_cast<std::size_t>(predicted.armor_num()) * 4);
  for (int id = 0; id < predicted.armor_num(); ++id) {
    for (const bool is_left : {true, false}) {
      const auto endpoints = focus.ctx.project(id, is_left, state);
      for (const cv::Point2f & point : {endpoints.first, endpoints.second}) {
        if (std::isfinite(point.x) && std::isfinite(point.y)) {
          points.push_back(point);
        }
      }
    }
  }
  if (points.empty()) {
    return std::nullopt;
  }

  const cv::Rect image_rect(0, 0, image_size.width, image_size.height);
  const cv::Rect box = cv::boundingRect(points);
  if ((box & image_rect).empty()) {
    return std::nullopt;
  }
  return box;
}

std::vector<L2Perception::LightHint> hints(const Focus & focus)
{
  std::vector<L2Perception::LightHint> result;
  if (focus.target == nullptr) {
    return result;
  }
  EskfTarget predicted = focus.target->snapshot();
  if (focus.motion_end > predicted.t()) {
    predicted.predict(focus.motion_end);
  }
  const Eigen::VectorXd state = predicted.rawState();
  for (const auto & [id, is_left] : lightSlots(predicted, state, focus.ctx, {})) {
    const auto [top, bottom] = focus.ctx.project(id, is_left, state);
    if (
      std::isfinite(top.x) && std::isfinite(top.y) && std::isfinite(bottom.x) &&
      std::isfinite(bottom.y)) {
      result.push_back({top, bottom});
    }
  }
  return result;
}

cv::Rect light(const cv::Rect & box, const cv::Size & image_size)
{
  const cv::Rect image_rect(0, 0, image_size.width, image_size.height);
  constexpr double kExpandRatio = 1.6;
  const cv::Rect expanded = expandAndClip(box, kExpandRatio, image_rect);
  return expanded.empty() ? image_rect : expanded;
}

cv::Rect net(
  const Focus & focus, const cv::Rect & box, const cv::Size & image_size,
  double target_wh_ratio)
{
  const cv::Rect image_rect(0, 0, image_size.width, image_size.height);
  if (focus.target == nullptr) {
    return image_rect;
  }

  // 基地尺寸大、整车模型退化，ROI 放得更宽。
  constexpr double kExpandRatio = 1.4;
  constexpr double kExpandRatioBase = 3.0;
  cv::Rect rect = expandAndClip(
    box, VehicleModel::isBase(focus.target->name) ? kExpandRatioBase : kExpandRatio,
    image_rect);
  if (rect.empty()) {
    return image_rect;
  }

  // ① 按网络输入宽高比修正形状：相机图像的长宽比通常与网络输入不一致，直接
  //    letterbox 会整体缩小，先把 ROI 修成同一比例能少填不少边。
  const double ratio =
    (std::isfinite(target_wh_ratio) && target_wh_ratio > 0.0) ? target_wh_ratio : 1.0;
  double target_width = std::max(rect.width, 1);
  double target_height = std::max(rect.height, 1);
  if (target_width / target_height < ratio) {
    target_width = target_height * ratio;
  } else {
    target_height = target_width / ratio;
  }
  const double center_x = rect.x + rect.width * 0.5;
  const double center_y = rect.y + rect.height * 0.5;
  cv::Rect ratio_rect(
    static_cast<int>(std::round(center_x - target_width * 0.5)),
    static_cast<int>(std::round(center_y - target_height * 0.5)),
    static_cast<int>(std::round(target_width)),
    static_cast<int>(std::round(target_height)));
  ratio_rect &= image_rect;
  if (ratio_rect.empty()) {
    return image_rect;
  }

  // ② 按距上次更新的时长线性膨胀，超时退化成整图；膨胀过程保持网络宽高比
  //    （1:1 方形或 4:3 等非方形输入均不浪费有效像素）。
  const double base_width = std::max(1.0, static_cast<double>(ratio_rect.width));
  const double base_height = std::max(1.0, static_cast<double>(ratio_rect.height));
  const double max_width = std::max(
    static_cast<double>(image_size.width),
    static_cast<double>(image_size.height) * ratio);
  const double max_height = max_width / ratio;
  double width = max_width;
  double height = max_height;
  if (focus.lost_thres > 0.0 && focus.lost_time < focus.lost_thres) {
    const double fraction = std::clamp(focus.lost_time / focus.lost_thres, 0.0, 1.0);
    width = base_width + (max_width - base_width) * fraction;
    height = base_height + (max_height - base_height) * fraction;
  }

  // ③ 按目标宽高比居中裁回图像范围。
  const int out_width = std::max(1, static_cast<int>(std::round(width)));
  const int out_height = std::max(1, static_cast<int>(std::round(height)));
  const int out_center_x = ratio_rect.x + ratio_rect.width / 2;
  const int out_center_y = ratio_rect.y + ratio_rect.height / 2;
  cv::Rect expanded(
    out_center_x - out_width / 2, out_center_y - out_height / 2, out_width, out_height);
  expanded &= image_rect;
  return expanded.empty() ? image_rect : expanded;
}

}  // namespace L3Estimation::Roi
