#include "l1_perception/armor/armor_refiner.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace L2Perception
{
namespace
{

float distance(const cv::Point2f& left, const cv::Point2f& right) noexcept
{
  return static_cast<float>(cv::norm(left - right));
}

bool finiteCorners(const std::array<cv::Point2f, 4>& corners) noexcept
{
  return std::all_of(corners.begin(), corners.end(), [](const cv::Point2f& point) {
    return std::isfinite(point.x) && std::isfinite(point.y);
  });
}

// 严格凸四边形返回绕向；交叉、凹陷或退化返回 0。
int quadWinding(const std::array<cv::Point2f, 4>& corners) noexcept
{
  int winding = 0;
  for (std::size_t index = 0; index < corners.size(); ++index) {
    const cv::Point2f a = corners[(index + 1) % 4] - corners[index];
    const cv::Point2f b = corners[(index + 2) % 4] - corners[(index + 1) % 4];
    const double cross = static_cast<double>(a.x) * b.y - static_cast<double>(a.y) * b.x;
    if (!std::isfinite(cross) || std::abs(cross) < 1e-4) {
      return 0;
    }
    const int sign = cross > 0 ? 1 : -1;
    if (winding != 0 && winding != sign) {
      return 0;
    }
    winding = sign;
  }
  return winding;
}

// 连续饱和感知颜色差分底图：
// 兼顾过曝白核（min(target, G) 从 220 线性平滑过渡到 252 映射至 255）与纯色光晕
// 0.5 * max(0, target - opponent)。相比 245 硬阶跃可消除灯条端点的帧间跳变抖动，
// 同时白背景/海报（如 BGR=(255,232,235) 映射约 95）相对白核（255）仍保持高对比度。
struct ColorFeature
{
  int target{-1};
  int opponent{-1};
  float sat_low{220.0F};
  float sat_span{32.0F};
  float gain{0.5F};

  float operator()(const cv::Vec3b& pixel) const noexcept
  {
    if (target < 0) {
      return (pixel[0] + pixel[1] + pixel[2]) / 3.0F;
    }
    const float diff = gain * std::max(0.0F, static_cast<float>(pixel[target]) - pixel[opponent]);
    const float core_min = std::min(static_cast<float>(pixel[target]), static_cast<float>(pixel[1]));
    const float sat = std::clamp((core_min - sat_low) / sat_span, 0.0F, 1.0F);
    return std::max(diff, 255.0F * sat);
  }
};

ColorFeature featureForColor(ArmorColor color) noexcept
{
  ColorFeature feature;
  if (color == ArmorColor::Blue) {
    feature.target = 0;
    feature.opponent = 2;
  } else if (color == ArmorColor::Red) {
    feature.target = 2;
    feature.opponent = 0;
  }
  return feature;
}

float sampleBilinear(const cv::Mat& image, float x, float y, const ColorFeature& feature) noexcept
{
  if (!(x >= 0.0F && y >= 0.0F && x <= image.cols - 1.0F && y <= image.rows - 1.0F)) {
    return -1.0F;
  }
  const int x0 = std::min(static_cast<int>(x), image.cols - 2);
  const int y0 = std::min(static_cast<int>(y), image.rows - 2);
  const float fx = x - static_cast<float>(x0);
  const float fy = y - static_cast<float>(y0);
  const auto value = [&](int col, int row) { return feature(image.at<cv::Vec3b>(row, col)); };
  const float top = value(x0, y0) * (1.0F - fx) + value(x0 + 1, y0) * fx;
  const float bottom = value(x0, y0 + 1) * (1.0F - fx) + value(x0 + 1, y0 + 1) * fx;
  return top * (1.0F - fy) + bottom * fy;
}

struct ProfileRow
{
  float s{0.0F};
  float center{0.0F};
  float contrast{0.0F};
  float halfmax_width{1.0F};
  bool inside{false};
  bool valid{false};
};

struct RefinedBar
{
  cv::Point2f top{};
  cv::Point2f bottom{};
  cv::Point2f center{};
  float length{0.0F};
  float endpoint_distance{0.0F};
};

cv::Rect bandBoundingRect(const cv::Point2f& top, const cv::Point2f& bottom, int half,
                          int first, int last, const cv::Size& image_size) noexcept
{
  const cv::Point2f delta = bottom - top;
  const float bar_len = static_cast<float>(cv::norm(delta));
  if (!(bar_len >= 1.0F)) {
    return {};
  }
  const cv::Point2f along = delta / bar_len;
  const cv::Point2f across(-along.y, along.x);
  const auto pt = [&](int s, int k) {
    return top + along * static_cast<float>(s) + across * static_cast<float>(k);
  };
  const std::array<cv::Point2f, 4> corners{
    pt(first, -half), pt(first, half), pt(last, half), pt(last, -half)};
  float min_x = corners[0].x;
  float max_x = corners[0].x;
  float min_y = corners[0].y;
  float max_y = corners[0].y;
  for (std::size_t i = 1; i < corners.size(); ++i) {
    min_x = std::min(min_x, corners[i].x);
    max_x = std::max(max_x, corners[i].x);
    min_y = std::min(min_y, corners[i].y);
    max_y = std::max(max_y, corners[i].y);
  }
  const int x0 = static_cast<int>(std::floor(min_x));
  const int y0 = static_cast<int>(std::floor(min_y));
  const int x1 = static_cast<int>(std::ceil(max_x)) + 1;
  const int y1 = static_cast<int>(std::ceil(max_y)) + 1;
  return cv::Rect(x0, y0, std::max(0, x1 - x0), std::max(0, y1 - y0)) &
         cv::Rect(0, 0, image_size.width, image_size.height);
}

std::optional<RefinedBar> refineLightbar(const cv::Mat& image, const cv::Point2f& top,
                                         const cv::Point2f& bottom, const ColorFeature& feature,
                                         const ArmorRefinerConfig& config,
                                         cv::Rect* band_rect = nullptr)
{
  const cv::Point2f delta = bottom - top;
  const float bar_len = static_cast<float>(cv::norm(delta));
  if (!(bar_len >= 1.0F)) {
    return std::nullopt;
  }

  const cv::Point2f along = delta / bar_len;
  const cv::Point2f across(-along.y, along.x);
  const int half = static_cast<int>(std::ceil(std::clamp(0.35F * bar_len, 4.0F, 18.0F)));
  const int extend = static_cast<int>(std::ceil(std::clamp(0.40F * bar_len, 3.0F, 18.0F)));
  const int first = -extend;
  const int last = static_cast<int>(std::ceil(bar_len)) + extend;
  if (band_rect != nullptr) {
    *band_rect = bandBoundingRect(top, bottom, half, first, last, image.size());
  }

  std::vector<ProfileRow> rows;
  rows.reserve(static_cast<std::size_t>(last - first + 1));
  std::vector<float> profile(static_cast<std::size_t>(2 * half + 1));
  std::vector<float> smooth(profile.size());

  for (int s = first; s <= last; ++s) {
    ProfileRow row;
    row.s = static_cast<float>(s);
    bool inside = true;
    for (int k = -half; k <= half && inside; ++k) {
      const cv::Point2f point =
        top + along * static_cast<float>(s) + across * static_cast<float>(k);
      const float value = sampleBilinear(image, point.x, point.y, feature);
      inside = value >= 0.0F;
      profile[static_cast<std::size_t>(k + half)] = value;
    }
    row.inside = inside;
    if (inside) {
      for (std::size_t i = 0; i < profile.size(); ++i) {
        const float left_v = profile[i > 0 ? i - 1 : i];
        const float right_v = profile[i + 1 < profile.size() ? i + 1 : i];
        smooth[i] = 0.25F * left_v + 0.5F * profile[i] + 0.25F * right_v;
      }
      const float low = *std::min_element(smooth.begin(), smooth.end());
      const float high = *std::max_element(smooth.begin(), smooth.end());
      if (high > low) {
        const float level = low + 0.5F * (high - low);
        int seg_left = -1;
        int seg_right = -1;
        int best_gap = std::numeric_limits<int>::max();
        for (int i = 0; i < static_cast<int>(smooth.size());) {
          if (smooth[static_cast<std::size_t>(i)] < level) {
            ++i;
            continue;
          }
          int j = i;
          while (j + 1 < static_cast<int>(smooth.size()) &&
                 smooth[static_cast<std::size_t>(j + 1)] >= level) {
            ++j;
          }
          const int gap =
            (i <= half && half <= j) ? 0 : std::min(std::abs(i - half), std::abs(j - half));
          if (gap < best_gap) {
            best_gap = gap;
            seg_left = i;
            seg_right = j;
          }
          i = j + 1;
        }
        if (seg_left >= 0) {
          double weight = 0.0;
          double moment = 0.0;
          float peak = level;
          for (int i = seg_left; i <= seg_right; ++i) {
            const float val = smooth[static_cast<std::size_t>(i)];
            const double w = static_cast<double>(val - level) + 1e-3;
            weight += w;
            moment += w * static_cast<double>(i - half);
            peak = std::max(peak, val);
          }
          row.center = static_cast<float>(moment / weight);
          row.contrast = peak - low;
          row.halfmax_width = static_cast<float>(seg_right - seg_left + 1);
          row.valid = seg_left > 0 && seg_right + 1 < static_cast<int>(smooth.size());
        }
      }
    }
    rows.push_back(row);
  }

  const float min_contrast =
    std::clamp(static_cast<float>(config.binary_threshold) * 0.25F, 15.0F, 60.0F);
  const auto lit = [&](const ProfileRow& row) {
    return row.valid && row.contrast >= min_contrast;
  };

  int best_begin = -1;
  int best_end = -1;
  int begin = -1;
  int last_lit = -1;
  for (int i = 0; i < static_cast<int>(rows.size()); ++i) {
    if (!lit(rows[static_cast<std::size_t>(i)])) {
      continue;
    }
    if (begin < 0 || i - last_lit > 2) {
      begin = i;
    }
    last_lit = i;
    if (best_begin < 0 || i - begin > best_end - best_begin) {
      best_begin = begin;
      best_end = i;
    }
  }
  if (best_begin < 0 || best_end - best_begin + 1 < 3) {
    return std::nullopt;
  }

  std::vector<float> contrasts;
  contrasts.reserve(static_cast<std::size_t>(best_end - best_begin + 1));
  for (int i = best_begin; i <= best_end; ++i) {
    const auto& row = rows[static_cast<std::size_t>(i)];
    if (lit(row)) {
      contrasts.push_back(row.contrast);
    }
  }
  if (contrasts.size() < 3) {
    return std::nullopt;
  }
  std::nth_element(
    contrasts.begin(), contrasts.begin() + static_cast<std::ptrdiff_t>(contrasts.size() / 2),
    contrasts.end());
  const float reference = contrasts[contrasts.size() / 2];
  const float core_threshold = 0.5F * reference;

  std::vector<cv::Point2d> ridge;
  ridge.reserve(static_cast<std::size_t>(best_end - best_begin + 1));
  for (int i = best_begin; i <= best_end; ++i) {
    const auto& row = rows[static_cast<std::size_t>(i)];
    if (lit(row) && row.contrast >= core_threshold) {
      ridge.emplace_back(row.s, row.center);
    }
  }
  const std::size_t keep_at_least = std::max<std::size_t>(3, (ridge.size() * 6 + 9) / 10);
  constexpr double kMaxResidualPx = 1.0;
  double slope = 0.0;
  double offset = 0.0;
  while (true) {
    if (ridge.size() < keep_at_least) {
      return std::nullopt;
    }
    double sum_s = 0.0;
    double sum_c = 0.0;
    double sum_ss = 0.0;
    double sum_sc = 0.0;
    for (const cv::Point2d& point : ridge) {
      sum_s += point.x;
      sum_c += point.y;
      sum_ss += point.x * point.x;
      sum_sc += point.x * point.y;
    }
    const double n = static_cast<double>(ridge.size());
    const double denominator = n * sum_ss - sum_s * sum_s;
    if (!(std::abs(denominator) > 1e-9)) {
      return std::nullopt;
    }
    slope = (n * sum_sc - sum_s * sum_c) / denominator;
    offset = (sum_c - slope * sum_s) / n;
    double squared = 0.0;
    std::size_t worst = 0;
    double worst_residual = -1.0;
    for (std::size_t i = 0; i < ridge.size(); ++i) {
      const double residual = std::abs(ridge[i].y - (offset + slope * ridge[i].x));
      squared += residual * residual;
      if (residual > worst_residual) {
        worst_residual = residual;
        worst = i;
      }
    }
    if (std::sqrt(squared / n) <= kMaxResidualPx) {
      break;
    }
    ridge.erase(ridge.begin() + static_cast<std::ptrdiff_t>(worst));
  }

  const double off_axis_deg = std::atan(std::abs(slope)) * 180.0 / CV_PI;
  if (!(off_axis_deg <= config.max_angle_error_deg)) {
    return std::nullopt;
  }

  const auto lineAt = [&](double s) { return offset + slope * s; };
  // 沿拟合脊线直接取特征峰值（不按行扣局部最小值，避免亮蓝/红光晕抬高行底后
  // 反向放大端点外弱光晕对比度；也不受侧向白色背景/海报的整行对比度干扰）。
  std::vector<float> axial(rows.size(), -1.0F);
  float base_floor = 255.0F;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    if (!rows[i].inside) {
      continue;
    }
    const float c = static_cast<float>(lineAt(rows[i].s));
    const cv::Point2f center_pt = top + along * rows[i].s;
    std::array<float, 5> samples{};
    bool ok = true;
    for (int d = -2; d <= 2; ++d) {
      const cv::Point2f pt = center_pt + across * (c + static_cast<float>(d));
      const float val = sampleBilinear(image, pt.x, pt.y, feature);
      if (val < 0.0F) {
        ok = false;
        break;
      }
      samples[static_cast<std::size_t>(d + 2)] = val;
    }
    if (!ok) {
      rows[i].inside = false;
      continue;
    }
    float peak = 0.0F;
    for (int k = 1; k <= 3; ++k) {
      const float sm = 0.25F * samples[static_cast<std::size_t>(k - 1)] +
                       0.50F * samples[static_cast<std::size_t>(k)] +
                       0.25F * samples[static_cast<std::size_t>(k + 1)];
      peak = std::max(peak, sm);
    }
    axial[i] = peak;
    base_floor = std::min(base_floor, peak);
  }

  std::vector<float> axial_core;
  axial_core.reserve(static_cast<std::size_t>(best_end - best_begin + 1));
  for (int i = best_begin; i <= best_end; ++i) {
    const float val = axial[static_cast<std::size_t>(i)];
    if (val >= 0.0F) {
      axial_core.push_back(val);
    }
  }
  if (axial_core.size() < 3) {
    return std::nullopt;
  }
  std::nth_element(
    axial_core.begin(),
    axial_core.begin() + static_cast<std::ptrdiff_t>(axial_core.size() / 2),
    axial_core.end());
  const float axial_ref = axial_core[axial_core.size() / 2];
  if (axial_ref - base_floor < min_contrast) {
    return std::nullopt;
  }
  const float end_threshold = base_floor + 0.50F * (axial_ref - base_floor);

  int seed_idx = (best_begin + best_end) / 2;
  if (axial[static_cast<std::size_t>(seed_idx)] < end_threshold) {
    int best_i = -1;
    float best_v = -1.0F;
    for (int i = best_begin; i <= best_end; ++i) {
      const float val = axial[static_cast<std::size_t>(i)];
      if (val > best_v) {
        best_v = val;
        best_i = i;
      }
    }
    if (best_i < 0 || best_v < end_threshold) {
      return std::nullopt;
    }
    seed_idx = best_i;
  }

  int top_idx = seed_idx;
  int bottom_idx = seed_idx;
  while (top_idx > 0 && axial[static_cast<std::size_t>(top_idx - 1)] >= end_threshold) {
    --top_idx;
  }
  while (bottom_idx + 1 < static_cast<int>(rows.size()) &&
         axial[static_cast<std::size_t>(bottom_idx + 1)] >= end_threshold) {
    ++bottom_idx;
  }

  if (top_idx == 0 || bottom_idx + 1 == static_cast<int>(rows.size()) || bottom_idx - top_idx < 2) {
    return std::nullopt;
  }
  const auto& above = rows[static_cast<std::size_t>(top_idx - 1)];
  const auto& below = rows[static_cast<std::size_t>(bottom_idx + 1)];
  if (!above.inside || !below.inside) {
    return std::nullopt;
  }

  const auto crossing = [&](int inside_idx, int outside_idx) {
    const float in_val = axial[static_cast<std::size_t>(inside_idx)];
    const float out_val = axial[static_cast<std::size_t>(outside_idx)];
    const float span = in_val - out_val;
    const float fraction =
      span > 1e-3F ? std::clamp((in_val - end_threshold) / span, 0.0F, 1.0F) : 0.0F;
    const float s_in = rows[static_cast<std::size_t>(inside_idx)].s;
    const float s_out = rows[static_cast<std::size_t>(outside_idx)].s;
    return static_cast<double>(s_in + (s_out - s_in) * fraction);
  };

  const double s_top = crossing(top_idx, top_idx - 1);
  const double s_bottom = crossing(bottom_idx, bottom_idx + 1);
  if (!(s_top < s_bottom)) {
    return std::nullopt;
  }

  const auto pointAt = [&](double s) {
    return top + along * static_cast<float>(s) + across * static_cast<float>(lineAt(s));
  };

  // 严格保留 s_top < s_bottom 对应的网络角点身份，不按图像 y 交换。
  const cv::Point2f refined_top = pointAt(s_top);
  const cv::Point2f refined_bottom = pointAt(s_bottom);
  const float refined_len = distance(refined_top, refined_bottom);
  if (!(refined_len >= config.min_lightbar_length_px &&
        refined_len >= 0.45F * bar_len &&
        refined_len <= 1.85F * bar_len)) {
    return std::nullopt;
  }

  const double tolerance = std::max(1.5, 3.0 * kMaxResidualPx);
  std::vector<float> widths;
  widths.reserve(static_cast<std::size_t>(bottom_idx - top_idx + 1));
  for (int i = top_idx; i <= bottom_idx; ++i) {
    const auto& row = rows[static_cast<std::size_t>(i)];
    if (row.valid && std::abs(row.center - lineAt(row.s)) <= tolerance) {
      widths.push_back(row.halfmax_width);
    }
  }
  if (widths.empty()) {
    return std::nullopt;
  }
  std::nth_element(
    widths.begin(), widths.begin() + static_cast<std::ptrdiff_t>(widths.size() / 2), widths.end());
  const float median_width = std::max(1.0F, widths[widths.size() / 2]);
  const float ratio = refined_len / median_width;
  if (!(ratio >= config.min_lightbar_ratio && ratio <= config.max_lightbar_ratio)) {
    return std::nullopt;
  }

  RefinedBar result;
  result.top = refined_top;
  result.bottom = refined_bottom;
  result.center = (refined_top + refined_bottom) * 0.5F;
  result.length = refined_len;
  result.endpoint_distance = distance(top, refined_top) + distance(bottom, refined_bottom);
  return result;
}

}  // namespace

ArmorRefiner::ArmorRefiner(ArmorRefinerConfig config) : config_(std::move(config))
{
}

bool ArmorRefiner::detect(Armor& armor, const cv::Mat& bgr_img) const
{
  if (!config_.enable || bgr_img.empty() || bgr_img.type() != CV_8UC3) {
    return false;
  }
  return detectOne(armor, bgr_img, nullptr);
}

bool ArmorRefiner::detectOne(Armor& armor, const cv::Mat& bgr_img, RefineRecord* record) const
{
  if (bgr_img.cols < 2 || bgr_img.rows < 2) {
    return false;
  }
  // TL、TR、BR、BL 表示网络角点身份；大倾角时不一定是图像的上下左右。
  const std::array<cv::Point2f, 4> input_corners = armor.corners;
  if (!finiteCorners(input_corners)) {
    return false;
  }
  const int input_winding = quadWinding(input_corners);
  if (input_winding == 0) {
    return false;
  }

  const cv::Point2f tl = input_corners[0];
  const cv::Point2f tr = input_corners[1];
  const cv::Point2f br = input_corners[2];
  const cv::Point2f bl = input_corners[3];
  const float left_length = distance(tl, bl);
  const float right_length = distance(tr, br);
  if (!(left_length >= 1.0F && right_length >= 1.0F)) {
    if (record != nullptr) {
      record->size_skipped = true;
    }
    return false;
  }

  if (record != nullptr) {
    record->lightbar_length = 0.5F * (left_length + right_length);
    const cv::Point2f left_center = (tl + bl) * 0.5F;
    const cv::Point2f right_center = (tr + br) * 0.5F;
    record->aspect_ratio = record->lightbar_length > 0.0F
                               ? distance(left_center, right_center) / record->lightbar_length
                               : 0.0F;
  }

  const ColorFeature feature = featureForColor(armor.color);
  cv::Rect left_band;
  cv::Rect right_band;
  const auto left_bar = refineLightbar(bgr_img, tl, bl, feature, config_, &left_band);
  const auto right_bar = refineLightbar(bgr_img, tr, br, feature, config_, &right_band);

  if (record != nullptr) {
    record->roi = left_band | right_band;
    record->left_found = left_bar.has_value();
    record->right_found = right_bar.has_value();
  }

  if (!left_bar || !right_bar) {
    if (record != nullptr) {
      record->size_skipped = record->lightbar_length < config_.min_lightbar_length_px;
    }
    return false;
  }

  // 防止左右搜索带吸附到同一根灯条上。
  if (distance(left_bar->center, right_bar->center) <
      0.35F * std::max(left_bar->length, right_bar->length)) {
    if (record != nullptr) {
      record->merged_blob = true;
    }
    return false;
  }

  const std::array<cv::Point2f, 4> refined_corners{
    left_bar->top, right_bar->top, right_bar->bottom, left_bar->bottom};
  if (!finiteCorners(refined_corners) || quadWinding(refined_corners) != input_winding) {
    return false;
  }

  const float total_shift = left_bar->endpoint_distance + right_bar->endpoint_distance;
  float max_single_shift = 0.0F;
  for (std::size_t index = 0; index < refined_corners.size(); ++index) {
    max_single_shift = std::max(max_single_shift, distance(refined_corners[index], input_corners[index]));
  }

  // 尺度感知偏移门：近距离大装甲板允许按灯长比例放宽总偏移，同时限制单角点最大跳变。
  const float max_total_allowed =
    std::max(config_.max_endpoint_distance_px, 0.40F * (left_length + right_length));
  const float max_single_allowed =
    std::max(0.5F * config_.max_endpoint_distance_px, 0.25F * std::max(left_length, right_length));
  if (!(total_shift < max_total_allowed && max_single_shift < max_single_allowed)) {
    if (record != nullptr) {
      record->shift_rejected = true;
      record->corner_shift = total_shift;
    }
    return false;
  }

  // 只在全部条件满足后一次性写回，保证 false 时 Armor 完整保持原样。
  armor.corners = refined_corners;
  armor.center = (refined_corners[0] + refined_corners[1] +
                  refined_corners[2] + refined_corners[3]) * 0.25F;

  if (record != nullptr) {
    record->corner_shift = max_single_shift;
  }
  return true;
}

RefineStats ArmorRefiner::refine(const cv::Mat& image, std::vector<Armor>& armors,
                                 std::vector<RefineRecord>* records) const
{
  RefineStats stats;
  if (records != nullptr) {
    records->clear();
    records->reserve(armors.size());
  }
  if (!config_.enable || image.empty() || image.type() != CV_8UC3) {
    return stats;
  }

  for (Armor& armor : armors) {
    RefineRecord record;
    record.network_corners = armor.corners;
    RefineRecord* record_ptr = records != nullptr ? &record : nullptr;

    if (detectOne(armor, image, record_ptr)) {
      ++stats.refined;
      record.verdict = RefineVerdict::Refined;
    } else {
      ++stats.network_kept;
      record.verdict = RefineVerdict::NetworkKept;
    }

    if (records != nullptr) {
      record.corners = armor.corners;
      records->push_back(record);
    }
  }

  return stats;
}

}  // namespace L2Perception
