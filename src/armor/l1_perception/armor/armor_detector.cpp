#include "l1_perception/armor/armor_detector.hpp"

#include "l5_telemetry/logger.hpp"

#include <algorithm>
#include <chrono>
#include <exception>
#include <limits>
#include <stdexcept>
#include <utility>

namespace L2Perception
{

ArmorDetector::ArmorDetector(
  std::unique_ptr<IInferenceBackend> armor_backend, ArmorDetectorConfig config)
  : armor_backend_(std::move(armor_backend))
  , decoder_(std::move(config.decoder))
  , finder_config_(std::move(config.finder))
  , preprocess_config_(std::move(config.preprocess))
{
  if (armor_backend_ == nullptr || !armor_backend_->ready()) {
    throw std::invalid_argument("ArmorDetector: armor model backend is not loaded");
  }
  decoder_.validate(probeOutputSpecs(*armor_backend_));
}

bool ArmorDetector::ready() const noexcept
{
  // armor_backend_ 为空是“默认构造、尚未配置模型”，不是推理出错。
  return armor_backend_ != nullptr && armor_backend_->ready();
}

std::vector<Armor> ArmorDetector::detect(const cv::Mat& image) const
{
  return detectFrame(image).armors;
}

double ArmorDetector::net_aspect_ratio() const noexcept
{
  if (!armor_backend_) {
    return 1.0;
  }
  // 输入契约是 uint8 NHWC：{N, H, W, C}。
  const auto& shape = armor_backend_->inputSpec().shape;
  if (shape.size() < 3 || shape[1] == 0) {
    return 1.0;
  }
  return static_cast<double>(shape[2]) / static_cast<double>(shape[1]);
}

std::vector<Light> ArmorDetector::findSideLights(
  const cv::Mat& image, const std::vector<LightHint>& hints, ArmorColor color) const
{
  std::vector<Light> lights = searchLights(image, hints, finder_config_, color);

  // 丢掉判不出颜色的灯条；指定了颜色就只留该颜色。判不出颜色的多是数字笔画
  // 和光晕，留着会被 L3 当成灯条去关联。
  std::erase_if(lights, [color](const Light& light) {
    return light.color == ArmorColor::Unknown ||
           (color != ArmorColor::Unknown && light.color != color);
  });

  for (std::size_t index = 0; index < lights.size(); ++index) {
    lights[index].id = index;
  }
  return lights;
}

ArmorFrame ArmorDetector::detectFrame(
  const cv::Mat& image, const std::optional<cv::Rect>& net_roi, ArmorColor color,
  const std::vector<LightHint>& hints, const std::function<void()>& on_gpu_running) const
{
  last_lights_.clear();
  last_timing_ = {};
  if (!ready() || image.empty() || image.type() != CV_8UC3) {
    return {};
  }

  // 逐段计时。用 steady_clock 与全工程一致；开销是每帧十来次 now()，可忽略。
  auto mark = std::chrono::steady_clock::now();
  const auto lap = [&mark]() {
    const auto now = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(now - mark).count();
    mark = now;
    return ms;
  };

  try {
    // 网络只跑在 net_roi 上：远距小目标裁剪后再 resize 到网络输入，相当于
    // 局部放大，保留灯条边缘与数字结构。缺省或与整图相同时是恒等操作。
    const cv::Rect image_rect(0, 0, image.cols, image.rows);
    const cv::Rect focus = net_roi ? (*net_roi & image_rect) : image_rect;
    const bool cropped = focus.area() > 0 && focus != image_rect;
    const cv::Mat network_input = cropped ? image(focus) : image;

    ImagePreprocessor::runInto(
      network_input, armor_backend_->inputSpec(), preprocess_buffer_,
      preprocess_config_, armor_backend_->mutableInputBuffer());
    const auto& preprocessed = preprocess_buffer_;
    last_timing_.preprocess = lap();

    // 侧边灯条剖面搜索只读原图与预测 hints，不依赖网络输出；与 GPU 异步推理
    // 并行执行可把整段 side_light CPU 耗时隐藏进 GPU 推理窗口。
    std::vector<Light> overlapped_lights;
    bool overlapped_side_lights = false;
    InferenceResult armor_result;
    if (!hints.empty() || on_gpu_running) {
      armor_result = armor_backend_->inferWithOverlap(preprocessed.input, [&] {
        if (on_gpu_running) {
          on_gpu_running();
        }
        if (!hints.empty()) {
          try {
            overlapped_lights = findSideLights(image, hints, color);
          } catch (const std::exception& error) {
            L6Telemetry::logError("side light search failed", error.what());
            overlapped_lights.clear();
          }
          overlapped_side_lights = true;
        }
      });
    } else {
      armor_result = armor_backend_->infer(preprocessed.input);
    }
    last_timing_.infer = lap();
    ArmorFrame frame;
    frame.armors = decoder_.decode(armor_result, preprocessed.transform);
    last_timing_.decode = lap();

    // 解码出的角点在裁剪图里，补偏移回原图，下游都在原图坐标系。
    if (cropped) {
      const cv::Point2f offset(static_cast<float>(focus.x), static_cast<float>(focus.y));
      for (Armor& armor : frame.armors) {
        for (cv::Point2f& corner : armor.corners) {
          corner += offset;
        }
        armor.center += offset;
      }
    }

    frame.inference_valid = true;
    if (overlapped_side_lights) {
      applySideLightCandidates(frame, std::move(overlapped_lights));
    } else {
      completeSideLights(image, frame, hints, color);
    }
    return frame;
  } catch (const std::exception& error) {
    // 一帧坏图或一次推理失败不该中断主循环，记日志后当这帧没检出。
    L6Telemetry::logError("armor inference failed", error.what());
    last_lights_.clear();
    last_timing_ = {};
    return {};
  }
}

std::vector<Light> ArmorDetector::searchSideLightCandidates(
  const cv::Mat& image, const std::vector<LightHint>& hints, ArmorColor color) const
{
  if (hints.empty() || image.empty()) {
    return {};
  }
  try {
    return findSideLights(image, hints, color);
  } catch (const std::exception& error) {
    L6Telemetry::logError("side light search failed", error.what());
    return {};
  }
}

void ArmorDetector::applySideLightCandidates(
  ArmorFrame& frame, std::vector<Light> candidates) const
{
  last_lights_.clear();
  frame.lights.clear();
  last_timing_.side_light = 0.0;
  if (!frame.inference_valid || candidates.empty()) {
    return;
  }
  const auto started = std::chrono::steady_clock::now();
  last_lights_ = std::move(candidates);
  // 已检出装甲板自己的灯条已经作为板的角点进了观测，不能再以侧边灯条的
  // 身份进一次；不管是不是正在跟踪的那辆车，都不是“侧边”灯条。
  for (const Light& light : last_lights_) {
    const bool owned = std::any_of(
      frame.armors.begin(), frame.armors.end(), [&](const Armor& armor) {
        return insideArmor(light, armor, finder_config_.armor_margin);
      });
    if (!owned) {
      frame.lights.push_back(light);
    }
  }
  last_timing_.side_light = std::chrono::duration<double, std::milli>(
    std::chrono::steady_clock::now() - started).count();
}

void ArmorDetector::completeSideLights(
  const cv::Mat& image, ArmorFrame& frame,
  const std::vector<LightHint>& hints, ArmorColor color) const
{
  last_lights_.clear();
  frame.lights.clear();
  last_timing_.side_light = 0.0;
  if (!frame.inference_valid || hints.empty() || image.empty()) {
    return;
  }
  const auto started = std::chrono::steady_clock::now();
  try {
    last_lights_ = findSideLights(image, hints, color);
    for (const Light& light : last_lights_) {
      const bool owned = std::any_of(
        frame.armors.begin(), frame.armors.end(), [&](const Armor& armor) {
          return insideArmor(light, armor, finder_config_.armor_margin);
        });
      if (!owned) {
        frame.lights.push_back(light);
      }
    }
  } catch (const std::exception& error) {
    L6Telemetry::logError("side light search failed", error.what());
    last_lights_.clear();
    frame.lights.clear();
  }
  last_timing_.side_light = std::chrono::duration<double, std::milli>(
    std::chrono::steady_clock::now() - started).count();
}

bool insideArmor(const Light& light, const Armor& armor, float margin_by_length)
{
  float min_x = std::numeric_limits<float>::max();
  float min_y = std::numeric_limits<float>::max();
  float max_x = std::numeric_limits<float>::lowest();
  float max_y = std::numeric_limits<float>::lowest();
  for (const cv::Point2f& corner : armor.corners) {
    min_x = std::min(min_x, corner.x);
    min_y = std::min(min_y, corner.y);
    max_x = std::max(max_x, corner.x);
    max_y = std::max(max_y, corner.y);
  }
  const float margin = margin_by_length * static_cast<float>(light.length);
  return light.center.x >= min_x - margin && light.center.x <= max_x + margin &&
         light.center.y >= min_y - margin && light.center.y <= max_y + margin;
}

}  // namespace L2Perception
