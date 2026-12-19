#pragma once

#include "l2_estimation/armor/types.hpp"
#include "l2_estimation/armor/vehicle_model.hpp"
#include "l5_telemetry/projection.hpp"

#include <ceres/jet.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <opencv2/core.hpp>

#include <array>
#include <vector>

/**
 * @file
 * @brief 灯条端点观测与深度差观测
 *
 * 灯条端点观测：一根灯条上下两个端点的像素坐标 [u_top, v_top, u_bottom, v_bottom]，
 * 与 rmcs_auto_aim_v2 的做法相同。观测函数是「整车状态 → 灯条两端点的三维坐标
 * → 带畸变投影到像素」，滤波器拿它和检测到的端点直接相减。
 *
 * 观测停在像素而不是先做 PnP 再滤波：PnP 的误差各向异性且强相关（深度与 yaw
 * 量级差一两个数量级），配不出对角 R。端点是检测器的直接输出，误差结构在
 * 灯条自身的坐标系里写得干净，见 lightCov。
 *
 * 不再先折成 [角度, 中心, 长度] 再观测：UVL 是同两个端点的可逆映射，信息一
 * 样多，差别只在同一块对角 R 在两种参数化下代表的端点噪声不同——UVL 的对角
 * R 等价于端点之间带相关。换句话说换参数化换不来信息，只换来角度的 ±π 缠绕，
 * 以及中心用图像系、角度与长度用灯条系的混基。直接观测端点，残差就是普通减法。
 */
namespace L3Estimation {

/**
 * @brief 端点观测向量的下标
 */
namespace endpoint
{
enum { TOP_U, TOP_V, BOTTOM_U, BOTTOM_V, kMeasureSize };
}

/// 端点观测的维数
constexpr int kLightMeasureSize = endpoint::kMeasureSize;

/// 端点观测向量 [u_top, v_top, u_bottom, v_bottom]
using LightVector = Eigen::Matrix<double, kLightMeasureSize, 1>;

/// 端点观测协方差
using LightCov = Eigen::Matrix<double, kLightMeasureSize, kLightMeasureSize>;

/**
 * @brief 一根灯条上下两端点在装甲板系里的坐标
 *
 * 板宽按 name 取大板或小板，左灯条在 +y 侧、右灯条在 -y 侧。
 * 板系约定 x = 板面法向、y = 左、z = 上，与 PnpSolver 的物点同源。
 *
 * @param name 车辆类别，决定板宽
 * @param is_left true 为左灯条
 * @param config 装甲板几何尺寸
 * @return 两个物点，顺序是先上后下，meter
 */
inline std::array<cv::Point3f, 2> lightPoints3DArray(
  ArmorName name, bool is_left, const ArmorConfig & config) noexcept
{
  const auto type = armorTypeOf(name);
  const double width =
    (type == ArmorType::Big) ? config.big_width : config.small_width;
  const float half_width = static_cast<float>(width / 2.0);
  const float half_height = static_cast<float>(config.height / 2.0);
  const float y = is_left ? half_width : -half_width;
  return {{{0.0F, y, half_height}, {0.0F, y, -half_height}}};
}

inline std::vector<cv::Point3f> lightPoints3D(
  ArmorName name, bool is_left, const ArmorConfig & config)
{
  const auto points = lightPoints3DArray(name, is_left, config);
  return {points[0], points[1]};
}

/**
 * @brief 一次端点观测的上下文
 *
 * 哪辆车的第几块板、左灯还是右灯、板的几何尺寸，以及那一帧的相机位姿和内参。
 * 观测函数里除状态外的量全在这里。
 *
 * camera_in_world 必须按图像曝光时刻取，不是"当前"位姿：图像与 IMU 的时间
 * 对齐就发生在取这个量的时候。
 */
struct LightContext
{
  /// 物理装甲板数量
  int armor_num{4};

  /// 物理板编号
  int id{0};

  /// 是否左灯条
  bool is_left{true};

  /// 车辆类别
  ArmorName name{ArmorName::Unknown};

  /// 装甲板几何尺寸
  ArmorConfig armor_config{};

  /// 相机光学系（x 右 / y 下 / z 前）在世界系下的位姿。
  Eigen::Isometry3d camera_in_world{Eigen::Isometry3d::Identity()};

  /// 相机内参
  cv::Mat camera_matrix;

  /// 畸变系数
  cv::Mat distortion_coefficients;
};

/**
 * @brief 灯条端点观测函数 h(x)
 */
struct LightMeasure
{
  /// 像素点
  template <typename T>
  using ImagePoint = Eigen::Matrix<T, 2, 1>;

  /// 观测上下文
  LightContext ctx;

  LightMeasure() = default;

  explicit LightMeasure(LightContext context)
  : ctx(std::move(context))
  {
    cacheContext();
  }

  /**
   * @brief 状态 → 该灯条两端点的像素坐标
   *
   * 整车状态经 armorPose 得到板在世界系的位姿 → 用预计算好的 world_to_camera 转到
   * 相机系 → 带畸变投影。消除每轮高斯牛顿内的堆分配、矩阵求逆与 cv::Mat 访问，
   * 浮点运算顺序与 L6Telemetry::projectPoints 完全一致。
   *
   * @tparam T 标量类型，同时吃 double 和 ceres::Jet
   * @param x 整车状态，长度 kStateSize
   * @return 上、下两个端点的像素坐标
   */
  template <typename T>
  std::array<ImagePoint<T>, 2> projectPointsOf(const T * x) const
  {
    if (!cached_) {
      if (ctx.camera_matrix.empty() || ctx.camera_matrix.rows != 3 || ctx.camera_matrix.cols != 3) {
        throw std::runtime_error("projectPoints: 相机内参矩阵无效");
      }
      if (ctx.distortion_coefficients.empty()) {
        throw std::runtime_error("projectPoints: 畸变系数为空");
      }
      const auto pose_in_world =
        VehicleModel::armorPose<T>(x, ctx.id, ctx.armor_num, ctx.name);
      Eigen::Transform<T, 3, Eigen::Isometry> camera_in_world_jet;
      camera_in_world_jet.matrix() = ctx.camera_in_world.matrix().template cast<T>();
      const auto pose_in_camera = camera_in_world_jet.inverse() * pose_in_world;
      const std::vector<cv::Point3f> object_points =
        lightPoints3D(ctx.name, ctx.is_left, ctx.armor_config);
      std::vector<ImagePoint<T>> image_points;
      L6Telemetry::projectPoints<T>(
        object_points, pose_in_camera, ctx.camera_matrix, ctx.distortion_coefficients,
        image_points);
      return {image_points[0], image_points[1]};
    }

    const auto pose_in_world =
      VehicleModel::armorPose<T>(x, ctx.id, ctx.armor_num, ctx.name);

    Eigen::Transform<T, 3, Eigen::Isometry> world_to_camera_t;
    world_to_camera_t.matrix() = world_to_camera_.matrix().template cast<T>();
    const auto pose_in_camera = world_to_camera_t * pose_in_world;

    const Eigen::Matrix<T, 3, 3> & rotation = pose_in_camera.linear();
    const Eigen::Matrix<T, 3, 1> & translation = pose_in_camera.translation();

    const T fx = T(fx_);
    const T fy = T(fy_);
    const T cx = T(cx_);
    const T cy = T(cy_);
    const T k1 = T(k1_);
    const T k2 = T(k2_);
    const T p1 = T(p1_);
    const T p2 = T(p2_);
    const T k3 = T(k3_);

    std::array<ImagePoint<T>, 2> out;
    for (std::size_t i = 0; i < 2; ++i) {
      const auto & point = object_points_[i];
      const Eigen::Matrix<T, 3, 1> in_object(T(point.x), T(point.y), T(point.z));
      const Eigen::Matrix<T, 3, 1> in_camera = rotation * in_object + translation;

      const T normalized_x = in_camera(0) / in_camera(2);
      const T normalized_y = in_camera(1) / in_camera(2);

      const T r2 = normalized_x * normalized_x + normalized_y * normalized_y;
      const T r4 = r2 * r2;
      const T r6 = r4 * r2;

      const T radial = T(1.0) + k1 * r2 + k2 * r4 + k3 * r6;
      const T distorted_x = normalized_x * radial + T(2.0) * p1 * normalized_x * normalized_y +
                            p2 * (r2 + T(2.0) * normalized_x * normalized_x);
      const T distorted_y = normalized_y * radial +
                            p1 * (r2 + T(2.0) * normalized_y * normalized_y) +
                            T(2.0) * p2 * normalized_x * normalized_y;

      out[i] = ImagePoint<T>(fx * distorted_x + cx, fy * distorted_y + cy);
    }
    return out;
  }

  /**
   * @brief 观测函数，供滤波器调用
   * @tparam T 标量类型
   * @param x 整车状态，长度 kStateSize
   * @param z 输出的观测向量，长度 kLightMeasureSize
   */
  template <typename T>
  void operator()(const T * x, T * z) const
  {
    const auto points = projectPointsOf<T>(x);
    z[endpoint::TOP_U] = points[0].x();
    z[endpoint::TOP_V] = points[0].y();
    z[endpoint::BOTTOM_U] = points[1].x();
    z[endpoint::BOTTOM_V] = points[1].y();
  }

  /**
   * @brief 同一条投影链路，但直接返回两个像素点，给关联和叠加显示用
   * @param x 整车状态
   * @return (上端点, 下端点)
   */
  std::pair<cv::Point2f, cv::Point2f> projectedPoints(const Eigen::VectorXd & x) const
  {
    const auto points = projectPointsOf<double>(x.data());
    return {
      cv::Point2f(static_cast<float>(points[0].x()), static_cast<float>(points[0].y())),
      cv::Point2f(static_cast<float>(points[1].x()), static_cast<float>(points[1].y()))};
  }

  /**
   * @brief 观测残差 z - z_pred
   *
   * 四维都是像素坐标，没有缠绕，普通减法即可。
   *
   * @tparam T 标量类型
   * @param z_pred 预测观测
   * @param z 实际观测
   * @return z - z_pred
   */
  template <typename T>
  static Eigen::Matrix<T, kLightMeasureSize, 1> residual(
    const Eigen::Matrix<T, kLightMeasureSize, 1> & z_pred,
    const Eigen::Matrix<T, kLightMeasureSize, 1> & z)
  {
    return z - z_pred;
  }

private:
  void cacheContext()
  {
    if (ctx.camera_matrix.empty() || ctx.camera_matrix.rows != 3 || ctx.camera_matrix.cols != 3 ||
        ctx.distortion_coefficients.empty()) {
      cached_ = false;
      return;
    }
    world_to_camera_ = ctx.camera_in_world.inverse();
    object_points_ = lightPoints3DArray(ctx.name, ctx.is_left, ctx.armor_config);
    fx_ = ctx.camera_matrix.at<double>(0, 0);
    fy_ = ctx.camera_matrix.at<double>(1, 1);
    cx_ = ctx.camera_matrix.at<double>(0, 2);
    cy_ = ctx.camera_matrix.at<double>(1, 2);
    const auto coefficient = [&](int i) -> double {
      return ctx.distortion_coefficients.rows == 1
        ? ctx.distortion_coefficients.at<double>(0, i)
        : ctx.distortion_coefficients.at<double>(i, 0);
    };
    const int count = ctx.distortion_coefficients.rows * ctx.distortion_coefficients.cols;
    k1_ = count > 0 ? coefficient(0) : 0.0;
    k2_ = count > 1 ? coefficient(1) : 0.0;
    p1_ = count > 2 ? coefficient(2) : 0.0;
    p2_ = count > 3 ? coefficient(3) : 0.0;
    k3_ = count > 4 ? coefficient(4) : 0.0;
    cached_ = true;
  }

  Eigen::Isometry3d world_to_camera_{Eigen::Isometry3d::Identity()};
  std::array<cv::Point3f, 2> object_points_{};
  double fx_{0.0}, fy_{0.0}, cx_{0.0}, cy_{0.0};
  double k1_{0.0}, k2_{0.0}, p1_{0.0}, p2_{0.0}, k3_{0.0};
  bool cached_{false};
};

/**
 * @brief 把检测到的两个像素端点排成观测向量
 *
 * 排布与 LightMeasure 的输出一致。
 *
 * @param top 上端点
 * @param bottom 下端点
 * @return [u_top, v_top, u_bottom, v_bottom]
 */
inline LightVector toLight(const cv::Point2f & top, const cv::Point2f & bottom)
{
  LightVector z;
  z << top.x, top.y, bottom.x, bottom.y;
  return z;
}

/**
 * @brief 由上指向下的灯条单位方向
 * @param top 上端点
 * @param bottom 下端点
 * @return 单位方向；两端点重合时方向无定义，返回 (0, 1)，调用方此时应当把两个
 *         方向的 sigma 取成一样，方向就不再起作用
 */
inline Eigen::Vector2d lightDirection(const cv::Point2f & top, const cv::Point2f & bottom)
{
  const Eigen::Vector2d delta(bottom.x - top.x, bottom.y - top.y);
  const double length = delta.norm();
  return length > 1e-6 ? Eigen::Vector2d(delta / length) : Eigen::Vector2d(0.0, 1.0);
}

/**
 * @brief 一根灯条的 4×4 观测协方差
 *
 * 两个端点的定位误差按互相独立处理，所以是两个 2×2 块、块间为零。每块在灯条
 * 自身坐标系里是对角的——沿灯条 sigma_along、垂直灯条 sigma_perp——再旋到
 * 图像系：
 *   Σ = σ∥²·e·eᵀ + σ⊥²·(I − e·eᵀ)，e 为灯条方向。
 * 两个 sigma 相等时退化为各向同性，e 不再起作用。
 *
 * 块间为零是实测之后的选择，不是偷懒——上下端点的误差物理上确实相关（细亮斑
 * 横向整体平移），但把这个相关写进 R 在 pred_px 上不划算，数据见
 * docs/replay_ab_log.md 的端点观测噪声一节。别再重新推导一遍，那条链子很容易长出来。
 *
 * @param top 检测到的上端点
 * @param bottom 检测到的下端点
 * @param sigma_along 沿灯条方向的端点噪声，px
 * @param sigma_perp 垂直灯条方向的端点噪声，px
 * @return 4×4 协方差，px²
 */
inline LightCov lightCov(
  const cv::Point2f & top, const cv::Point2f & bottom, double sigma_along,
  double sigma_perp)
{
  const Eigen::Vector2d e = lightDirection(top, bottom);
  const Eigen::Matrix2d along = e * e.transpose();
  const Eigen::Matrix2d block =
    sigma_along * sigma_along * along +
    sigma_perp * sigma_perp * (Eigen::Matrix2d::Identity() - along);

  LightCov cov = LightCov::Zero();
  cov.block<2, 2>(endpoint::TOP_U, endpoint::TOP_U) = block;
  cov.block<2, 2>(endpoint::BOTTOM_U, endpoint::BOTTOM_U) = block;
  return cov;
}

/// 深度差观测的维数。左右灯条中心在相机 z 轴上的深度差，配出完整一块板时才有。
/// 只取 PnP 里对斜视姿态最有辨识度的这一维，抖动大的绝对深度和完整姿态不进
/// 滤波器。
constexpr int kDepthDiffMeasureSize = 1;

/// 深度差观测向量
using DepthDiffVector = Eigen::Matrix<double, kDepthDiffMeasureSize, 1>;

/**
 * @brief 深度差观测函数 h(x)
 *
 * 观测函数同样从整车状态出发，只是投影换成取两个灯条中心的相机系 z 之差。
 */
struct DepthDiffMeasure
{
  /// 观测上下文，is_left 不使用
  LightContext ctx;

  DepthDiffMeasure() = default;

  explicit DepthDiffMeasure(LightContext context)
  : ctx(std::move(context))
  , world_to_camera_(ctx.camera_in_world.inverse())
  , left_points_(lightPoints3DArray(ctx.name, true, ctx.armor_config))
  , right_points_(lightPoints3DArray(ctx.name, false, ctx.armor_config))
  , cached_(true)
  {
  }

  /**
   * @brief 观测函数，供滤波器调用
   * @tparam T 标量类型，同时吃 double 和 ceres::Jet
   * @param x 整车状态，长度 kStateSize
   * @param z 输出的深度差（左 − 右），meter
   */
  template <typename T>
  void operator()(const T * x, T * z) const
  {
    const auto armor_in_world =
      VehicleModel::armorPose<T>(x, ctx.id, ctx.armor_num, ctx.name);

    Eigen::Transform<T, 3, Eigen::Isometry> world_to_camera_t;
    if (cached_) {
      world_to_camera_t.matrix() = world_to_camera_.matrix().template cast<T>();
    } else {
      Eigen::Transform<T, 3, Eigen::Isometry> camera_in_world_jet;
      camera_in_world_jet.matrix() = ctx.camera_in_world.matrix().template cast<T>();
      world_to_camera_t = camera_in_world_jet.inverse();
    }
    const auto armor_in_camera = world_to_camera_t * armor_in_world;

    const auto centerInCamera = [&](const std::array<cv::Point3f, 2> & points) {
      Eigen::Matrix<T, 3, 1> center = Eigen::Matrix<T, 3, 1>::Zero();
      for (const cv::Point3f & point : points) {
        center += armor_in_camera * Eigen::Matrix<T, 3, 1>(
          T(point.x), T(point.y), T(point.z));
      }
      return (center / T(static_cast<double>(points.size()))).eval();
    };
    const auto left_points =
      cached_ ? left_points_ : lightPoints3DArray(ctx.name, true, ctx.armor_config);
    const auto right_points =
      cached_ ? right_points_ : lightPoints3DArray(ctx.name, false, ctx.armor_config);
    // 左右灯条中心在相机系下的深度差。
    z[0] = centerInCamera(left_points).z() - centerInCamera(right_points).z();
  }

  /**
   * @brief 观测残差 z - z_pred
   * @tparam T 标量类型
   * @param z_pred 预测观测
   * @param z 实际观测
   * @return z - z_pred
   */
  template <typename T>
  static Eigen::Matrix<T, kDepthDiffMeasureSize, 1> residual(
    const Eigen::Matrix<T, kDepthDiffMeasureSize, 1>& z_pred,
    const Eigen::Matrix<T, kDepthDiffMeasureSize, 1>& z)
  {
    return z - z_pred;
  }

private:
  Eigen::Isometry3d world_to_camera_{Eigen::Isometry3d::Identity()};
  std::array<cv::Point3f, 2> left_points_{};
  std::array<cv::Point3f, 2> right_points_{};
  bool cached_{false};
};

}  // namespace L3Estimation
