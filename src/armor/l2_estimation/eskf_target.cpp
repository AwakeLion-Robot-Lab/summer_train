#include "l2_estimation/armor/eskf_target.hpp"

#include "l5_telemetry/logger.hpp"
#include "l5_telemetry/math.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>

namespace L3Estimation {

namespace VM = VehicleModel;

namespace {

constexpr double kMaxManeuverGap = 0.05;       // s
constexpr double kCorrectionMemory = 0.12;     // s
constexpr double kSpeedCorrectionLimit = 0.08; // m/s
constexpr double kBrakingThreshold = 0.16;     // m/s
constexpr double kMaxLateralAcceleration = 4.0; // m/s²

Eigen::Vector2d lateralDirection(const EskfTarget::State & x)
{
  const Eigen::Vector2d tangent{-x[VM::idx::CY], x[VM::idx::CX]};
  return tangent.normalized();
}

bool validVehicleState(const EskfTarget::State & state, ArmorName name)
{
  const auto validRadius = [](double log_radius) {
    const double radius = std::exp(log_radius);
    return radius >= VM::kMinArmorRadius && radius <= VM::kMaxArmorRadius;
  };
  return state.allFinite() && validRadius(state[VM::idx::LOG_R1])
    && (name == ArmorName::Outpost || validRadius(state[VM::idx::LOG_R2]));
}

double initialRadiusFor(ArmorName name, const EskfTargetConfig & config)
{
  if (name == ArmorName::Outpost) {
    return config.initial_radius_outpost;
  }
  if (name == ArmorName::BaseSmall || name == ArmorName::BaseLarge) {
    return config.initial_radius_base;
  }
  return config.initial_radius;
}

}  // namespace

EskfTarget::EskfTarget(
  ArmorName target_name, double x, double vyaw, double radius, double yaw,
  double height_offset, Eigen::Vector3d velocity, EskfTargetConfig config)
{
  config_ = config;
  name = target_name;

  x_.setZero();
  x_[VM::idx::CX] = x;
  x_[VM::idx::VYAW] = vyaw;
  x_[VM::idx::ROT_Z] = yaw;
  x_[VM::idx::VCX] = velocity.x();
  x_[VM::idx::VCY] = velocity.y();
  x_[VM::idx::VCZ] = velocity.z();
  const double safe_radius =
    std::clamp(radius, VM::kMinArmorRadius, VM::kMaxArmorRadius);
  x_[VM::idx::LOG_R1] = std::log(safe_radius);
  if (target_name != ArmorName::Outpost) {
    x_[VM::idx::LOG_R2] = std::log(safe_radius);
    x_[VM::idx::HEIGHT] = height_offset;
  }

  t_ = TimePoint{};
  initialized_ = true;
  // 合成目标不带滤波器，没有“更新过多少次”可言，直接当作已收敛，否则下游的
  // converged() 门限会把单测里的目标挡掉。
  converged_ = true;
  jumped = true;
  voter_.reset(t_);
}

void EskfTarget::reset(
  const Armor & armor, const EskfTargetConfig & config, TimePoint timestamp)
{
  config_ = config;
  name = armor.name;

  const double radius = initialRadiusFor(name, config_);

  // 初始协方差按先验给量级。角速度这一维给得最大：单帧根本看不出车在不在转，
  // 等于告诉滤波器这一维基本不知道，放手用观测去改。
  Eigen::Matrix<double, VM::kStateSize, VM::kStateSize> p0;
  p0.setZero();
  p0.diagonal()[VM::idx::CX] = p0.diagonal()[VM::idx::CY] = p0.diagonal()[VM::idx::CZ] = 1.0;
  p0.diagonal()[VM::idx::VCX] = p0.diagonal()[VM::idx::VCY] = p0.diagonal()[VM::idx::VCZ] =
    10.0;
  p0.diagonal()[VM::idx::ROT_X] = p0.diagonal()[VM::idx::ROT_Y] =
    p0.diagonal()[VM::idx::ROT_Z] = 1.0;
  p0.diagonal()[VM::idx::LOG_R1] = p0.diagonal()[VM::idx::P1] =
    p0.diagonal()[VM::idx::P2] = 1.0;
  p0.diagonal()[VM::idx::VYAW] = 100.0;

  // 由这块板的位姿反推整车位姿：T_car = T_armor · (T_armor^car)⁻¹。
  //
  // 右边那一项要知道板编号和半径，这里都用假设值——当成 0 号板（θ=0，板心在
  // 车体系的 (-r, 0, 0)），半径取先验。
  //
  // 两个假设都会错，但都不致命：编号只是标签的循环平移，认错了整车 yaw 差
  // 2πk/N，几何仍然自洽；半径偏差由后续观测修正，p0 给了足够的不确定性。
  //
  // 板的姿态只取 yaw，俯仰按标准后仰角、横滚取 0，即整车初始倾斜为 0。单板
  // IPPE 的 pitch/roll 有镜像歧义：倾斜车上实测过解到镜像分支，板面 +29° 解成
  // -14°，整车凭空多出 43° 倾斜；单板时倾斜几乎不可观测，错的初值一直带着，
  // 旋转方向一变关联就接不上邻板。yaw 来自 optimize_yaw，本来就是按标准后仰搜的。
  Eigen::Isometry3d armor_in_world = Eigen::Isometry3d::Identity();
  armor_in_world.translation() = armor.xyz_in_world;
  armor_in_world.linear() = VM::rotationZY<double>(armor.ypr_in_world[0], armorPitchOf(name));

  Eigen::Isometry3d armor_in_vehicle = Eigen::Isometry3d::Identity();
  armor_in_vehicle.translation() = Eigen::Vector3d(-radius, 0.0, 0.0);
  armor_in_vehicle.linear() =
    VM::rotationZY<double>(0.0, armorPitchOf(name));

  const Eigen::Isometry3d vehicle_in_world = armor_in_world * armor_in_vehicle.inverse();

  x_.setZero();
  x_[VM::idx::CX] = vehicle_in_world.translation().x();
  x_[VM::idx::CY] = vehicle_in_world.translation().y();
  x_[VM::idx::CZ] = vehicle_in_world.translation().z();
  x_[VM::idx::LOG_R1] = std::log(radius);
  if (name != ArmorName::Outpost) {
    x_[VM::idx::LOG_R2] = std::log(radius);
  }
  const Eigen::Vector3d rotation = L6Telemetry::so3Log<double>(vehicle_in_world.linear());
  x_[VM::idx::ROT_X] = rotation.x();
  x_[VM::idx::ROT_Y] = rotation.y();
  x_[VM::idx::ROT_Z] = rotation.z();
  // 速度、角速度、高度差都从零起步。

  const auto inject = [](const auto & delta, auto & nominal) {
    VM::injectState(delta, nominal);
  };
  const auto box_minus = [](const auto & nominal, const auto & value, auto & delta) {
    VM::boxMinusState(nominal, value, delta);
  };
  const auto zero_q = []() {
    return Eigen::Matrix<double, VM::kStateSize, VM::kStateSize>::Zero();
  };

  filter_.emplace(
    VM::Motion{.dt = 0.005, .name = name}, zero_q, inject, box_minus, p0);
  filter_->setState(x_);
  filter_->setIterationNum(config_.iteration_num);

  voter_.reset(timestamp);

  t_ = timestamp;
  initialized_ = true;
  converged_ = false;
  jumped = false;
  last_id = 0;
  update_count_ = 0;
  last_update_time_ = timestamp;
  lateral_correction_ = 0.0;
  maneuver_time_left_ = 0.0;
  // 本帧诊断量属于上一次更新；重新初始化的这一帧没有更新，不清掉的话下游会把
  // 旧目标的残差当成新目标的读出去。
  last_nis_ = 0.0;
  last_nis_dof_ = 0;
  last_light_residual_ = LightResidual{};
}

void EskfTarget::predictEkf(TimePoint timestamp, std::optional<TimePoint> hold_from)
{
  if (!filter_) {
    return;
  }
  const double dt = std::chrono::duration<double>(timestamp - t_).count();
  double motion_dt = dt;
  // 预测时长不能超过 hold_from：hold_from 之后的外推不可信，滤波器也不该再往前推进。
  if (hold_from) {
    const double until_hold = std::chrono::duration<double>(*hold_from - t_).count();
    motion_dt = std::min(dt, std::max(until_hold, 0.0));
  }

  filter_->setPredictFunc(
    VM::Motion{.dt = motion_dt, .name = name, .outpost_direction = voter_.sign()});
  // Q 依赖当前姿态（要旋到世界系）和当前半径（log 换算），得在推进前按当时的
  // 状态求值，所以传的是 lambda 而不是一个算好的矩阵。Q 用完整的 dt：原地保持
  // 不等于位置更确定，没观测的这段时间里目标照样可能在动。
  filter_->setUpdateQ([this, dt]() {
    return VM::processNoise(x_, dt, name, config_.noise);
  });

  x_ = filter_->predict();
  if (t_ != last_update_time_ || dt > kMaxManeuverGap || dt < 0.0) {
    lateral_correction_ = 0.0;
    maneuver_time_left_ = 0.0;
  }
  if (maneuver_time_left_ > 0.0 && motion_dt > 0.0) {
    // 将近期持续的速度修正作为下一帧的已知输入，限幅后只作用于水平切向。
    // 校正时间为 40 ms，外部快照继续按匀速模型外推。
    const double acceleration = std::clamp(
      lateral_correction_ / 0.04, -kMaxLateralAcceleration, kMaxLateralAcceleration);
    const Eigen::Vector2d dv = lateralDirection(x_) * motion_dt * acceleration;
    x_[VM::idx::CX] += 0.5 * motion_dt * dv.x();
    x_[VM::idx::CY] += 0.5 * motion_dt * dv.y();
    x_[VM::idx::VCX] += dv.x();
    x_[VM::idx::VCY] += dv.y();
    filter_->setState(x_);
    maneuver_time_left_ = std::max(0.0, maneuver_time_left_ - dt);
  }
  t_ = timestamp;
}

int EskfTarget::update(
  const std::vector<MatchedArmor> & matched, const std::vector<MatchedLight> & matched_lights,
  const std::optional<double> & lights_depth_diff, TimePoint timestamp, const ObsContext & ctx)
{
  if (matched.empty() || !filter_) {
    return 0;
  }

  // 观测块的排布固定为 [灯条 4×n][深度差 0 或 1]：灯条在前、连续排放，更新后
  // 按下标就能把扁平残差拆回每根灯条。axes 与灯条块一一对应，记的是检测到的
  // 灯条方向和长度，诊断时拿它把端点残差投到灯条坐标系。
  std::vector<VehicleObs> observations;
  std::vector<LightAxis> axes;
  const std::size_t light_capacity = matched.size() * 2 + matched_lights.size();
  observations.reserve(light_capacity + 1);
  axes.reserve(light_capacity);

  const auto addLight = [&](const cv::Point2f & top, const cv::Point2f & bottom, int id,
                            bool is_left, bool isolated) {
    observations.push_back(lightObs(ctx, top, bottom, id, is_left, isolated));
    axes.push_back(LightAxis{lightDirection(top, bottom), cv::norm(top - bottom)});
  };

  for (const auto & [id, armor] : matched) {
    // 把一块完整板拆成左右两根灯条。角点序是左上、右上、右下、左下，所以
    // 左灯条取 [0]、[3]，右灯条取 [1]、[2]。
    addLight(armor.points[0], armor.points[3], id, true, false);
    addLight(armor.points[1], armor.points[2], id, false, false);
  }

  for (const auto & [id, is_left, light] : matched_lights) {
    addLight(light.top, light.bottom, id, is_left, true);
  }

  // 只有一块完整板时，纯重投影观测在斜视方向容易退化，这里补一维 IPPE 给的
  // 左右灯条中心深度差；绝对位姿仍然不写进观测。
  const bool has_depth_diff =
    matched.size() == 1 && lights_depth_diff && std::isfinite(*lights_depth_diff);
  if (has_depth_diff) {
    observations.push_back(makeDepthObs(
      ctx, matched.front().first, *lights_depth_diff,
      config_.armor_lights_depth_diff_sigma));
  }

  // 观测更新可能同时改变状态和协方差。整帧通过检查后再提交，拒绝时沿用本帧预测。
  auto proposed = *filter_;
  const auto next = proposed.updateMulti(observations);
  const auto & p = proposed.covariance();
  if (!validVehicleState(next, name) || !p.allFinite() || (p.diagonal().array() < 0).any()) {
    L6Telemetry::logWarn(
      "EskfTarget 拒绝异常观测更新，板数", matched.size(),
      "半径", std::exp(next[VM::idx::LOG_R1]), std::exp(next[VM::idx::LOG_R2]),
      "角速度", next[VM::idx::VYAW], "协方差最小对角元", p.diagonal().minCoeff());
    return 0;
  }
  const double dt = std::chrono::duration<double>(timestamp - last_update_time_).count();
  if (converged_ && !VM::yawOnlyTarget(name) && dt > 0.0 && dt <= kMaxManeuverGap) {
    const auto axis = lateralDirection(x_);
    const auto speed = [&](const State & s) {
      return axis.dot(Eigen::Vector2d{s[VM::idx::VCX], s[VM::idx::VCY]});
    };
    const double prior = speed(x_);
    const double correction = speed(next) - prior;
    // 单帧速度突变不足以触发，切板和短时误关联也可能引入瞬时偏差。
    const double previous = lateral_correction_;
    lateral_correction_ = std::exp(-dt / kCorrectionMemory) * previous
      + std::clamp(correction, -kSpeedCorrectionLimit, kSpeedCorrectionLimit);
    if (previous * lateral_correction_ <= 0.0) maneuver_time_left_ = 0.0;
    if (std::abs(prior) > 0.12 && std::abs(lateral_correction_) > kBrakingThreshold
        && prior * lateral_correction_ < 0.0 && prior * correction < 0.0) {
      maneuver_time_left_ = 2.0 * kCorrectionMemory;
    }
  } else {
    lateral_correction_ = 0.0;
    maneuver_time_left_ = 0.0;
  }
  last_update_time_ = timestamp;
  *filter_ = std::move(proposed);
  x_ = next;
  for (const auto & match : matched) {
    jumped = jumped || match.first != 0;
  }
  last_id = matched.back().first;
  t_ = timestamp;

  // 先验线性化点上的创新量（滤波器在第 0 轮迭代记下），两个诊断量都从它来。
  // NIS 算不出来时保留上一次的值，不要填 0——0 会被读成"这一帧一致性极好"。
  const Eigen::VectorXd & innovation = filter_->lastResidual();
  if (const auto nis = chi2(innovation, filter_->lastInnovCov())) {
    last_nis_ = *nis;
    last_nis_dof_ = static_cast<int>(innovation.size());
  }
  last_light_residual_ = analyzeLight(innovation, axes, has_depth_diff);

  // 拿更新后的整车 yaw 给前哨转向投一票。
  const Eigen::Matrix3d rotation = VM::vehicleRotation<double>(x_.data(), name);
  voter_.update(L6Telemetry::rotationToYpr(rotation).x(), timestamp);

  update_count_ += static_cast<int>(observations.size());
  if (update_count_ > 20 && !diverged()) {
    converged_ = true;
  }
  return static_cast<int>(observations.size());
}

ObsContext EskfTarget::obsContext(
  const L1Sensor::CameraCalibration & calibration,
  const Eigen::Isometry3d & camera_in_world) const
{
  ObsContext ctx;
  ctx.name = name;
  ctx.armor_num = armor_num();
  ctx.armor = config_.armor;
  ctx.camera_in_world = camera_in_world;
  ctx.camera_matrix = calibration.camera_matrix;
  ctx.distortion_coefficients = calibration.distortion_coefficients;
  return ctx;
}

Eigen::VectorXd EskfTarget::stateAt(TimePoint timestamp) const
{
  EskfTarget predicted = snapshot();
  predicted.predict(timestamp);
  return predicted.x_;
}

std::pair<double, double> EskfTarget::lightSigma(double length, bool isolated) const
{
  const double scale = isolated ? config_.isolated_light_sigma_scale : 1.0;
  return {
    std::max(config_.sigma_min_px, config_.sigma_along_by_length * length) * scale,
    std::max(config_.sigma_min_px, config_.sigma_perp_by_length * length) * scale};
}

VehicleObs EskfTarget::lightObs(
  const ObsContext & ctx, const cv::Point2f & top, const cv::Point2f & bottom, int id,
  bool is_left, bool isolated) const
{
  const auto [sigma_along, sigma_perp] = lightSigma(cv::norm(top - bottom), isolated);
  return makeLightObs(ctx, top, bottom, id, is_left, sigma_along, sigma_perp);
}

std::optional<double> EskfTarget::mahalanobis(const VehicleObs & obs) const
{
  if (!filter_ || !obs) {
    return std::nullopt;
  }
  Eigen::VectorXd innovation;
  Eigen::MatrixXd covariance;
  filter_->innovation(*obs, innovation, covariance);
  return chi2(innovation, covariance);
}

Eigen::VectorXd EskfTarget::ekf_x() const
{
  Eigen::VectorXd out = x_;
  // 半径对外吐线性值，内部的 log 表示不泄漏给 L4。
  out[VM::idx::LOG_R1] = std::exp(x_[VM::idx::LOG_R1]);
  if (name != ArmorName::Outpost) {
    out[VM::idx::LOG_R2] = std::exp(x_[VM::idx::LOG_R2]);
  }
  return out;
}

int EskfTarget::armor_num() const noexcept
{
  return armorCountOf(name).value_or(4);
}

void EskfTarget::predict(double dt)
{
  const VM::Motion motion{.dt = dt, .name = name};
  State next;
  motion(x_.data(), next.data());
  x_ = next;
  t_ += std::chrono::duration_cast<TimePoint::duration>(std::chrono::duration<double>(dt));
}

void EskfTarget::predict(TimePoint timestamp)
{
  predict(std::chrono::duration<double>(timestamp - t_).count());
}

std::vector<Eigen::Vector4d> EskfTarget::armor_xyza_list() const
{
  std::vector<Eigen::Vector4d> result;
  if (!initialized_) {
    return result;
  }
  const int count = armor_num();
  result.reserve(count);
  for (int id = 0; id < count; ++id) {
    const auto pose = VM::armorPose<double>(x_.data(), id, count, name);
    const Eigen::Vector3d ypr = L6Telemetry::rotationToYpr(pose.linear());
    result.emplace_back(
      pose.translation().x(), pose.translation().y(), pose.translation().z(), ypr.x());
  }
  return result;
}

bool EskfTarget::diverged() const
{
  return !validVehicleState(x_, name);
}

EskfTarget EskfTarget::snapshot() const
{
  EskfTarget copy;
  copy.config_ = config_;
  copy.x_ = x_;
  copy.covariance_ = covariance();
  copy.t_ = t_;
  copy.name = name;
  copy.jumped = jumped;
  copy.last_id = last_id;
  copy.initialized_ = initialized_;
  copy.converged_ = converged_;
  copy.update_count_ = update_count_;
  copy.last_nis_ = last_nis_;
  copy.last_nis_dof_ = last_nis_dof_;
  // 端点残差和 NIS 一样是本帧诊断量，必须跟着副本走：track() 对外返回的就是
  // snapshot，漏掉它 track_diag 的创新列会恒为空。
  copy.last_light_residual_ = last_light_residual_;
  copy.voter_ = voter_;
  // 刻意不复制 filter_：下游拿到的是纯状态副本，外推随便做，不会污染滤波器。
  return copy;
}

}  // namespace L3Estimation
