#include "l3_planning/predictor.hpp"

#include "l2_estimation/armor/eskf_target.hpp"
#include "l2_estimation/armor/vehicle_model.hpp"
#include "l2_estimation/target_state.hpp"
#include "l3_planning/types.hpp"
#include "l5_telemetry/math.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>

namespace L4Planning {

namespace {

constexpr double kPi = 3.14159265358979323846;

// 将角度限制到 (-pi, pi]，避免装甲板跨越 ±pi 时出现跳变。
[[nodiscard]] double normalizeAngle(double angle) noexcept
{
  angle = std::remainder(angle, 2.0 * kPi);
  return angle <= -kPi ? angle + 2.0 * kPi : angle;
}

// 检查 L3 状态能否安全用于车辆和装甲板几何预测。
[[nodiscard]] bool validTargetState(const L3Estimation::TargetState& target) noexcept
{
  const double second_radius = target.radius + target.radius_offset;
  const bool armor_count_valid =
    target.armor_count == 3 || target.armor_count == 4;
  const bool heights_valid = std::all_of(
    target.three_armor_height_offsets.begin(),
    target.three_armor_height_offsets.end(),
    [](double value) { return std::isfinite(value); });
  return target.robot_id >= 0
         && armor_count_valid
         && target.center.allFinite()
         && target.velocity.allFinite()
         && std::isfinite(target.yaw)
         && std::isfinite(target.yaw_rate)
         && std::isfinite(target.radius)
         && std::isfinite(target.radius_offset)
         && std::isfinite(target.height_offset)
         && std::isfinite(target.height_offset_2)
         && std::isfinite(target.height_offset_3)
         && target.radius > 0.0
         && (target.armor_count != 4 || second_radius > 0.0)
         && heights_valid
         && target.covariance.allFinite();
}

// 根据 Fosu 识别类别确定整车使用的大/小装甲板类型。后期考虑大小装甲板走不同的锁定条件，暂时保留
[[nodiscard]] ArmorType armorTypeForRobot(int robot_id) noexcept
{
  // The merged L3 geometry maps only Hero (class 1) to a physical big plate.
  return robot_id == 1
           ? ArmorType::Large
           : ArmorType::Small;
}

[[nodiscard]] L3Estimation::TargetState predictFilter(
  const L3Estimation::TargetState& target, TimePoint prediction_time)
{
  auto predicted = target;
  auto filter = *target.filter_state;
  filter.predict(prediction_time);
  const auto& raw = filter.rawState();
  namespace VM = L3Estimation::VehicleModel;
  const double r1 = std::exp(raw[VM::idx::LOG_R1]);
  predicted.center = {raw[VM::idx::CX], raw[VM::idx::CY], raw[VM::idx::CZ]};
  predicted.velocity = {raw[VM::idx::VCX], raw[VM::idx::VCY], raw[VM::idx::VCZ]};
  predicted.yaw = raw[VM::idx::ROT_Z];
  predicted.yaw_rate = raw[VM::idx::VYAW];
  predicted.radius = r1;
  double r2 = r1;
  if (predicted.armor_count == 4) {
    r2 = std::exp(raw[VM::idx::LOG_R2]);
    predicted.radius_offset = r2 - r1;
    predicted.height_offset = raw[VM::idx::HEIGHT];
    predicted.height_offset_2 = raw[VM::idx::HEIGHT2];
    predicted.height_offset_3 = raw[VM::idx::HEIGHT3];
  } else {
    predicted.radius_offset = 0.0;
    predicted.height_offset = 0.0;
    predicted.three_armor_height_offsets = {
      0.0, raw[VM::idx::OUTPOST_DZ1], raw[VM::idx::OUTPOST_DZ2]};
  }
  Eigen::Matrix<double, L3Estimation::STATE_DIM,
                L3Estimation::EskfTarget::kStateSize> jacobian =
    Eigen::Matrix<double, L3Estimation::STATE_DIM,
                  L3Estimation::EskfTarget::kStateSize>::Zero();
  for (int index = 0; index < 8; ++index) {
    jacobian(index, index) = 1.0;
  }
  jacobian(L3Estimation::RADIUS, 8) = r1;
  if (predicted.armor_count == 4) {
    jacobian(L3Estimation::RADIUS_OFFSET, 8) = -r1;
    jacobian(L3Estimation::RADIUS_OFFSET, 9) = r2;
    jacobian(L3Estimation::HEIGHT_OFFSET, 10) = 1.0;
    jacobian(L3Estimation::HEIGHT_OFFSET_2, VM::idx::HEIGHT2) = 1.0;
    jacobian(L3Estimation::HEIGHT_OFFSET_3, VM::idx::HEIGHT3) = 1.0;
  }
  predicted.covariance =
    jacobian * filter.covariance() * jacobian.transpose();
  predicted.timestamp = prediction_time;
  predicted.filter_state = std::move(filter);
  return predicted;
}

}  // namespace

L3Estimation::TargetState Predictor::predict(const L3Estimation::TargetState& target, double dt) const
{
  auto predicted = target;
  if (!std::isfinite(dt)) {
    return predicted;
  }

  if (predicted.filter_state) {
    const auto prediction_time = target.timestamp +
      std::chrono::duration_cast<TimePoint::duration>(
        std::chrono::duration<double>(dt));
    return predictFilter(target, prediction_time);
  }

  // 与 L3 EKF 相同的匀速、匀角速度状态转移模型。
  predicted.center += target.velocity * dt;
  predicted.yaw = normalizeAngle(target.yaw + target.yaw_rate * dt);

  // 数值状态转移矩阵只耦合位置与速度、yaw 与 yaw_rate。
  L3Estimation::StateCovariance transition =
    L3Estimation::StateCovariance::Identity();
  transition(L3Estimation::XC, L3Estimation::VX) = dt;
  transition(L3Estimation::YC, L3Estimation::VY) = dt;
  transition(L3Estimation::ZC, L3Estimation::VZ) = dt;
  transition(L3Estimation::YAW, L3Estimation::YAW_RATE) = dt;
  predicted.covariance =
    transition * target.covariance * transition.transpose();
  predicted.covariance =
    0.5 * (predicted.covariance + predicted.covariance.transpose());

  predicted.timestamp += std::chrono::duration_cast<TimePoint::duration>(
    std::chrono::duration<double>(dt));
  return predicted;
}

PredictionResult Predictor::predict(const PredictionRequest& request) const
{
  PredictionResult result;
  if (!validTargetState(request.target)
      || request.target_time < request.target.timestamp) {
    result.predicted_vehicle = request.target;
    return result;
  }

  const double dt = std::chrono::duration<double>(
    request.target_time - request.target.timestamp).count();
  if (!std::isfinite(dt)) {
    result.predicted_vehicle = request.target;
    return result;
  }

  result.predicted_vehicle = request.target.filter_state
    ? predictFilter(request.target, request.target_time)
    : predict(request.target, dt);
  // 对外结果精确标记为调用者请求的绝对命中时刻。
  result.predicted_vehicle.timestamp = request.target_time;
  if (!validTargetState(result.predicted_vehicle)) {
    return result;
  }

  const int armor_count = result.predicted_vehicle.armor_count;
  int begin_id = 0;
  int end_id = armor_count;
  if (request.only_armor_id) {
    if (*request.only_armor_id < 0 || *request.only_armor_id >= armor_count) {
      return result;
    }
    begin_id = *request.only_armor_id;
    end_id = begin_id + 1;
  }
  result.armor_candidates.reserve(static_cast<std::size_t>(end_id - begin_id));

  // The new L3 filter models the complete SO(3) vehicle pose. Compute each armor's
  // pose once and derive its exact analytical world velocity v_c + (R * omega_body) x (p - c),
  // avoiding redundant SO(3) copies and 1 ms finite-difference rollouts.
  const bool use_filter_geometry =
    result.predicted_vehicle.filter_state.has_value()
    && result.predicted_vehicle.filter_state->initialized()
    && result.predicted_vehicle.filter_state->armor_num() == armor_count;
  Eigen::Matrix3d vehicle_rotation = Eigen::Matrix3d::Identity();
  Eigen::Vector3d vehicle_center = Eigen::Vector3d::Zero();
  Eigen::Vector3d vehicle_velocity = Eigen::Vector3d::Zero();
  Eigen::Vector3d omega_world = Eigen::Vector3d::Zero();
  if (use_filter_geometry) {
    namespace VM = L3Estimation::VehicleModel;
    const auto& filter = *result.predicted_vehicle.filter_state;
    const auto& raw = filter.rawState();
    vehicle_rotation = VM::vehicleRotation<double>(raw.data(), filter.name);
    vehicle_center = {raw[VM::idx::CX], raw[VM::idx::CY], raw[VM::idx::CZ]};
    vehicle_velocity = {raw[VM::idx::VCX], raw[VM::idx::VCY], raw[VM::idx::VCZ]};
    const double omega_z = VM::isBase(filter.name) ? 0.0 : raw[VM::idx::VYAW];
    omega_world = vehicle_rotation.col(2) * omega_z;
  }

  for (int armor_id = begin_id; armor_id < end_id; ++armor_id) {
    // 四装甲模型中 0/2 与 1/3 使用两组半径，各块板有独立高度。
    const bool second_group = armor_count == 4 && armor_id % 2 != 0;
    const double radius =
      result.predicted_vehicle.radius
      + (second_group ? result.predicted_vehicle.radius_offset : 0.0);
    const double armor_yaw = normalizeAngle(
      result.predicted_vehicle.yaw
      + static_cast<double>(armor_id) * 2.0 * kPi /
          static_cast<double>(armor_count));

    ArmorPose armor;
    armor.robot_id = result.predicted_vehicle.robot_id;
    armor.armor_id = armor_id;
    armor.armor_type = armorTypeForRobot(armor.robot_id);

    if (use_filter_geometry) {
      const auto& filter = *result.predicted_vehicle.filter_state;
      const auto pose = L3Estimation::VehicleModel::armorPose<double>(
        filter.rawState().data(), armor_id, armor_count, filter.name);
      armor.position_world = pose.translation();
      armor.velocity_world =
        vehicle_velocity + omega_world.cross(pose.translation() - vehicle_center);
      armor.rotation_world = pose.linear();
      armor.yaw_world = L6Telemetry::rotationToYpr(pose.linear()).x();
      armor.timestamp = request.target_time;
      armor.valid = armor.position_world.allFinite()
                    && armor.velocity_world.allFinite()
                    && armor.rotation_world.allFinite()
                    && std::isfinite(armor.yaw_world);
      result.armor_candidates.push_back(armor);
      continue;
    }

    // L3 的 yaw 指向“装甲板到车辆中心”，因此装甲板位置为 center-r*n。
    const double height_offset = result.predicted_vehicle.armorHeightOffset(armor_id);
    armor.position_world = {
      result.predicted_vehicle.center.x() - radius * std::cos(armor_yaw),
      result.predicted_vehicle.center.y() - radius * std::sin(armor_yaw),
      result.predicted_vehicle.center.z() + height_offset};

    // 对 center-r*[cos(yaw), sin(yaw)] 求导，得到旋转产生的切向速度。
    armor.velocity_world = result.predicted_vehicle.velocity;
    armor.velocity_world.x() +=
      radius * result.predicted_vehicle.yaw_rate * std::sin(armor_yaw);
    armor.velocity_world.y() -=
      radius * result.predicted_vehicle.yaw_rate * std::cos(armor_yaw);
    armor.yaw_world = armor_yaw;
    const double tilt = L3Estimation::armorPitchOf(
      static_cast<L3Estimation::ArmorName>(armor.robot_id));
    armor.rotation_world = L3Estimation::VehicleModel::rotationZY(armor_yaw, tilt);
    armor.timestamp = request.target_time;
    armor.valid =
      armor.position_world.allFinite() && armor.velocity_world.allFinite();
    result.armor_candidates.push_back(armor);
  }

  result.valid = result.armor_candidates.size() ==
    static_cast<std::size_t>(end_id - begin_id);
  for (const auto& armor : result.armor_candidates) {
    result.valid = result.valid && armor.valid;
  }
  return result;
}

}  // namespace L4Planning
