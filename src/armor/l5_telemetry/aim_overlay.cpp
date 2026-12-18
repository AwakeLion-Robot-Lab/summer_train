#include "l5_telemetry/aim_overlay.hpp"

#include "l4_control/reject_reason.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

namespace L6Telemetry {
namespace {

const char* trackStateName(L3Estimation::TrackState state) noexcept
{
  switch (state) {
  case L3Estimation::TrackState::Lost:      return "lost";
  case L3Estimation::TrackState::Detecting: return "detecting";
  case L3Estimation::TrackState::Tracking:  return "tracking";
  case L3Estimation::TrackState::TempLost:  return "temp-lost";
  }
  return "?";
}

const char* trackingPhaseName(L4Planning::ArmorTrackingPhase phase) noexcept
{
  switch (phase) {
  case L4Planning::ArmorTrackingPhase::Unlocked:    return "unlocked";
  case L4Planning::ArmorTrackingPhase::Tracking:    return "tracking";
  case L4Planning::ArmorTrackingPhase::Switching:   return "switching";
  case L4Planning::ArmorTrackingPhase::Stabilizing: return "stabilizing";
  }
  return "?";
}

std::string rejectReasons(const L5Control::FireDecision& fire)
{
  std::string result;
  for (const auto reason : fire.reasons) {
    if (!result.empty()) {
      result += ',';
    }
    result += L5Control::toString(reason);
  }
  return result;
}

}  // namespace

void drawArmorDetections(cv::Mat& image, const std::vector<L2Perception::Armor>& detections)
{
  // 蓝色：L2 图像角点，还没经过任何 PnP。
  for (const auto& detection : detections) {
    for (std::size_t index = 0; index < detection.corners.size(); ++index) {
      cv::line(
        image, toPixel(detection.corners[index]),
        toPixel(detection.corners[(index + 1) % detection.corners.size()]),
        {255, 128, 0}, 1, cv::LINE_AA);
    }
  }
}

void drawAimOverlay(
  cv::Mat& image, const AimOverlayInput& input,
  const L3Estimation::PnpSolver& solver,
  const L1Sensor::CameraCalibration& calibration)
{
  drawArmorDetections(image, input.detections);

  if (input.q_world_barrel) {
    // 绿色：当前帧真正送进滤波器的单板位姿及其朝向。
    drawFilterInputArmors(
      image, input.observations, solver, calibration, *input.q_world_barrel);
  }

  if (input.target) {
    const auto type = L3Estimation::armorTypeOf(input.target->name)
                        .value_or(L3Estimation::ArmorType::Small);
    // 绿色与滤波器观测使用同一条投影链，不能经 xyza 丢掉俯仰/横滚。
    if (input.q_world_barrel) {
      drawTrackedVehicle(image, *input.target, calibration, *input.q_world_barrel);
    }
    const auto tracked_armor = trackingRedArmorPose(
      input.target, input.track_state, input.plan);
    if (tracked_armor) {
      // fire_feasible 时先画同一命中预测板的粗紫框，再在上面
      // 画细红框，让紫色作为红框外沿始终可见。使用 fire_feasible
      // 而不是 shoot，使总开火开关关闭时仍能可视化判定结果。
      if (input.fire.fire_feasible) {
        drawVehicle(
          image, {*tracked_armor}, type, input.target->name, solver,
          {255, 0, 255}, 4);
      }

      // 红色：只有 Tracker 处于 Tracking 且 Plan 有效时，
      // 才画 Plan 选中的命中时刻预测板。
      drawVehicle(
        image, {*tracked_armor}, type, input.target->name, solver,
        {0, 0, 255}, 2);
    }
  }

  // 动态瞄点几何可视化：青色安全移动框、黄色实际瞄准点、绿/橙预测实弹落点。
  if (input.plan.valid && input.plan.armor_geometry_valid && input.q_world_barrel
      && input.plan.armor_center_world.allFinite()
      && input.plan.armor_rotation_world.allFinite()) {
    const Eigen::Vector3d e_u = input.plan.armor_rotation_world.col(1);
    const Eigen::Vector3d e_v = input.plan.armor_rotation_world.col(2);
    if (input.plan.in_plate_aim.valid && input.plan.in_plate_aim.limits.allFinite()
        && input.plan.in_plate_aim.limits.maxCoeff() > 1e-4) {
      const double lu = input.plan.in_plate_aim.limits.x();
      const double lv = input.plan.in_plate_aim.limits.y();
      const std::array<Eigen::Vector3d, 4> box_world{
        input.plan.armor_center_world - lu * e_u - lv * e_v,
        input.plan.armor_center_world + lu * e_u - lv * e_v,
        input.plan.armor_center_world + lu * e_u + lv * e_v,
        input.plan.armor_center_world - lu * e_u + lv * e_v};
      std::array<cv::Point, 4> box_px{};
      bool box_ok = true;
      for (std::size_t i = 0; i < 4; ++i) {
        const auto projected = projectWorldPoint(
          box_world[i], calibration, *input.q_world_barrel);
        if (!projected) { box_ok = false; break; }
        box_px[i] = toPixel(*projected);
      }
      if (box_ok) {
        for (std::size_t i = 0; i < 4; ++i) {
          cv::line(image, box_px[i], box_px[(i + 1) % 4], {255, 255, 0}, 1, cv::LINE_AA);
        }
      }
    }
    if (input.plan.center_aim_active && input.plan.vehicle_center_world.allFinite()) {
      if (const auto center_px = projectWorldPoint(
            input.plan.vehicle_center_world, calibration, *input.q_world_barrel)) {
        const cv::Point pt = toPixel(*center_px);
        cv::circle(image, pt, 5, {0, 0, 0}, 2, cv::LINE_AA);
        cv::circle(image, pt, 5, {255, 255, 255}, 1, cv::LINE_AA);
      }
    }
    if (const auto aim_px = projectWorldPoint(
          input.plan.aim_point_world, calibration, *input.q_world_barrel)) {
      const cv::Point pt = toPixel(*aim_px);
      cv::circle(image, pt, 4, {0, 0, 0}, 2, cv::LINE_AA);
      cv::circle(image, pt, 4, {0, 255, 255}, 1, cv::LINE_AA);
      cv::line(image, {pt.x - 6, pt.y}, {pt.x + 6, pt.y}, {0, 255, 255}, 1, cv::LINE_AA);
      cv::line(image, {pt.x, pt.y - 6}, {pt.x, pt.y + 6}, {0, 255, 255}, 1, cv::LINE_AA);
    }
    if (input.fire.predicted_fly_time > 0.0 && input.fire.predicted_hit_uv.allFinite()) {
      const Eigen::Vector3d hit_world = input.plan.armor_center_world
        + input.plan.armor_rotation_world.rightCols<2>() * input.fire.predicted_hit_uv;
      if (const auto hit_px = projectWorldPoint(
            hit_world, calibration, *input.q_world_barrel)) {
        const cv::Point pt = toPixel(*hit_px);
        const cv::Scalar color = input.fire.hit_inside_plate
          ? cv::Scalar{0, 255, 0} : cv::Scalar{0, 165, 255};
        cv::circle(image, pt, 4, {0, 0, 0}, cv::FILLED, cv::LINE_AA);
        cv::circle(image, pt, 3, color, cv::FILLED, cv::LINE_AA);
      }
    }
  }

  // 第一行展开 L3/L4 状态和全部开火拒绝原因，避免“+N”
  // 把真正的第二个门控隐藏掉。
  std::string status;
  if (input.plan.center_aim_active) {
    status = "[HEAVY-CENTER] ";
  } else if (input.plan.bullet_diameter > 0.0) {
    status = "[HEAVY-FOLLOW] ";
  }
  status += trackStateName(input.track_state);
  status += " | l4:";
  status += trackingPhaseName(input.plan.tracked_phase);
  status += input.plan.fire_permitted ? "/fire-ready" : "/track-only";
  const std::string reasons = rejectReasons(input.fire);
  if (!reasons.empty()) {
    status += " | " + reasons;
  }
  drawOutlinedText(
    image, status, {12, 28},
    input.fire.shoot ? cv::Scalar{0, 0, 255} : cv::Scalar{0, 255, 255}, 0.7);

  // 第二行直接显示 outside_hit_window 合并前的两个条件，
  // 以及实际跟随误差/本帧容差（单位 degree）。
  constexpr double kRadToDeg = 180.0 / std::numbers::pi;
  const std::string details = cv::format(
    "lock=%d window=%d | err yaw=%.2f/%.2f pitch=%.2f/%.2f deg",
    input.plan.tracked_ready ? 1 : 0,
    input.plan.within_firing_window ? 1 : 0,
    input.fire.yaw_error * kRadToDeg,
    input.fire.tolerance.yaw * kRadToDeg,
    input.fire.pitch_error * kRadToDeg,
    input.fire.tolerance.pitch * kRadToDeg);
  drawOutlinedText(image, details, {12, 54}, {0, 255, 255}, 0.6);

  // 第三行显示板内动态瞄点偏移、允许安全移动框半宽高与 MPC 状态。
  const std::string aim_details = cv::format(
    "aim u/v=%.1f/%.1f lim=%.1f/%.1f mm | mpc=%d feas=%d dir=%d",
    input.plan.in_plate_aim.offset.x() * 1e3,
    input.plan.in_plate_aim.offset.y() * 1e3,
    input.plan.in_plate_aim.limits.x() * 1e3,
    input.plan.in_plate_aim.limits.y() * 1e3,
    input.plan.using_MPC ? 1 : 0,
    input.plan.mpc_aim_feasible ? 1 : 0,
    input.plan.in_plate_aim.direction);
  drawOutlinedText(image, aim_details, {12, 78}, {255, 255, 0}, 0.55);
}

std::optional<Eigen::Vector4d> plannedImpactArmorPose(
  const std::optional<L3Estimation::EskfTarget>& target,
  const L4Planning::AimPlan& plan)
{
  if (!target || !plan.valid || plan.armor_id < 0 ||
      plan.impact_time < target->t()) {
    return std::nullopt;
  }

  L3Estimation::EskfTarget predicted = *target;
  predicted.predict(plan.impact_time);
  const auto predicted_armors = predicted.armor_xyza_list();
  const auto selected = static_cast<std::size_t>(plan.armor_id);
  if (selected >= predicted_armors.size() ||
      !predicted_armors[selected].allFinite()) {
    return std::nullopt;
  }
  return predicted_armors[selected];
}

std::optional<Eigen::Vector4d> trackingRedArmorPose(
  const std::optional<L3Estimation::EskfTarget>& target,
  L3Estimation::TrackState track_state,
  const L4Planning::AimPlan& plan)
{
  if (!target || track_state != L3Estimation::TrackState::Tracking) {
    return std::nullopt;
  }
  return plannedImpactArmorPose(target, plan);
}

cv::Point toPixel(const cv::Point2f& point)
{
  return {
    static_cast<int>(std::lround(point.x)),
    static_cast<int>(std::lround(point.y))};
}

void drawImageCenter(cv::Mat& image)
{
  if (image.empty()) {
    return;
  }
  cv::circle(
    image, {image.cols / 2, image.rows / 2}, 3, {0, 0, 255}, cv::FILLED,
    cv::LINE_AA);
}

void drawFpsOverlay(cv::Mat& image, double fps)
{
  if (image.empty()) return;
  const auto text = std::isfinite(fps) && fps > 0
      ? cv::format("FPS: %.1f", fps) : std::string("FPS: --");
  drawOutlinedText(image, text, {20, std::max(20, image.rows - 20)}, {255, 255, 255}, 1.0);
}

void drawOutlinedText(
  cv::Mat& image,
  const std::string& text,
  cv::Point origin,
  const cv::Scalar& color,
  double scale)
{
  cv::putText(
    image, text, origin, cv::FONT_HERSHEY_SIMPLEX, scale, {0, 0, 0}, 4,
    cv::LINE_AA);
  cv::putText(
    image, text, origin, cv::FONT_HERSHEY_SIMPLEX, scale, color, 1, cv::LINE_AA);
}

// 把一个世界系点投到图像上。整车的旋转中心不是装甲板，用不了
// reproject_armor，所以这里单独走一次 world -> camera -> pixel。
std::optional<cv::Point2f> projectWorldPoint(
  const Eigen::Vector3d& point_in_world,
  const L1Sensor::CameraCalibration& calibration,
  const Eigen::Quaterniond& q_world_barrel)
{
  if (!calibration.T_barrel_camera || !point_in_world.allFinite()) {
    return std::nullopt;
  }
  Eigen::Isometry3d T_world_barrel = Eigen::Isometry3d::Identity();
  T_world_barrel.linear() = q_world_barrel.toRotationMatrix();
  const Eigen::Vector3d point_in_camera =
    (T_world_barrel * *calibration.T_barrel_camera).inverse() * point_in_world;
  // 相机后方的点投影出来是镜像的假点，直接丢掉。
  if (!point_in_camera.allFinite() || point_in_camera.z() <= 1e-6) {
    return std::nullopt;
  }

  std::vector<cv::Point2d> projected;
  try {
    cv::projectPoints(
      std::vector<cv::Point3d>{
        {point_in_camera.x(), point_in_camera.y(), point_in_camera.z()}},
      cv::Vec3d::all(0.0), cv::Vec3d::all(0.0), calibration.camera_matrix,
      calibration.distortion_coefficients, projected);
  } catch (const cv::Exception&) {
    return std::nullopt;
  }
  if (projected.size() != 1 || !std::isfinite(projected[0].x) ||
      !std::isfinite(projected[0].y)) {
    return std::nullopt;
  }
  return cv::Point2f(projected[0]);
}

// 把一组整车装甲板位姿画成闭合四边形。
void drawVehicle(
  cv::Mat& image,
  const std::vector<Eigen::Vector4d>& armor_poses,
  L3Estimation::ArmorType type,
  L3Estimation::ArmorName name,
  const L3Estimation::PnpSolver& solver,
  const cv::Scalar& color,
  int thickness,
  cv::Point image_offset)
{
  for (const Eigen::Vector4d& xyza : armor_poses) {
    const auto image_points =
      solver.reproject_armor(xyza.head<3>(), xyza[3], type, name);
    for (std::size_t index = 0; index < image_points.size(); ++index) {
      cv::line(
        image, toPixel(image_points[index]) + image_offset,
        toPixel(image_points[(index + 1) % image_points.size()]) + image_offset,
        color,
        thickness, cv::LINE_AA);
    }
  }
}

void drawTrackedVehicle(
  cv::Mat& image, const L3Estimation::EskfTarget& target,
  const L1Sensor::CameraCalibration& calibration,
  const Eigen::Quaterniond& q_world_barrel, cv::Point image_offset)
{
  if (image.empty() || !target.initialized() || !target.rawState().allFinite() ||
      !calibration.barrelExtrinsicsReady() || calibration.camera_matrix.empty() ||
      calibration.distortion_coefficients.empty() || !q_world_barrel.coeffs().allFinite() ||
      q_world_barrel.squaredNorm() <= 1e-12) {
    return;
  }
  const auto camera_in_world = L3Estimation::cameraInWorld(calibration, q_world_barrel);
  const auto ctx = target.obsContext(calibration, camera_in_world);
  const Eigen::VectorXd state = target.rawState();
  for (int id = 0; id < target.armor_num(); ++id) {
    // 观测投影本身允许负深度；绘图前跳过相机后方或穿过光心平面的板。
    const Eigen::Isometry3d pose_in_camera = camera_in_world.inverse() *
      L3Estimation::VehicleModel::armorPose<double>(
        state.data(), id, target.armor_num(), target.name);
    bool in_front = true;
    for (const bool is_left : {true, false}) {
      for (const auto& p : L3Estimation::lightPoints3D(target.name, is_left, ctx.armor)) {
        const Eigen::Vector3d point = pose_in_camera * Eigen::Vector3d(p.x, p.y, p.z);
        in_front = in_front && point.allFinite() && point.z() > 1e-6;
      }
    }
    if (!in_front) continue;

    const auto left = ctx.project(id, true, state);
    const auto right = ctx.project(id, false, state);
    const std::array<cv::Point2f, 4> corners{
      left.first, right.first, right.second, left.second};
    // 防止退化投影在浮点转整数以及叠加回放偏移时溢出。
    constexpr double max_pixel = std::numeric_limits<int>::max() / 4.0;
    if (!std::all_of(corners.begin(), corners.end(), [](const auto& p) {
          return std::isfinite(p.x) && std::isfinite(p.y) &&
            std::abs(p.x) < max_pixel && std::abs(p.y) < max_pixel;
        })) continue;
    for (std::size_t i = 0; i < corners.size(); ++i) {
      cv::line(image, toPixel(corners[i]) + image_offset,
        toPixel(corners[(i + 1) % corners.size()]) + image_offset,
        {0, 255, 0}, 2, cv::LINE_AA);
    }
  }
}

bool isFilterInputArmor(const L3Estimation::Armor& armor)
{
  // 与 Tracker::observationUsable 保持一致，避免把被滤掉的坏解画出来。
  return armor.name != L3Estimation::ArmorName::Unknown &&
    armor.xyz_in_world.allFinite() &&
    std::isfinite(armor.ypr_in_world[0]);
}

// 将当前帧实际送入目标滤波器的单板 PnP 位姿重投影为绿框。
void drawFilterInputArmors(
  cv::Mat& image,
  const std::vector<L3Estimation::Armor>& observations,
  const L3Estimation::PnpSolver& solver,
  const L1Sensor::CameraCalibration& calibration,
  const Eigen::Quaterniond& q_world_barrel)
{
  for (const auto& armor : observations) {
    if (!isFilterInputArmor(armor)) {
      continue;
    }

    const auto image_points = solver.reproject_armor(
      armor.xyz_in_world, armor.ypr_in_world[0], armor.type, armor.name);
    if (image_points.size() != armor.points.size()) {
      continue;
    }
    for (std::size_t index = 0; index < image_points.size(); ++index) {
      cv::line(
        image, toPixel(image_points[index]),
        toPixel(image_points[(index + 1) % image_points.size()]),
        {0, 255, 0}, 2, cv::LINE_AA);
    }

    // armorPoints 使用局部 x=0 的 y-z 平面，因此局部 +x 是装甲板法向；
    // 它在世界系中的方向正是 yaw 所表示的朝向。
    const double pitch = L3Estimation::armorPitchOf(armor.name);
    const double yaw = armor.ypr_in_world[0];
    const Eigen::Vector3d normal_in_world{
      std::cos(yaw) * std::cos(pitch),
      std::sin(yaw) * std::cos(pitch),
      -std::sin(pitch)};
    constexpr double kArrowLengthMeters = 0.16;
    const auto arrow_start = projectWorldPoint(
      armor.xyz_in_world, calibration, q_world_barrel);
    const auto arrow_end = projectWorldPoint(
      armor.xyz_in_world + kArrowLengthMeters * normal_in_world,
      calibration, q_world_barrel);
    if (arrow_start && arrow_end && image_points.size() == 4) {
      // 透视投影不保持垂直关系。为了让图像上的箭头直观看起来垂直于
      // 装甲板，使用投影后长边的二维垂线；三维法向投影只用于决定正负方向。
      const cv::Point2f long_edge =
        (image_points[1] - image_points[0]) +
        (image_points[2] - image_points[3]);
      const double long_edge_length =
        std::hypot(long_edge.x, long_edge.y);
      if (long_edge_length > 1e-3) {
        cv::Point2f perpendicular{
          static_cast<float>(-long_edge.y / long_edge_length),
          static_cast<float>(long_edge.x / long_edge_length)};
        const cv::Point2f physical_direction =
          *arrow_end - *arrow_start;
        if (perpendicular.x * physical_direction.x +
              perpendicular.y * physical_direction.y < 0.0F) {
          perpendicular *= -1.0F;
        }

        const double short_edge_length =
          0.5 * (cv::norm(image_points[3] - image_points[0]) +
                 cv::norm(image_points[2] - image_points[1]));
        const double arrow_length =
          std::clamp(0.8 * short_edge_length, 12.0, 64.0);
        const cv::Point2f arrow_tip =
          *arrow_start + perpendicular * static_cast<float>(arrow_length);
        cv::arrowedLine(
          image, toPixel(*arrow_start), toPixel(arrow_tip),
          {0, 255, 0}, 2, cv::LINE_AA, 0, 0.25);
      }
    }
  }
}

}  // namespace L6Telemetry
