#include "l2_estimation/armor/armor_observation.hpp"
#include "l2_estimation/armor/eskf_target.hpp"
#include "l3_planning/planner.hpp"
#include "l3_planning/planner_config.hpp"
#include "l4_control/controller.hpp"
#include "l4_control/fire_decision.hpp"
#include "l5_telemetry/math.hpp"
#include "runtime/auto_aim_config.hpp"
#include "runtime/l4_target_adapter.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <opencv2/core.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

void expect(bool condition, const std::string& message)
{
  if (!condition) {
    throw std::runtime_error("FAILED: " + message);
  }
}

Clock::time_point addSeconds(Clock::time_point base, double seconds)
{
  return base + std::chrono::duration_cast<Clock::duration>(
                  std::chrono::duration<double>(seconds));
}

L3Estimation::EskfTarget makeSyntheticTarget(
  double x, double vyaw, double radius, double yaw,
  double height_offset, const Eigen::Vector3d& velocity,
  Clock::time_point timestamp)
{
  // 合成构造的时间起点是 TimePoint{}，predict(timestamp) 需要非负增量。
  // 为保持在给定 timestamp 处恰好位于 (x, 0, 0) 与 yaw，直接把时间基准取为 TimePoint{} + dt。
  L3Estimation::EskfTarget target(
    L3Estimation::ArmorName::Infantry3, x, vyaw, radius, yaw, height_offset, velocity);
  if (timestamp > L3Estimation::TimePoint{}) {
    // 静止或仅对齐时间戳时，反推回 t=0 再前推至 timestamp，确保在 timestamp 处于精确位姿。
    const double dt = std::chrono::duration<double>(timestamp - L3Estimation::TimePoint{}).count();
    L3Estimation::EskfTarget aligned(
      L3Estimation::ArmorName::Infantry3,
      x - velocity.x() * dt,
      vyaw,
      radius,
      L6Telemetry::limit_rad(yaw - vyaw * dt),
      height_offset,
      velocity);
    // 若存在 y/z 初速，避免改变 x-only 便捷构造的 y/z 原点，直接用零时刻基准。
    if (std::abs(velocity.y()) < 1e-12 && std::abs(velocity.z()) < 1e-12) {
      aligned.predict(timestamp);
      return aligned;
    }
  }
  return target;
}

void testConfigLoadingAndOverrides()
{
  // 1) 默认 mode=1 时不触发 heavy 覆写。
  const auto cfg_default = runtime::loadAutoAimConfig("config/auto_aim.yaml");
  expect(cfg_default.mode == runtime::AimMode::Armor, "default auto_aim.yaml mode must be 1");
  expect(runtime::isArmorMode(runtime::AimMode::Armor), "Armor must satisfy isArmorMode");
  expect(runtime::isArmorMode(runtime::AimMode::HeavyArmor), "HeavyArmor must satisfy isArmorMode");
  expect(!runtime::isArmorMode(runtime::AimMode::SmallRune), "SmallRune must not satisfy isArmorMode");
  expect(runtime::workMode(runtime::AimMode::HeavyArmor) == L1Sensor::WorkMode::AutoAim,
         "HeavyArmor must map to WorkMode::AutoAim");

  auto tuning_mode1 = L4Planning::loadPlannerTuning("config/planner_config.yaml");
  auto fire_mode1 = cfg_default.fire;
  const double orig_drag = tuning_mode1.planner.quadratic_drag_coefficient;
  const double orig_speed = tuning_mode1.default_bullet_speed;
  runtime::applyHeavyModeOverrides(cfg_default, tuning_mode1, fire_mode1);
  expect(!tuning_mode1.planner.center_aim.enable, "mode=1 must not enable center_aim");
  expect(std::abs(tuning_mode1.planner.bullet_diameter) < 1e-9, "mode=1 bullet_diameter must remain 0");
  expect(std::abs(tuning_mode1.planner.quadratic_drag_coefficient - orig_drag) < 1e-9,
         "mode=1 must preserve planner drag");
  expect(std::abs(tuning_mode1.default_bullet_speed - orig_speed) < 1e-9,
         "mode=1 must preserve default speed");

  // 2) 写一份临时 mode: 4 YAML，验证解析与覆写。
  const auto tmp_path = std::filesystem::temp_directory_path() / "heavy_mode_smoke_test.yaml";
  {
    std::ofstream out(tmp_path);
    out << "mode: 4\n"
        << "heavy:\n"
        << "  center_aim:\n"
        << "    enter_spin_rps: 0.15\n"
        << "    exit_spin_rps: 0.12\n"
        << "    max_center_angle_deg: 11.5\n"
        << "    use_ballistic_plate_hit_gate: true\n"
        << "    settle_yaw_deg: 1.2\n"
        << "    settle_pitch_deg: 1.3\n"
        << "    lock_stable_frames: 2\n"
        << "  ballistic:\n"
        << "    bullet_diameter_m: 0.042\n"
        << "    quadratic_drag_coefficient_per_m: 0.00886\n"
        << "    default_bullet_speed_mps: 15.5\n"
        << "    min_bullet_speed_mps: 10.0\n"
        << "    max_bullet_speed_mps: 19.0\n"
        << "    speed_outlier_jump_mps: 2.5\n"
        << "    speed_filter_window: 3\n"
        << "    muzzle_offset_barrel_m: [0.12, 0.0, 0.02]\n"
        << "  latency:\n"
        << "    fire_delay_s: 0.095\n"
        << "  mpc:\n"
        << "    enable: false\n"
        << "    yaw_min_acceleration_rad_s2: -22.0\n"
        << "    yaw_max_acceleration_rad_s2: 22.0\n"
        << "    pitch_min_acceleration_rad_s2: -35.0\n"
        << "    pitch_max_acceleration_rad_s2: 35.0\n"
        << "  fire:\n"
        << "    stop_fire_on_temp_lost: true\n"
        << "    stop_fire_on_aim_error: true\n"
        << "    hit_margin_ratio: 0.85\n"
        << "    bullet_radius_margin_scale: 1.0\n"
        << "    min_yaw_tolerance_deg: 1.1\n"
        << "    min_pitch_tolerance_deg: 1.2\n"
        << "fire:\n"
        << "  shoot_enable: true\n";
  }
  const auto cfg_heavy = runtime::loadAutoAimConfig(tmp_path.string());
  std::filesystem::remove(tmp_path);

  expect(cfg_heavy.mode == runtime::AimMode::HeavyArmor, "parsed mode must be HeavyArmor (4)");
  auto tuning_heavy = L4Planning::loadPlannerTuning("config/planner_config.yaml");
  auto fire_heavy = cfg_heavy.fire;
  runtime::applyHeavyModeOverrides(cfg_heavy, tuning_heavy, fire_heavy);

  expect(tuning_heavy.planner.center_aim.enable, "mode=4 must enable center_aim");
  expect(std::abs(tuning_heavy.planner.center_aim.enter_spin_rps - 0.15) < 1e-9,
         "center_aim enter_spin_rps mismatch");
  expect(std::abs(tuning_heavy.planner.center_aim.exit_spin_rps - 0.12) < 1e-9,
         "center_aim exit_spin_rps mismatch");
  expect(!tuning_heavy.planner.in_plate_aim.enable, "mode=4 must disable in_plate_aim");
  expect(!tuning_heavy.planner.enable_mpc, "mode=4 heavy.mpc.enable=false must apply");
  expect(std::abs(tuning_heavy.planner.bullet_diameter - 0.042) < 1e-9, "bullet_diameter must be 0.042");
  expect(std::abs(tuning_heavy.planner.quadratic_drag_coefficient - 0.00886) < 1e-9, "drag cq mismatch");
  expect(std::abs(tuning_heavy.default_bullet_speed - 15.5) < 1e-9, "default bullet speed mismatch");
  expect(tuning_heavy.bullet_speed_filter.window_size == 3, "bullet speed window mismatch");
  expect(std::abs(tuning_heavy.latency.high_speed_fire_delay - 0.095) < 1e-9
         && std::abs(tuning_heavy.latency.low_speed_fire_delay - 0.095) < 1e-9,
         "heavy fire_delay_s must override both high and low delay");
  expect(std::abs(tuning_heavy.planner.muzzle_offset_barrel.x() - 0.12) < 1e-9, "muzzle offset x mismatch");
  expect(fire_heavy.shoot_enable, "top-level fire.shoot_enable must be preserved");
  expect(fire_heavy.stop_fire_on_aim_error, "heavy stop_fire_on_aim_error must apply");
  expect(fire_heavy.use_ballistic_plate_hit_gate, "heavy ballistic plate hit gate must apply");
  expect(std::abs(fire_heavy.bullet_diameter - 0.042) < 1e-9, "fire bullet_diameter mismatch");

  // 3) 非法 mode=5 与非法 heavy 参数均须抛异常。
  const auto bad_path = std::filesystem::temp_directory_path() / "heavy_mode_bad_test.yaml";
  {
    std::ofstream out(bad_path);
    out << "mode: 5\n";
  }
  bool threw = false;
  try {
    (void)runtime::loadAutoAimConfig(bad_path.string());
  } catch (const std::exception&) {
    threw = true;
  }
  std::filesystem::remove(bad_path);
  expect(threw, "mode=5 must throw");

  auto bad_cfg = cfg_heavy;
  bad_cfg.heavy.min_bullet_speed_mps = 25.0;
  bad_cfg.heavy.max_bullet_speed_mps = 15.0;
  auto bad_tuning = L4Planning::loadPlannerTuning("config/planner_config.yaml");
  auto bad_fire = bad_cfg.fire;
  bool threw_override = false;
  try {
    runtime::applyHeavyModeOverrides(bad_cfg, bad_tuning, bad_fire);
  } catch (const std::exception&) {
    threw_override = true;
  }
  expect(threw_override, "invalid heavy speed range must throw");

  auto bad_hyst_cfg = cfg_heavy;
  bad_hyst_cfg.heavy.center_aim.enter_spin_rps = 0.10;
  bad_hyst_cfg.heavy.center_aim.exit_spin_rps = 0.15;
  auto bad_hyst_tuning = L4Planning::loadPlannerTuning("config/planner_config.yaml");
  auto bad_hyst_fire = bad_hyst_cfg.fire;
  bool threw_hyst = false;
  try {
    runtime::applyHeavyModeOverrides(bad_hyst_cfg, bad_hyst_tuning, bad_hyst_fire);
  } catch (const std::exception&) {
    threw_hyst = true;
  }
  expect(threw_hyst, "exit_spin_rps > enter_spin_rps must throw");
}

void testLowSpeedFollowAndHysteresisSwitching()
{
  auto cfg = runtime::loadAutoAimConfig("config/auto_aim.yaml");
  cfg.mode = runtime::AimMode::HeavyArmor;
  cfg.fire.shoot_enable = true;

  auto tuning = L4Planning::loadPlannerTuning("config/planner_config.yaml");
  auto fire_cfg = cfg.fire;
  runtime::applyHeavyModeOverrides(cfg, tuning, fire_cfg);

  const Clock::time_point t0 = addSeconds(Clock::time_point{}, 1.0);
  constexpr double kTwoPi = 2.0 * std::numbers::pi;

  // 场景 A：静止车辆斜停 45°（yaw_rate = 0 < 0.15 r/s）。
  // 要求：退出锁心、主动追踪 45° 偏置的装甲板（yaw != 0），对准后持续置 shoot=1。
  {
    L4Planning::Planner planner(tuning.planner);
    L4Planning::PlannerContext ctx;
    ctx.config = tuning.planner;
    ctx.latency = tuning.latency;
    ctx.armor_score_weights = tuning.armor_score_weights;
    ctx.facing_angle_good = tuning.facing_angle_good;
    ctx.facing_angle_bad = tuning.facing_angle_bad;

    L5Control::Controller controller(fire_cfg, 10.0 * std::numbers::pi / 180.0);

    double gun_yaw = 0.0;
    double gun_pitch = 0.06;
    int shoot_frames = 0;
    for (int step = 0; step < 8; ++step) {
      const auto t = addSeconds(t0, step * 0.01);
      auto target = makeSyntheticTarget(
        3.5, 0.0, 0.26, std::numbers::pi / 4.0, 0.0, Eigen::Vector3d::Zero(), t);

      L1Sensor::RobotState robot;
      robot.timestamp = t;
      robot.bullet_speed = tuning.default_bullet_speed;
      robot.rpy.yaw = gun_yaw;
      robot.rpy.pitch = -gun_pitch;

      ctx.planning_time = t;
      const auto plan = planner.plan(runtime::toL4TargetState(target), robot, ctx);
      expect(plan.valid && !plan.center_aim_active,
             "stationary 45deg target must actively follow armor (center_aim_active=false)");
      // 0 号板在 45° 时位于 (3.5 - 0.26*cos45°, -0.26*sin45°)，偏角约 -0.055 rad，绝非 0！
      expect(std::abs(plan.yaw) > 0.04,
             "stationary 45deg target must track armor plate rather than center yaw=0");
      expect((plan.aim_point_world - plan.armor_center_world).norm() < 1e-4,
             "follow-armor sub-mode must aim at actual armor center");

      gun_yaw = plan.yaw;
      gun_pitch = plan.pitch;
      const Eigen::Quaterniond actual_pose = L6Telemetry::rpyToQuaternion(0.0, -gun_pitch, gun_yaw);
      const auto cmd = controller.update(
        target, L3Estimation::TrackState::Tracking, plan, actual_pose, true, false);
      expect(cmd.has_value(), "controller must output command");
      if (cmd->shoot) {
        ++shoot_frames;
      }
    }
    expect(shoot_frames >= 4, "stationary 45deg target must lock armor and continuously assert shoot=1");
  }

  // 场景 B：低速旋转（0.10 r/s < 0.15 r/s）与纯平移不旋转（vy=2.5 m/s, yaw_rate=0）均须主动跟板；
  // 随后加速至 0.20 r/s 切入锁心，减速到滞回带 0.13 r/s 保持锁心，降至 0.10 r/s 退回跟板。
  {
    L4Planning::Planner planner(tuning.planner);
    L4Planning::PlannerContext ctx;
    ctx.config = tuning.planner;
    ctx.latency = tuning.latency;
    ctx.armor_score_weights = tuning.armor_score_weights;
    ctx.facing_angle_good = tuning.facing_angle_good;
    ctx.facing_angle_bad = tuning.facing_angle_bad;

    const auto runStep = [&](int step, double spin_rps, double vy) {
      const auto t = addSeconds(t0, step * 0.01);
      L3Estimation::EskfTarget target(
        L3Estimation::ArmorName::Infantry3, 3.5, spin_rps * kTwoPi, 0.26, 0.4, 0.0,
        Eigen::Vector3d{0.0, vy, 0.0});
      target.predict(addSeconds(Clock::time_point{}, 0.01 * (step + 1)));
      L1Sensor::RobotState robot;
      robot.timestamp = target.t();
      robot.bullet_speed = tuning.default_bullet_speed;
      robot.rpy.yaw = 0.0;
      robot.rpy.pitch = -0.06;
      ctx.planning_time = target.t();
      return planner.plan(runtime::toL4TargetState(target), robot, ctx);
    };

    // 1) 低速 0.10 r/s -> 主动跟板
    const auto p_slow = runStep(0, 0.10, 0.0);
    expect(p_slow.valid && !p_slow.center_aim_active, "0.10 r/s (<0.15) must stay in follow-armor");

    // 2) 高速纯平移但不自转 -> 仍主动跟板（不因平移视线角速度误切锁心）
    const auto p_trans = runStep(1, 0.0, 2.5);
    expect(p_trans.valid && !p_trans.center_aim_active,
           "fast translating non-spinning target must stay in follow-armor");
    expect(p_trans.yaw_rate > 0.2, "follow-armor on translating target must output positive yaw_rate");

    // 3) 达到 0.15 r/s -> 切入锁心等板
    const auto p_enter = runStep(2, 0.15, 0.0);
    expect(p_enter.valid && p_enter.center_aim_active, "0.15 r/s must enter center-aim");

    // 4) 处于滞回区间 0.13 r/s（0.12 <= 0.13 < 0.15）-> 维持锁心不抖动
    const auto p_hyst = runStep(3, 0.13, 0.0);
    expect(p_hyst.valid && p_hyst.center_aim_active, "0.13 r/s in hysteresis band must stay center-aim");

    // 5) 低于 0.12 r/s（0.10 r/s）-> 退回主动追踪装甲板
    const auto p_exit = runStep(4, 0.10, 0.0);
    expect(p_exit.valid && !p_exit.center_aim_active, "0.10 r/s (<0.12) must exit back to follow-armor");
  }
}

void testSpinningVehicleEndToEndWithEskf()
{
  using namespace L3Estimation;
  namespace VM = VehicleModel;

  auto cfg = runtime::loadAutoAimConfig("config/auto_aim.yaml");
  cfg.mode = runtime::AimMode::HeavyArmor;
  cfg.fire.shoot_enable = true;

  auto tuning = L4Planning::loadPlannerTuning("config/planner_config.yaml");
  auto fire_cfg = cfg.fire;
  runtime::applyHeavyModeOverrides(cfg, tuning, fire_cfg);

  // 通过真实 IESKF 预热收敛一辆高速旋转的四板车（含不同高度板），
  // 完整验证 L3 -> L4 重装锁心等板 -> L5 42mm 三维求交开火闭环。
  EskfTarget::State truth = EskfTarget::State::Zero();
  truth[VM::idx::CX] = 3.5;
  truth[VM::idx::CY] = 0.0;
  truth[VM::idx::CZ] = 0.1;
  truth[VM::idx::ROT_Z] = 0.2;
  truth[VM::idx::VYAW] = 4.5;  // 4.5 rad/s 小陀螺
  truth[VM::idx::LOG_R1] = std::log(0.26);
  truth[VM::idx::LOG_R2] = std::log(0.26);
  truth[VM::idx::HEIGHT] = 0.05;
  truth[VM::idx::HEIGHT2] = 0.0;
  truth[VM::idx::HEIGHT3] = 0.05;

  ObsContext obs_ctx;
  obs_ctx.name = ArmorName::Infantry3;
  obs_ctx.camera_matrix = (cv::Mat_<double>(3, 3) << 1200, 0, 720, 0, 1200, 540, 0, 0, 1);
  obs_ctx.distortion_coefficients = cv::Mat::zeros(1, 5, CV_64F);
  obs_ctx.camera_in_world.linear() << 0, 0, 1, -1, 0, 0, 0, -1, 0;

  Armor seed;
  seed.name = obs_ctx.name;
  seed.xyz_in_world = VM::armorPose<double>(truth.data(), 0, 4, obs_ctx.name).translation();
  seed.ypr_in_world[0] = truth[VM::idx::ROT_Z];

  EskfTargetConfig eskf_cfg;
  eskf_cfg.robust_corners = false;
  eskf_cfg.sigma_min_px = 0.5;
  eskf_cfg.sigma_along_by_length = 0.0;
  eskf_cfg.sigma_perp_by_length = 0.0;
  eskf_cfg.iteration_num = 2;

  auto time = TimePoint{};
  EskfTarget target;
  target.reset(seed, eskf_cfg, time);

  // 先预热 200 帧（2 秒，旋转超过 1 整圈）让四块板高度和转速全部收敛。
  for (int frame = 0; frame < 200; ++frame) {
    EskfTarget::State next;
    VM::Motion{.dt = 0.01, .name = obs_ctx.name}(truth.data(), next.data());
    truth = next;
    time += std::chrono::milliseconds(10);
    target.predictEkf(time);
    std::vector<MatchedArmor> observed;
    for (int id = 0; id < 4; ++id) {
      const auto pose = VM::armorPose<double>(truth.data(), id, 4, obs_ctx.name);
      if (pose.linear().col(0).dot(pose.translation().normalized()) < 0.45) {
        continue;
      }
      const auto left = obs_ctx.project(id, true, truth);
      const auto right = obs_ctx.project(id, false, truth);
      Armor armor;
      armor.name = obs_ctx.name;
      armor.points = {left.first, right.first, right.second, left.second};
      observed.emplace_back(id, armor);
    }
    if (!observed.empty()) {
      target.update(observed, time, obs_ctx);
    }
  }

  L4Planning::Planner planner(tuning.planner);
  L4Planning::PlannerContext ctx;
  ctx.config = tuning.planner;
  ctx.latency = tuning.latency;
  ctx.armor_score_weights = tuning.armor_score_weights;
  ctx.facing_angle_good = tuning.facing_angle_good;
  ctx.facing_angle_bad = tuning.facing_angle_bad;
  L5Control::Controller controller(fire_cfg, 10.0 * std::numbers::pi / 180.0);

  double gun_yaw = 0.0;
  double gun_pitch = 0.08;
  bool locked_once = false;
  int shoot_count = 0;
  int hold_count = 0;
  int prev_armor_id = -1;
  int armor_rotations = 0;
  double max_abs_yaw_rad = 0.0;

  // 再运行 160 帧（1.6 秒，覆盖 > 1 整圈旋转与多轮高低板交替）。
  for (int step = 0; step < 160; ++step) {
    EskfTarget::State next;
    VM::Motion{.dt = 0.01, .name = obs_ctx.name}(truth.data(), next.data());
    truth = next;
    time += std::chrono::milliseconds(10);
    target.predictEkf(time);
    std::vector<MatchedArmor> observed;
    for (int id = 0; id < 4; ++id) {
      const auto pose = VM::armorPose<double>(truth.data(), id, 4, obs_ctx.name);
      if (pose.linear().col(0).dot(pose.translation().normalized()) < 0.45) {
        continue;
      }
      const auto left = obs_ctx.project(id, true, truth);
      const auto right = obs_ctx.project(id, false, truth);
      Armor armor;
      armor.name = obs_ctx.name;
      armor.points = {left.first, right.first, right.second, left.second};
      observed.emplace_back(id, armor);
    }
    if (!observed.empty()) {
      target.update(observed, time, obs_ctx);
    }

    L1Sensor::RobotState robot;
    robot.timestamp = time;
    robot.bullet_speed = tuning.default_bullet_speed;
    robot.rpy.yaw = gun_yaw;
    robot.rpy.pitch = -gun_pitch;

    ctx.planning_time = time;
    const auto plan = planner.plan(runtime::toL4TargetState(target), robot, ctx);
    expect(plan.valid && plan.center_aim_active, "spinning ESKF plan must stay valid");
    max_abs_yaw_rad = std::max(max_abs_yaw_rad, std::abs(plan.yaw));

    if (prev_armor_id >= 0 && plan.armor_id != prev_armor_id) {
      ++armor_rotations;
    }
    prev_armor_id = plan.armor_id;

    if (plan.tracked_phase == L4Planning::ArmorTrackingPhase::Tracking) {
      locked_once = true;
    } else if (locked_once) {
      throw std::runtime_error("FAILED: center-aim dropped out of Tracking during armor rotation");
    }

    gun_yaw = plan.yaw;
    gun_pitch = plan.pitch;

    // 刻意传 compute_hit_diagnostics=false，验证实机无叠加层时仍强制运行真实三维求交门控！
    const Eigen::Quaterniond actual_pose = L6Telemetry::rpyToQuaternion(0.0, -gun_pitch, gun_yaw);
    const auto cmd = controller.update(
      target, L3Estimation::TrackState::Tracking, plan, actual_pose, true, false);
    expect(cmd.has_value(), "spinning command missing");
    if (locked_once) {
      if (cmd->shoot) {
        ++shoot_count;
        expect(controller.lastDecision().hit_inside_plate,
               "every heavy shot must pass real ballistic plate hit check");
      } else {
        ++hold_count;
      }
    }
  }

  // 整个高速小陀螺期间，云台 yaw 必须始终紧贴车心方向（< 0.5°），绝不左右跟着装甲板摆动！
  expect(max_abs_yaw_rad < 0.5 * std::numbers::pi / 180.0,
         "spinning vehicle yaw drifted away from vehicle center: " + std::to_string(max_abs_yaw_rad));
  expect(locked_once, "center-aim must reach Tracking phase");
  expect(armor_rotations >= 4, "spinning test must cycle through multiple armors");
  expect(shoot_count >= 15, "spinning test must fire when armors sweep across center");
  expect(hold_count >= 70, "spinning test must withhold fire during gaps between armors");
}

void test42mmDiameterAndMpcCenterAim()
{
  auto cfg = runtime::loadAutoAimConfig("config/auto_aim.yaml");
  cfg.mode = runtime::AimMode::HeavyArmor;
  cfg.fire.shoot_enable = true;

  auto tuning = L4Planning::loadPlannerTuning("config/planner_config.yaml");
  auto fire_cfg = cfg.fire;
  runtime::applyHeavyModeOverrides(cfg, tuning, fire_cfg);

  const Clock::time_point t0 = addSeconds(Clock::time_point{}, 1.0);

  // 1) 验证 42mm 弹径有效受击面扣减（此处将转速阈值置 0 以静态复现 10.0° 锁心擦边工况）：
  // 小装甲板宽 0.135m，hit_margin_ratio=0.85 -> 半宽 57.375mm；
  // 扣减 42mm 弹丸半径 21mm 后有效半宽 = 36.375mm。
  // 让 0 号装甲板偏转 10.0°（r=0.26 -> 横向偏移约 45.1mm）：
  //   - 在 42mm 大弹丸口径（36.375mm）下必须因 PlateHitMiss 禁火；
  //   - 在 0mm 质点口径（57.375mm）下应允许命中。
  {
    auto forced_center_tuning = tuning;
    forced_center_tuning.planner.center_aim.enter_spin_rps = 0.0;
    forced_center_tuning.planner.center_aim.exit_spin_rps = 0.0;
    L4Planning::Planner planner42(forced_center_tuning.planner);
    L4Planning::PlannerContext ctx;
    ctx.config = forced_center_tuning.planner;
    ctx.latency = forced_center_tuning.latency;
    ctx.armor_score_weights = forced_center_tuning.armor_score_weights;
    ctx.facing_angle_good = forced_center_tuning.facing_angle_good;
    ctx.facing_angle_bad = forced_center_tuning.facing_angle_bad;

    const double offset_rad = 10.0 * std::numbers::pi / 180.0;
    double gun_yaw = 0.0;
    double gun_pitch = 0.06;
    L4Planning::AimPlan plan42;
    L3Estimation::EskfTarget target = makeSyntheticTarget(
      3.5, 0.0, 0.26, offset_rad, 0.0, Eigen::Vector3d::Zero(), t0);
    for (int step = 0; step < 4; ++step) {
      const auto t = addSeconds(t0, step * 0.01);
      target = makeSyntheticTarget(
        3.5, 0.0, 0.26, offset_rad, 0.0, Eigen::Vector3d::Zero(), t);
      L1Sensor::RobotState robot;
      robot.timestamp = t;
      robot.bullet_speed = tuning.default_bullet_speed;
      robot.rpy.yaw = gun_yaw;
      robot.rpy.pitch = -gun_pitch;
      ctx.planning_time = t;
      plan42 = planner42.plan(runtime::toL4TargetState(target), robot, ctx);
      gun_yaw = plan42.yaw;
      gun_pitch = plan42.pitch;
    }
    expect(plan42.valid && plan42.within_firing_window,
           "10.0 deg should pass L4 12 deg center angle window");
    expect(std::abs(plan42.hit_half_width - (0.5 * 0.135 * 0.85 - 0.021)) < 1e-6,
           "plan.hit_half_width must deduct 21mm radius for 42mm bullet");

    const Eigen::Quaterniond actual_pose = L6Telemetry::rpyToQuaternion(0.0, -gun_pitch, gun_yaw);
    L5Control::Controller ctrl42(fire_cfg, 10.0 * std::numbers::pi / 180.0);
    const auto cmd42 = ctrl42.update(
      target, L3Estimation::TrackState::Tracking, plan42, actual_pose, true, false);
    expect(cmd42.has_value() && !cmd42->shoot, "42mm bullet must reject edge grazing at 10.0 deg");
    const auto& reasons42 = ctrl42.lastDecision().reasons;
    expect(std::find(reasons42.begin(), reasons42.end(), L5Control::RejectReason::PlateHitMiss)
             != reasons42.end(),
           "42mm edge miss must record RejectReason::PlateHitMiss");

    // 同一偏角换用 0mm 质点配置应允许命中：
    auto tuning0 = forced_center_tuning;
    tuning0.planner.bullet_diameter = 0.0;
    auto fire_cfg0 = fire_cfg;
    fire_cfg0.bullet_diameter = 0.0;
    L4Planning::Planner planner0(tuning0.planner);
    ctx.config = tuning0.planner;
    L4Planning::AimPlan plan0;
    for (int step = 0; step < 4; ++step) {
      const auto t = addSeconds(t0, step * 0.01);
      target = makeSyntheticTarget(
        3.5, 0.0, 0.26, offset_rad, 0.0, Eigen::Vector3d::Zero(), t);
      L1Sensor::RobotState robot;
      robot.timestamp = t;
      robot.bullet_speed = tuning0.default_bullet_speed;
      robot.rpy.yaw = gun_yaw;
      robot.rpy.pitch = -gun_pitch;
      ctx.planning_time = t;
      plan0 = planner0.plan(runtime::toL4TargetState(target), robot, ctx);
      gun_yaw = plan0.yaw;
      gun_pitch = plan0.pitch;
    }
    L5Control::Controller ctrl0(fire_cfg0, 10.0 * std::numbers::pi / 180.0);
    const auto cmd0 = ctrl0.update(
      target, L3Estimation::TrackState::Tracking, plan0, actual_pose, true, false);
    expect(cmd0.has_value() && cmd0->shoot,
           "0mm point projectile should still hit inside 57.4mm half-width at 10.0 deg");
  }

  // 2) 验证平移目标前馈角速度 + 开启 heavy.mpc 时同样沿车心轨迹平滑跟踪（不跟板摆动）。
  {
    auto mpc_tuning = tuning;
    mpc_tuning.planner.enable_mpc = true;
    L4Planning::Planner planner(mpc_tuning.planner);
    L4Planning::PlannerContext ctx;
    ctx.config = mpc_tuning.planner;
    ctx.latency = mpc_tuning.latency;
    ctx.armor_score_weights = mpc_tuning.armor_score_weights;
    ctx.facing_angle_good = mpc_tuning.facing_angle_good;
    ctx.facing_angle_bad = mpc_tuning.facing_angle_bad;

    // 非零时间戳车心从 (4.0, 0, 0) 以 vy = +1.2 m/s 平移并以 4.0 rad/s 旋转。
    L3Estimation::EskfTarget target(
      L3Estimation::ArmorName::Infantry3, 4.0, 4.0, 0.26, 0.5, 0.05,
      Eigen::Vector3d{0.0, 1.2, 0.0});
    target.predict(addSeconds(Clock::time_point{}, 0.1));
    L1Sensor::RobotState robot;
    robot.timestamp = target.t();
    robot.bullet_speed = mpc_tuning.default_bullet_speed;
    robot.rpy.yaw = 0.05;
    robot.rpy.pitch = -0.08;
    ctx.planning_time = target.t();

    const auto plan = planner.plan(runtime::toL4TargetState(target), robot, ctx);
    expect(plan.valid && plan.center_aim_active && plan.using_MPC,
           "heavy mode with MPC enabled must produce valid MPC center-aim plan (valid="
             + std::to_string(plan.valid) + ", mpc=" + std::to_string(plan.using_MPC) + ")");
    const double expected_center_yaw =
      std::atan2(plan.vehicle_center_world.y(), plan.vehicle_center_world.x());
    expect(std::abs(L6Telemetry::limit_rad(plan.yaw - expected_center_yaw)) < 0.02,
           "heavy MPC yaw must follow translating vehicle center rather than swinging to side plate");
    expect(plan.yaw_rate > 0.05,
           "translating target (vy=+1.2) must produce positive yaw_rate feedforward");
  }
}

}  // namespace

int main()
{
  try {
    testConfigLoadingAndOverrides();
    testLowSpeedFollowAndHysteresisSwitching();
    testSpinningVehicleEndToEndWithEskf();
    test42mmDiameterAndMpcCenterAim();
    std::cout << "heavy_mode_smoke passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
