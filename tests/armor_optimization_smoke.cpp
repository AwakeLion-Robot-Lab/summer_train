#include "l1_perception/armor/armor_refiner.hpp"
#include "l2_estimation/armor/eskf_target.hpp"
#include "l2_estimation/armor/track_roi.hpp"
#include "l3_planning/ballistic_solver.hpp"
#include "l3_planning/bullet_speed_estimator.hpp"
#include "l3_planning/in_plate_aim.hpp"
#include "l3_planning/planner.hpp"
#include "l3_planning/planner_config.hpp"
#include "l3_planning/predictor.hpp"
#include "l3_planning/tiny_mpc.hpp"
#include "l4_control/controller.hpp"
#include "l4_control/fire_decision.hpp"
#include "l5_telemetry/math.hpp"
#include "l5_telemetry/so3.hpp"
#include "sensor/serial/serial_worker.hpp"

#include <ceres/jet.h>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <numbers>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

void expect(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error("FAILED: " + message);
  }
}

void testSo3LogNearPi() {
  using Jet = ceres::Jet<double, 3>;
  const std::vector<Eigen::Vector3d> axes = {
    Eigen::Vector3d(0.0, 0.0, 1.0),
    Eigen::Vector3d(0.0, 0.0, -1.0),
    Eigen::Vector3d(1.0, 0.0, 0.0),
    Eigen::Vector3d(1.0, -2.0, 3.0).normalized(),
  };
  const std::vector<double> angles = {
    0.0,
    1e-8,
    0.5,
    0.5 * std::numbers::pi,
    std::numbers::pi - 1e-4,
    std::numbers::pi - 1e-6,
    std::numbers::pi - 1e-8,
    std::numbers::pi - 1e-12,
    std::numbers::pi,
  };

  for (const Eigen::Vector3d& axis : axes) {
    for (const double angle : angles) {
      const Eigen::Vector3d phi = axis * angle;
      const Eigen::Matrix3d R = L6Telemetry::so3Exp<double>(phi);
      const Eigen::Vector3d recovered = L6Telemetry::so3Log<double>(R);
      expect(recovered.allFinite(), "so3Log double non-finite");
      expect(recovered.norm() <= std::numbers::pi + 1e-9, "so3Log norm > pi");

      const Eigen::Matrix3d R_rec = L6Telemetry::so3Exp<double>(recovered);
      expect((R - R_rec).norm() < 1e-8, "so3Exp(so3Log(R)) mismatch");
      if (angle > 1e-9 && angle < std::numbers::pi - 1e-10) {
        expect((recovered - phi).norm() < 1e-6, "so3Log value mismatch away from pi");
      }

      // Jet Jacobian of so3Log(R * so3Exp(delta)) at delta = 0.
      Eigen::Matrix<Jet, 3, 1> delta_jet;
      for (int i = 0; i < 3; ++i) {
        delta_jet[i] = Jet(0.0, i);
      }
      const Eigen::Matrix<Jet, 3, 3> R_jet =
        R.cast<Jet>() * L6Telemetry::so3Exp<Jet>(delta_jet);
      const Eigen::Matrix<Jet, 3, 1> log_jet = L6Telemetry::so3Log<Jet>(R_jet);
      Eigen::Matrix3d J_ad;
      for (int r = 0; r < 3; ++r) {
        expect(std::isfinite(log_jet[r].a), "so3Log Jet scalar non-finite");
        for (int c = 0; c < 3; ++c) {
          expect(std::isfinite(log_jet[r].v[c]), "so3Log Jet derivative non-finite");
          J_ad(r, c) = log_jet[r].v[c];
        }
      }
      // Compare with analytical right Jacobian inverse at phi (for angle == pi, use axis*pi).
      const double theta = recovered.norm();
      Eigen::Matrix3d J_ref = Eigen::Matrix3d::Identity();
      if (theta > 1e-7) {
        const Eigen::Matrix3d hat = L6Telemetry::so3Hat<double>(recovered);
        const double coef =
          theta > std::numbers::pi - 1e-7
            ? (1.0 / (theta * theta))
            : (1.0 / (theta * theta) -
               (1.0 + std::cos(theta)) / (2.0 * theta * std::sin(theta)));
        J_ref = Eigen::Matrix3d::Identity() + 0.5 * hat + coef * (hat * hat);
      }
      expect((J_ad - J_ref).norm() < 1e-4, "so3Log Jet Jacobian mismatch vs analytical J_r^-1");
    }
  }
}

void testControllerPitchSignAndSafeHold() {
  L5Control::FireConfig fire_cfg{};
  fire_cfg.shoot_enable = false;
  L5Control::Controller controller(fire_cfg, 0.0);

  L4Planning::AimPlan plan;
  plan.valid = true;
  plan.using_MPC = true;
  plan.yaw = 0.2;
  plan.pitch = 0.1;
  L4Planning::AimSample sample;
  sample.yaw = 0.2;
  sample.yaw_rate = 1.5;
  sample.yaw_acceleration = 3.0;
  sample.pitch = 0.1;
  sample.pitch_rate = 0.8;
  sample.pitch_acceleration = -2.0;
  plan.samples.push_back(sample);

  L5Control::FireDecision decision;
  decision.shoot = true;

  const auto cmd = controller.makeCommand(plan, decision);
  expect(cmd.has_value(), "makeCommand returned nullopt");
  expect(std::abs(cmd->yaw - 0.2) < 1e-9, "makeCommand yaw mismatch");
  expect(std::abs(cmd->yaw_velocity - 1.5) < 1e-9, "makeCommand yaw_velocity mismatch");
  expect(std::abs(cmd->yaw_acceleration - 3.0) < 1e-9, "makeCommand yaw_acceleration mismatch");
  expect(std::abs(cmd->pitch - (-0.1)) < 1e-9, "makeCommand pitch sign mismatch");
  expect(std::abs(cmd->pitch_velocity - (-0.8)) < 1e-9, "makeCommand pitch_velocity sign mismatch");
  expect(std::abs(cmd->pitch_acceleration - 2.0) < 1e-9,
         "makeCommand pitch_acceleration sign mismatch");

  // Populate last_command_ through update() and verify safeHold zeroes ff terms.
  L3Estimation::EskfTarget target(L3Estimation::ArmorName::Infantry3, 3.0, 0.0, 0.26);
  const auto updated = controller.update(
    target, L3Estimation::TrackState::Tracking, plan,
    Eigen::Quaterniond::Identity(), true, false);
  expect(updated.has_value(), "controller.update returned nullopt");
  expect(!controller.lastDecision().hit_inside_plate,
         "compute_hit_diagnostics=false should skip diagnostic plate hit");

  const auto hold = controller.safeHold();
  expect(hold.has_value(), "safeHold returned nullopt");
  expect(!hold->shoot, "safeHold must disable shoot");
  expect(hold->yaw_velocity == 0.0 && hold->yaw_acceleration == 0.0,
         "safeHold must zero yaw feedforward");
  expect(hold->pitch_velocity == 0.0 && hold->pitch_acceleration == 0.0,
         "safeHold must zero pitch feedforward");
  expect(std::abs(hold->yaw - updated->yaw) < 1e-9 &&
         std::abs(hold->pitch - updated->pitch) < 1e-9,
         "safeHold must preserve last yaw/pitch");
}

void testRoiPreservesNonSquareRatio() {
  L3Estimation::Roi::Focus focus;
  focus.lost_time = 0.0;
  focus.lost_thres = 0.5;
  const cv::Rect box(600, 480, 120, 90);
  const cv::Size image_size(1440, 1080);
  const double target_ratio = 640.0 / 480.0;

  const cv::Rect roi = L3Estimation::Roi::net(focus, box, image_size, target_ratio);
  const double actual_ratio = static_cast<double>(roi.width) / static_cast<double>(roi.height);
  expect(std::abs(actual_ratio - target_ratio) < 0.08,
         "Roi::net should preserve 4:3 aspect ratio instead of forcing 1:1 square");
}

void testPredictorSingleArmorAndMpcZeroLimits() {
  using Clock = std::chrono::steady_clock;
  const auto t0 = Clock::now();

  L3Estimation::TargetState target;
  target.robot_id = 3;
  target.armor_count = 4;
  target.timestamp = t0;
  target.center = Eigen::Vector3d(3.2, 0.2, 0.1);
  target.velocity = Eigen::Vector3d(0.0, 0.8, 0.0);
  target.yaw = 0.1;
  target.yaw_rate = 4.0;
  target.radius = 0.26;
  target.radius_offset = 0.0;
  target.height_offset = 0.0;

  L4Planning::Predictor predictor;
  L4Planning::PredictionRequest full_req;
  full_req.target = target;
  full_req.target_time = t0 + std::chrono::milliseconds(120);
  const auto full_pred = predictor.predict(full_req);
  expect(full_pred.valid && full_pred.armor_candidates.size() == 4, "full prediction invalid");

  L4Planning::PredictionRequest single_req = full_req;
  single_req.only_armor_id = 2;
  const auto single_pred = predictor.predict(single_req);
  expect(single_pred.valid && single_pred.armor_candidates.size() == 1, "single prediction invalid");
  expect((single_pred.armor_candidates[0].position_world -
          full_pred.armor_candidates[2].position_world).norm() < 1e-12,
         "single-armor position mismatch");
  expect((single_pred.armor_candidates[0].velocity_world -
          full_pred.armor_candidates[2].velocity_world).norm() < 1e-12,
         "single-armor velocity mismatch");

  // Verify MPC succeeds even when uncertainty shrinks aim.limits to (0, 0).
  target.covariance = L3Estimation::StateCovariance::Identity() * 0.05;
  auto tuning = L4Planning::loadPlannerTuning("config/planner_config.yaml");
  tuning.planner.enable_mpc = true;
  tuning.planner.in_plate_aim.enable = true;
  tuning.planner.in_plate_aim.mode = L4Planning::InPlateAimMode::Mpc;

  L4Planning::Planner planner(tuning.planner);
  L4Planning::PlannerContext ctx;
  ctx.config = tuning.planner;
  ctx.latency = tuning.latency;
  ctx.armor_score_weights = tuning.armor_score_weights;
  ctx.facing_angle_good = tuning.facing_angle_good;
  ctx.facing_angle_bad = tuning.facing_angle_bad;
  ctx.planning_time = t0 + std::chrono::milliseconds(10);

  L1Sensor::RobotState robot;
  robot.timestamp = ctx.planning_time;
  robot.bullet_speed = 23.0;
  robot.rpy = {0.0, 0.0, 0.0};

  const auto plan = planner.plan(target, robot, ctx);
  expect(plan.valid, "planner returned invalid plan");
  expect(plan.in_plate_aim.limits.norm() < 1e-9, "expected zero in_plate_aim limits under high covariance");
  expect(plan.using_MPC && plan.mpc_aim_feasible,
         "MPC should stay feasible when aim.limits == (0, 0) and nonlinear hit stays inside effective plate");
}

void drawSyntheticBar(cv::Mat& img, cv::Point2f top, cv::Point2f bottom,
                      L2Perception::ArmorColor color) {
  const cv::Scalar halo =
    color == L2Perception::ArmorColor::Blue ? cv::Scalar(255, 110, 20) : cv::Scalar(20, 110, 255);
  cv::line(img, top, bottom, halo, 5, cv::LINE_AA);
  cv::line(img, top, bottom, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
}

void testColorAwareArmorRefiner() {
  L2Perception::ArmorRefinerConfig cfg{};
  L2Perception::ArmorRefiner refiner(cfg);

  // Case 1: Blue armor surrounded by bright white poster clutter (BGR = 255, 232, 235).
  {
    cv::Mat img(480, 640, CV_8UC3, cv::Scalar(255, 232, 235));
    const cv::Point2f tl(260.0F, 200.0F);
    const cv::Point2f bl(263.0F, 240.0F);
    const cv::Point2f tr(330.0F, 200.0F);
    const cv::Point2f br(333.0F, 240.0F);
    drawSyntheticBar(img, tl, bl, L2Perception::ArmorColor::Blue);
    drawSyntheticBar(img, tr, br, L2Perception::ArmorColor::Blue);

    L2Perception::Armor armor;
    armor.color = L2Perception::ArmorColor::Blue;
    armor.corners = {tl + cv::Point2f(2.2F, -1.5F), tr + cv::Point2f(-2.0F, 1.8F),
                     br + cv::Point2f(1.8F, 1.5F), bl + cv::Point2f(-2.1F, -1.2F)};
    armor.center = {0.0F, 0.0F};

    expect(refiner.detect(armor, img), "Blue refiner failed under white clutter");
    const std::array<cv::Point2f, 4> gt{tl, tr, br, bl};
    for (std::size_t i = 0; i < 4; ++i) {
      expect(cv::norm(armor.corners[i] - gt[i]) < 2.5, "Blue refined corner too far from GT");
    }
    const cv::Point2f expected_center =
      (armor.corners[0] + armor.corners[1] + armor.corners[2] + armor.corners[3]) * 0.25F;
    expect(cv::norm(armor.center - expected_center) < 1e-4, "Refiner did not update armor.center");
  }

  // Case 2: Red armor near top image border (where expanded SP ROI would clip out of frame).
  {
    cv::Mat img(480, 640, CV_8UC3, cv::Scalar(20, 20, 20));
    const cv::Point2f tl(260.0F, 12.0F);
    const cv::Point2f bl(260.0F, 52.0F);
    const cv::Point2f tr(330.0F, 12.0F);
    const cv::Point2f br(330.0F, 52.0F);
    drawSyntheticBar(img, tl, bl, L2Perception::ArmorColor::Red);
    drawSyntheticBar(img, tr, br, L2Perception::ArmorColor::Red);

    L2Perception::Armor armor;
    armor.color = L2Perception::ArmorColor::Red;
    armor.corners = {tl + cv::Point2f(2.0F, 1.0F), tr + cv::Point2f(-2.0F, 1.0F),
                     br + cv::Point2f(-1.5F, -1.0F), bl + cv::Point2f(1.5F, -1.0F)};
    expect(refiner.detect(armor, img), "Red refiner failed near image border");
    const std::array<cv::Point2f, 4> gt{tl, tr, br, bl};
    for (std::size_t i = 0; i < 4; ++i) {
      expect(cv::norm(armor.corners[i] - gt[i]) < 2.5, "Red refined corner too far from GT");
    }
  }
}

void testSerialWorkerEventWakeup() {
  const int master_fd = ::posix_openpt(O_RDWR | O_NOCTTY);
  expect(master_fd >= 0, "posix_openpt failed");
  expect(::grantpt(master_fd) == 0 && ::unlockpt(master_fd) == 0, "grantpt/unlockpt failed");
  const char* slave_name = ::ptsname(master_fd);
  expect(slave_name != nullptr, "ptsname failed");

  L1Sensor::SerialConfig cfg;
  cfg.enable = true;
  cfg.device = slave_name;
  cfg.baud_rate = 115200;
  cfg.tx_rate_hz = 20;  // 50 ms periodic interval; event wakeup must beat this by >10x.
  cfg.command_timeout_ms = 500;
  cfg.read_timeout_ms = 20;

  L1Sensor::SerialWorker worker(cfg);
  expect(worker.start(), "SerialWorker failed to start on PTY");

  // Wait until at least one periodic frame has been written, then wait past min_tx_gap.
  const auto wait_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
  while (worker.sentCommandCount() == 0 && std::chrono::steady_clock::now() < wait_deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  expect(worker.sentCommandCount() > 0, "SerialWorker never sent initial frame");
  std::this_thread::sleep_for(std::chrono::milliseconds(5));

  L1Sensor::SerialCommand cmd{};
  cmd.yaw = 0.25;
  cmd.pitch = -0.1;
  cmd.shoot = false;
  worker.updateCommand(cmd);

  const auto timing_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
  std::optional<L1Sensor::SerialCommandTiming> timing;
  while (std::chrono::steady_clock::now() < timing_deadline) {
    timing = worker.latestCommandTiming();
    if (timing.has_value()) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  worker.stop();
  ::close(master_fd);

  expect(timing.has_value(), "SerialWorker never recorded command timing");
  const double queue_ms =
    std::chrono::duration<double, std::milli>(timing->write_started_at - timing->queued_at).count();
  expect(queue_ms < 8.0, "SerialWorker event wakeup too slow: " + std::to_string(queue_ms) + " ms");
}

void testEskfSnapshotCovariancePropagation() {
  L3Estimation::EskfTarget snap(L3Estimation::ArmorName::Infantry3, 3.0, 4.0, 0.26, 0.2, 0.0,
                                Eigen::Vector3d(0.5, -0.3, 0.0));
  expect(!snap.hasFilter(), "synthetic EskfTarget should be a filter-free snapshot");
  const auto P0 = snap.covariance();
  const double dt = 0.2;
  snap.predict(dt);
  const auto P1 = snap.covariance();
  expect(P1.allFinite(), "propagated snapshot covariance non-finite");
  expect((P1 - P1.transpose()).norm() < 1e-12, "propagated snapshot covariance not symmetric");
  // Identity P0 under F(dt) with position-velocity and rot_z-vyaw couplings gives
  // P1(0,0) = 1 + dt^2, P1(0,1) = dt, P1(6,6) >= 1 + dt^2 (exact SO(3) tangent map).
  expect(std::abs(P1(0, 0) - (P0(0, 0) + dt * dt * P0(1, 1))) < 1e-9,
         "x variance did not propagate by dt^2 * var(vx)");
  expect(std::abs(P1(0, 1) - dt * P0(1, 1)) < 1e-9,
         "x-vx cross covariance mismatch");
  expect(std::abs(P1(2, 2) - (P0(2, 2) + dt * dt * P0(3, 3))) < 1e-9,
         "y variance did not propagate by dt^2 * var(vy)");
  expect(P1(6, 6) > P0(6, 6) + 0.5 * dt * dt * P0(7, 7),
         "rot_z variance did not grow with vyaw variance");
  // Further prediction continues to grow variance monotonically.
  const double prev_x_var = P1(0, 0);
  snap.predict(dt);
  expect(snap.covariance()(0, 0) > prev_x_var + 1e-3,
         "subsequent snapshot prediction did not grow variance");
}

void testPerAxisForeshorteningAndAimMargin() {
  using Clock = std::chrono::steady_clock;
  const auto t0 = Clock::now();

  L4Planning::InPlateAimConfig cfg;
  cfg.enable = true;
  cfg.mode = L4Planning::InPlateAimMode::Mpc;
  cfg.small_width = 0.135;
  cfg.height = 0.125;
  cfg.hit_margin_ratio = 0.6;
  cfg.aim_margin_ratio = 0.55;
  cfg.edge_margin = 0.005;
  cfg.uncertainty_sigma = 2.0;

  const auto makePose = [](double yaw_offset) {
    L4Planning::ArmorPose armor;
    armor.robot_id = 3;
    armor.armor_id = 0;
    armor.position_world = Eigen::Vector3d(3.0, 0.0, 0.0);
    armor.yaw_world = yaw_offset;
    const double pitch = -15.0 * std::numbers::pi / 180.0;
    const Eigen::Matrix3d rz = Eigen::AngleAxisd(armor.yaw_world, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    const Eigen::Matrix3d ry = Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()).toRotationMatrix();
    armor.rotation_world = rz * ry;
    armor.valid = true;
    return armor;
  };

  L4Planning::PredictionResult pred;
  pred.valid = true;
  pred.predicted_vehicle.robot_id = 3;
  pred.predicted_vehicle.armor_count = 4;
  pred.predicted_vehicle.timestamp = t0;
  pred.predicted_vehicle.covariance = L3Estimation::StateCovariance::Zero();
  pred.predicted_vehicle.center = Eigen::Vector3d(3.26, 0.0, 0.0);

  L4Planning::InPlateAimState state;
  state.robot_id = 3;
  state.stable_frames = cfg.warmup_frames;
  const auto head_on = makePose(0.0);
  const auto yawed_45 = makePose(0.25 * std::numbers::pi);
  pred.armor_candidates = {head_on};
  const auto aim0 = L4Planning::queryInPlateAim(pred, head_on, state, t0, 0.0, cfg);
  pred.armor_candidates = {yawed_45};
  const auto aim45 = L4Planning::queryInPlateAim(pred, yawed_45, state, t0, 0.0, cfg);

  expect(aim0.valid && aim45.valid, "queryInPlateAim invalid");
  const double expected_v =
    (0.5 * cfg.height * cfg.aim_margin_ratio - cfg.edge_margin) * std::cos(15.0 * std::numbers::pi / 180.0);
  expect(std::abs(aim0.limits.y() - expected_v) < 1e-6, "head-on vertical limit mismatch");
  expect(std::abs(aim45.limits.y() - aim0.limits.y()) < 1e-6,
         "pure yaw rotation must NOT shrink vertical limit v");
  expect(aim45.limits.x() < 0.75 * aim0.limits.x() && aim45.limits.x() > 0.55 * aim0.limits.x(),
         "45 deg yaw rotation should shrink horizontal limit u by ~cos(45 deg)");

  // Pure depth uncertainty along the line of sight (+X) must NOT shrink ray-plane hit limits!
  pred.predicted_vehicle.covariance = L3Estimation::StateCovariance::Zero();
  pred.predicted_vehicle.covariance(L3Estimation::XC, L3Estimation::XC) = 0.04;  // 200 mm depth std
  pred.armor_candidates = {yawed_45};
  const auto aim45_depth = L4Planning::queryInPlateAim(pred, yawed_45, state, t0, 0.0, cfg);
  expect(aim45_depth.valid && (aim45_depth.limits - aim45.limits).norm() < 1e-6,
         "pure depth-along-ray uncertainty must not shrink in-plate limits");
}

void testClosedLoopMpcRecedingHorizonAndCenteredBackward() {
  using Clock = std::chrono::steady_clock;
  const auto t0 = Clock::now();

  L3Estimation::TargetState target;
  target.robot_id = 3;
  target.armor_count = 4;
  target.timestamp = t0;
  target.center = Eigen::Vector3d(3.0, 0.0, 0.0);
  target.velocity = Eigen::Vector3d::Zero();
  target.yaw = 0.0;
  target.yaw_rate = 5.0;
  target.radius = 0.26;
  target.covariance = L3Estimation::StateCovariance::Identity() * 1e-7;

  auto tuning = L4Planning::loadPlannerTuning("config/planner_config.yaml");
  tuning.planner.enable_mpc = true;
  tuning.planner.in_plate_aim.enable = true;
  tuning.planner.in_plate_aim.mode = L4Planning::InPlateAimMode::Mpc;
  tuning.planner.mpc_closed_loop = true;

  L4Planning::PlannerContext ctx;
  ctx.config = tuning.planner;
  ctx.latency = tuning.latency;
  ctx.armor_score_weights = tuning.armor_score_weights;
  ctx.facing_angle_good = tuning.facing_angle_good;
  ctx.facing_angle_bad = tuning.facing_angle_bad;
  ctx.planning_time = t0 + std::chrono::milliseconds(10);

  // First obtain direct center aim yaw to place a lagging barrel behind the plate.
  auto direct_cfg = tuning.planner;
  direct_cfg.enable_mpc = false;
  L4Planning::Planner direct_planner(direct_cfg);
  L4Planning::PlannerContext direct_ctx = ctx;
  direct_ctx.config = direct_cfg;
  L1Sensor::RobotState robot;
  robot.timestamp = ctx.planning_time;
  robot.bullet_speed = 25.0;
  robot.rpy = {0.0, 0.0, 0.0};
  const auto direct_plan = direct_planner.plan(target, robot, direct_ctx);
  expect(direct_plan.valid, "direct reference plan invalid");

  // Barrel lagging -0.05 rad behind direct yaw: warm up aim_state_ past warmup_frames
  // with fresh target observations so MPC active plate limits engage, then verify
  // closed-loop 50-step MPC pulls aim toward the lagging barrel.
  L4Planning::Planner closed_planner(tuning.planner);
  L4Planning::AimPlan mpc_plan;
  L3Estimation::TargetState step_target = target;
  L4Planning::AimPlan direct_final;
  for (int step = 0; step <= tuning.planner.in_plate_aim.warmup_frames; ++step) {
    const double dt_s = 0.01 * step;
    step_target = target;
    step_target.timestamp = t0 + std::chrono::milliseconds(10 * step);
    step_target.yaw = target.yaw + target.yaw_rate * dt_s;
    ctx.planning_time = step_target.timestamp + std::chrono::milliseconds(10);
    direct_ctx.planning_time = ctx.planning_time;
    robot.timestamp = ctx.planning_time;
    direct_final = direct_planner.plan(step_target, robot, direct_ctx);
    expect(direct_final.valid, "direct reference plan invalid");
    robot.rpy.yaw = direct_final.yaw - 0.05;
    robot.rpy.pitch = -direct_final.pitch;
    mpc_plan = closed_planner.plan(step_target, robot, ctx);
  }
  expect(mpc_plan.valid && mpc_plan.using_MPC && mpc_plan.mpc_aim_feasible,
         "closed-loop 50-step MPC failed on clean rotating target");
  expect(mpc_plan.samples.size() == L4Planning::kTinyMpcFutureHorizon,
         "closed-loop MPC should output 50 future samples");
  expect(mpc_plan.in_plate_aim.limits.x() > 0.015,
         "expected non-zero active aim horizontal limit under clean covariance");
  expect(mpc_plan.in_plate_aim.offset.norm() > 0.002,
         "closed-loop MPC should utilize non-zero in-plate offset when barrel lags");
  expect(mpc_plan.yaw < direct_final.yaw - 1e-4,
         "closed-loop MPC should pull yaw toward lagging barrel inside plate");

  // Static-pose far-offset replay (barrel at 0 rad while target is ~0.46 rad away) must stay feasible.
  L3Estimation::TargetState far_target = target;
  far_target.center = Eigen::Vector3d(3.0, 1.5, 0.0);
  far_target.yaw = std::atan2(1.5, 3.0);
  L1Sensor::RobotState static_robot = robot;
  static_robot.rpy = {0.0, 0.0, 0.0};
  L4Planning::Planner static_planner(tuning.planner);
  const auto static_plan = static_planner.plan(far_target, static_robot, ctx);
  expect(static_plan.valid && static_plan.using_MPC && static_plan.mpc_aim_feasible,
         "closed-loop soft-anchored MPC must remain feasible on static-pose far-offset replay");

  // Centered 100-step legacy mode (closed_loop=false) must switch backward to predecessor armor.
  auto centered_cfg = tuning.planner;
  centered_cfg.mpc_closed_loop = false;
  target.yaw_rate = 6.0;
  const auto centered_direct = direct_planner.plan(target, robot, direct_ctx);
  expect(centered_direct.valid, "centered direct plan invalid");
  const auto centered_ref = L4Planning::buildTinyMpcReference(
    centered_direct, target, robot, Eigen::Isometry3d::Identity(), centered_cfg);
  expect(centered_ref.valid, "centered reference build failed");
  expect(centered_ref.horizon == L4Planning::kTinyMpcHorizon &&
         centered_ref.control_index == L4Planning::kTinyMpcControlIndex,
         "centered mode horizon/control_index mismatch");
  expect(centered_ref.armor_id[0] != centered_ref.armor_id[L4Planning::kTinyMpcControlIndex],
         "centered mode backward window failed to switch to predecessor visible armor");
}

void testAsymmetricFireTolerance() {
  L5Control::FireConfig cfg{};
  cfg.shoot_enable = true;
  cfg.armor_width_small = 0.135;
  cfg.armor_height = 0.125;
  cfg.hit_margin_ratio = 0.6;
  cfg.min_yaw_tolerance = 0.2 * std::numbers::pi / 180.0;
  cfg.min_pitch_tolerance = 0.2 * std::numbers::pi / 180.0;
  L5Control::FireDecider decider(cfg);

  const auto t0 = std::chrono::steady_clock::now();
  L3Estimation::EskfTarget target(L3Estimation::ArmorName::Infantry3, 3.0, 0.0, 0.26, 0.0);

  L4Planning::AimPlan plan;
  plan.valid = true;
  plan.target_id = static_cast<int>(L3Estimation::ArmorName::Infantry3);
  plan.armor_id = 0;
  plan.tracked_ready = true;
  plan.within_firing_window = true;
  plan.mpc_aim_feasible = true;
  plan.fire_permitted = true;
  plan.armor_geometry_valid = true;
  plan.tracked_phase = L4Planning::ArmorTrackingPhase::Tracking;
  plan.fire_time = t0;
  plan.impact_time = t0;
  plan.fly_time = 0.12;
  plan.bullet_speed = 25.0;
  plan.hit_half_width = 0.5 * cfg.armor_width_small * cfg.hit_margin_ratio;   // 0.0405 m
  plan.hit_half_height = 0.5 * cfg.armor_height * cfg.hit_margin_ratio;       // 0.0375 m
  plan.yaw = 0.0;
  plan.pitch = 0.0;
  plan.armor_center_world = Eigen::Vector3d(3.0, 0.0, 0.0);
  plan.armor_center_barrel = plan.armor_center_world;
  plan.armor_rotation_world = Eigen::Matrix3d::Identity();
  plan.in_plate_aim.valid = true;

  // Case 1: center aim (0, 0) -> strictly symmetric.
  plan.in_plate_aim.offset = Eigen::Vector2d::Zero();
  plan.aim_point_world = plan.armor_center_world;
  plan.aim_point_barrel = plan.armor_center_barrel;
  const Eigen::Vector4d armor_xyza(3.0, 0.0, 0.0, 0.0);
  const auto sym_tol = decider.tolerance(
    plan, armor_xyza, L3Estimation::ArmorType::Small, L3Estimation::ArmorName::Infantry3);
  expect(sym_tol.valid && std::abs(sym_tol.yaw_pos - sym_tol.yaw_neg) < 1e-12 &&
         std::abs(sym_tol.pitch_pos - sym_tol.pitch_neg) < 1e-12,
         "center aim tolerance must be strictly symmetric");

  // Case 2: eccentric aim u = +0.030 m (with e_u = +y, so actual_yaw > cmd moves toward outer +u edge
  // leaving only 10.5 mm, while actual_yaw < cmd moves toward plate center with 70.5 mm margin).
  plan.in_plate_aim.offset = Eigen::Vector2d(0.030, 0.0);
  plan.aim_point_world = plan.armor_center_world + plan.armor_rotation_world.rightCols<2>() * plan.in_plate_aim.offset;
  plan.aim_point_barrel = plan.aim_point_world;
  plan.yaw = std::atan2(plan.aim_point_barrel.y(), plan.aim_point_barrel.x());
  const auto asym_tol = decider.tolerance(
    plan, armor_xyza, L3Estimation::ArmorType::Small, L3Estimation::ArmorName::Infantry3);
  expect(asym_tol.valid && asym_tol.yaw_pos < 0.35 * asym_tol.yaw_neg,
         "eccentric aim should tighten outer-edge yaw tolerance and widen toward-center tolerance");

  L5Control::FireInput input;
  input.target = target;
  input.track_state = L3Estimation::TrackState::Tracking;
  input.plan = plan;
  input.bullet_speed_valid = true;
  input.compute_hit_diagnostics = false;
  input.actual_pitch = plan.pitch;

  // 0.008 rad (~24 mm at 3 m): outside 10.5 mm outer edge, well inside 70.5 mm inner side.
  input.actual_yaw = plan.yaw + 0.008;
  const auto outer_decision = decider.decide(input);
  expect(!outer_decision.aim_error_within_tolerance && !outer_decision.fire_feasible,
         "outer-edge error beyond remaining plate margin must be rejected");

  input.actual_yaw = plan.yaw - 0.008;
  const auto inner_decision = decider.decide(input);
  expect(inner_decision.aim_error_within_tolerance && inner_decision.fire_feasible,
         "equal-magnitude error toward plate center must be accepted");
}

void testBulletSpeedEstimator() {
  L4Planning::BulletSpeedFilterConfig cfg;
  cfg.min_speed_mps = 10.0;
  cfg.max_speed_mps = 35.0;
  cfg.outlier_jump_mps = 3.0;
  cfg.window_size = 5;
  L4Planning::BulletSpeedEstimator est(25.0, cfg);

  // Zero / NaN / out-of-range before first shot: stays on fallback.
  auto u = est.update(0.0);
  expect(u.using_fallback && !u.sample_rejected && std::abs(u.speed - 25.0) < 1e-9,
         "zero speed before first shot should use default without rejecting");
  u = est.update(5.0);
  expect(u.using_fallback && u.sample_rejected && std::abs(u.speed - 25.0) < 1e-9,
         "sub-min speed should be rejected");
  u = est.update(45.0);
  expect(u.using_fallback && u.sample_rejected && std::abs(u.speed - 25.0) < 1e-9,
         "over-max speed should be rejected");

  // Three distinct normal shots, each repeated at 200 Hz (must not duplicate into window).
  for (const double shot : {24.8, 25.2, 25.0}) {
    u = est.update(shot);
    expect(!u.using_fallback && u.shot_accepted, "normal shot should be accepted");
    for (int rep = 0; rep < 10; ++rep) {
      const auto r = est.update(shot);
      expect(!r.shot_accepted && !r.sample_rejected, "repeated telemetry must not count as new shot");
    }
  }
  expect(std::abs(est.estimate() - 25.0) < 1e-9, "median of {24.8, 25.2, 25.0} should be 25.0");

  // Single jammed shot (12.5 m/s) repeated 20 times must be rejected without moving estimate.
  u = est.update(12.5);
  expect(u.sample_rejected && !u.shot_accepted && std::abs(u.speed - 25.0) < 1e-9,
         "single jammed shot must be rejected");
  for (int rep = 0; rep < 20; ++rep) {
    const auto r = est.update(12.5);
    expect(!r.shot_accepted && std::abs(r.speed - 25.0) < 1e-9,
           "repeated jammed shot telemetry must not corrupt estimate");
  }

  // Normal shot clears pending outlier.
  u = est.update(24.9);
  expect(u.shot_accepted && std::abs(u.speed - 24.95) < 1e-9,
         "normal shot after jam should be accepted");

  // Two coherent shots in a new speed regime (18.0 then 18.2 m/s) adapt cleanly.
  u = est.update(18.0);
  expect(u.sample_rejected && std::abs(u.speed - 24.95) < 1e-9,
         "first shot in new speed band should be held pending");
  u = est.update(18.2);
  expect(u.shot_accepted && std::abs(u.speed - 18.1) < 1e-9,
         "second coherent shot in new speed band must adapt window");
}

void testBallisticSolverQuadraticDragMuzzleAndJacobian() {
  L4Planning::BallisticSolver solver;
  constexpr double g = 9.80665;
  constexpr double cq17 = 0.02042;
  constexpr double cq42 = 0.00973;

  // Helper: high-precision 2D coupled RK4 ground truth for a_drag = -c_q |v| v + [0, -g].
  const auto simQuadRk4 = [](double v0, double pitch, double cq, double r_target) {
    double x = 0.0, z = 0.0, vx = v0 * std::cos(pitch), vz = v0 * std::sin(pitch), t = 0.0;
    constexpr double dt = 1e-4;
    const auto deriv = [&](double ivx, double ivz) -> std::pair<double, double> {
      const double vm = std::hypot(ivx, ivz);
      return {-cq * vm * ivx, -cq * vm * ivz - g};
    };
    for (int i = 0; i < 40000; ++i) {
      const auto [a1x, a1z] = deriv(vx, vz);
      const double k2x = vx + 0.5 * dt * a1x, k2z = vz + 0.5 * dt * a1z;
      const auto [a2x, a2z] = deriv(k2x, k2z);
      const double k3x = vx + 0.5 * dt * a2x, k3z = vz + 0.5 * dt * a2z;
      const auto [a3x, a3z] = deriv(k3x, k3z);
      const double k4x = vx + dt * a3x, k4z = vz + dt * a3z;
      const auto [a4x, a4z] = deriv(k4x, k4z);
      const double nx = x + dt * (vx + 2.0 * k2x + 2.0 * k3x + k4x) / 6.0;
      const double nz = z + dt * (vz + 2.0 * k2z + 2.0 * k3z + k4z) / 6.0;
      if (nx >= r_target) {
        const double alpha = (r_target - x) / (nx - x);
        return std::pair<double, double>{z + alpha * (nz - z), t + alpha * dt};
      }
      x = nx; z = nz;
      vx += dt * (a1x + 2.0 * a2x + 2.0 * a3x + a4x) / 6.0;
      vz += dt * (a1z + 2.0 * a2z + 2.0 * a3z + a4z) / 6.0;
      t += dt;
    }
    return std::pair<double, double>{std::numeric_limits<double>::quiet_NaN(), 0.0};
  };

  struct Case { double r, z, v0, cq; };
  for (const Case& c : {
      Case{3.0, 0.0, 25.0, cq17},
      Case{7.0, 1.3, 25.0, cq17},
      Case{7.0, 1.3, 22.0, cq17},
      Case{5.0, 0.0, 18.0, cq17},
      Case{7.0, 0.5, 15.5, cq42}}) {
    L4Planning::BallisticRequest req;
    req.target_position_barrel = Eigen::Vector3d(c.r, 0.0, c.z);
    req.bullet_speed = c.v0;
    req.gravity = g;
    req.enable_air_resistance = true;
    req.quadratic_drag_coefficient = c.cq;
    const auto sol = solver.solve(req);
    expect(sol.valid && sol.used_air_resistance && sol.effective_drag_coefficient > 0.0,
           "quadratic drag solve failed");
    const auto [z_rk4, t_rk4] = simQuadRk4(c.v0, sol.pitch, c.cq, c.r);
    expect(std::abs(z_rk4 - c.z) < 0.002,
           "quadratic drag height error vs 2D RK4 exceeded 2 mm");
    expect(std::abs(sol.fly_time - t_rk4) < 0.0005,
           "quadratic drag fly_time error vs 2D RK4 exceeded 0.5 ms");

    // Verify warm-start initial_pitch matches cold start to machine precision.
    req.initial_pitch = sol.pitch + 0.02;
    const auto warm = solver.solve(req);
    expect(warm.valid && std::abs(warm.pitch - sol.pitch) < 1e-10 &&
           std::abs(warm.fly_time - sol.fly_time) < 1e-10,
           "warm-started ballistic solve diverged from cold start");
  }

  // Unreachable target must still return invalid cleanly under lazy peak check.
  {
    L4Planning::BallisticRequest unreachable;
    unreachable.target_position_barrel = Eigen::Vector3d(60.0, 0.0, 10.0);
    unreachable.bullet_speed = 20.0;
    unreachable.gravity = g;
    unreachable.enable_air_resistance = true;
    unreachable.linear_drag_coefficient = 0.5;
    expect(!solver.solve(unreachable).valid, "unreachable target should return invalid");
  }

  // 3D muzzle offset round-trip consistency (solve <-> evaluateTrajectory) + analytical Jacobian.
  {
    L4Planning::BallisticRequest req;
    req.target_position_barrel = Eigen::Vector3d(3.5, 0.8, 0.6);
    req.bullet_speed = 25.0;
    req.gravity = g;
    req.enable_air_resistance = true;
    req.linear_drag_coefficient = 0.5;
    req.muzzle_offset_barrel = Eigen::Vector3d(0.20, 0.05, -0.04);

    const auto sol = solver.solve(req);
    expect(sol.valid, "3D muzzle-offset solve failed");

    L4Planning::BallisticModel model;
    model.bullet_speed = req.bullet_speed;
    model.gravity = req.gravity;
    model.enable_air_resistance = req.enable_air_resistance;
    model.linear_drag_coefficient = req.linear_drag_coefficient;
    model.muzzle_offset_barrel = req.muzzle_offset_barrel;
    const auto hit = solver.evaluateTrajectory(
      model, sol.yaw, sol.pitch, sol.fly_time, sol.effective_drag_coefficient);
    expect(hit.valid && (hit.position_barrel - req.target_position_barrel).norm() < 1e-7,
           "evaluateTrajectory round-trip mismatch with 3D muzzle offset");

    // Verify analytical positionJacobian vs central finite differences across x, y, z.
    const auto jac = solver.positionJacobian(req, sol);
    expect(jac.valid, "positionJacobian invalid with 3D muzzle offset");
    constexpr double eps = 1e-5;
    for (int axis = 0; axis < 3; ++axis) {
      Eigen::Vector3d dp = Eigen::Vector3d::Zero();
      dp[axis] = eps;
      auto r_plus = req; r_plus.target_position_barrel += dp;
      auto r_minus = req; r_minus.target_position_barrel -= dp;
      const auto s_plus = solver.solve(r_plus);
      const auto s_minus = solver.solve(r_minus);
      expect(s_plus.valid && s_minus.valid, "perturbed solve failed");
      const double dyaw = std::remainder(s_plus.yaw - s_minus.yaw, 2.0 * std::numbers::pi) / (2.0 * eps);
      const double dpitch = (s_plus.pitch - s_minus.pitch) / (2.0 * eps);
      expect(std::abs(jac.angles_position(0, axis) - dyaw) < 1e-6,
             "analytical dyaw/dp mismatch with 3D muzzle offset");
      expect(std::abs(jac.angles_position(1, axis) - dpitch) < 1e-6,
             "analytical dpitch/dp mismatch with 3D muzzle offset");
    }
  }
}

void testSpinningCenteredMpcFullCycleSmoothness() {
  using Clock = std::chrono::steady_clock;
  const auto t0 = Clock::now();
  auto tuning = L4Planning::loadPlannerTuning("config/planner_config.yaml");
  expect(tuning.planner.enable_mpc, "default planner_config.yaml should enable MPC");
  expect(!tuning.planner.mpc_closed_loop,
         "default planner_config.yaml should decouple MPC from lagging gimbal feedback (closed_loop: false)");
  expect(tuning.planner.mpc_max_iterations >= 50,
         "default planner_config.yaml should allow enough ADMM iterations for spinning convergence");

  L4Planning::Planner planner(tuning.planner);
  L4Planning::PlannerContext ctx;
  ctx.config = tuning.planner;
  ctx.latency = tuning.latency;
  ctx.armor_score_weights = tuning.armor_score_weights;
  ctx.facing_angle_good = tuning.facing_angle_good;
  ctx.facing_angle_bad = tuning.facing_angle_bad;

  L3Estimation::TargetState base_target;
  base_target.robot_id = 3;
  base_target.armor_count = 4;
  base_target.center = Eigen::Vector3d(4.0, 0.0, -0.2);
  base_target.velocity = Eigen::Vector3d::Zero();
  base_target.yaw = 0.0;
  base_target.yaw_rate = 2.25;  // ~0.70 s per armor switch
  base_target.radius = 0.26;
  base_target.covariance = L3Estimation::StateCovariance::Identity() * 1e-6;

  L1Sensor::RobotState robot;
  robot.bullet_speed = 25.0;
  double gimbal_yaw = 0.0;
  double gimbal_yaw_vel = 0.0;
  double gimbal_pitch_up = 0.0;

  constexpr int kTotalSteps = 160;
  int mpc_converged = 0;
  double max_yaw_step_deg = 0.0;
  double prev_cmd_yaw = 0.0;
  bool has_prev_cmd = false;
  int switch_count = 0;
  int prev_armor_id = -1;

  const auto bench_start = Clock::now();
  for (int step = 0; step < kTotalSteps; ++step) {
    const double t_s = 0.01 * step;
    auto target = base_target;
    target.timestamp = t0 + std::chrono::milliseconds(10 * step);
    target.yaw = base_target.yaw + base_target.yaw_rate * t_s;

    ctx.planning_time = target.timestamp + std::chrono::milliseconds(10);
    robot.timestamp = ctx.planning_time;
    robot.rpy = {0.0, -gimbal_pitch_up, gimbal_yaw};

    const auto plan = planner.plan(target, robot, ctx);
    expect(plan.valid, "spinning centered MPC plan invalid at step " + std::to_string(step));
    if (plan.using_MPC) {
      ++mpc_converged;
    }
    if (prev_armor_id >= 0 && plan.armor_id != prev_armor_id) {
      ++switch_count;
    }
    prev_armor_id = plan.armor_id;

    if (has_prev_cmd) {
      const double step_deg =
        std::abs(std::remainder(plan.yaw - prev_cmd_yaw, 2.0 * std::numbers::pi)) * 180.0 / std::numbers::pi;
      max_yaw_step_deg = std::max(max_yaw_step_deg, step_deg);
    }
    prev_cmd_yaw = plan.yaw;
    has_prev_cmd = true;

    // 模拟真实云台 ~50 ms 响应滞后，验证指令波形不受云台滞后反噬。
    const double yaw_err = std::remainder(plan.yaw - gimbal_yaw, 2.0 * std::numbers::pi);
    const double acc = std::clamp(625.0 * yaw_err - 35.0 * gimbal_yaw_vel, -60.0, 60.0);
    gimbal_yaw_vel += acc * 0.01;
    gimbal_yaw = std::remainder(gimbal_yaw + gimbal_yaw_vel * 0.01, 2.0 * std::numbers::pi);
    gimbal_pitch_up += 0.25 * (plan.pitch - gimbal_pitch_up);
  }
  const double avg_ms =
    std::chrono::duration<double, std::milli>(Clock::now() - bench_start).count() / kTotalSteps;
  std::cout << "  [info] spinning centered MPC: converged=" << mpc_converged << "/" << kTotalSteps
            << " switches=" << switch_count
            << " max_step_deg=" << max_yaw_step_deg
            << " avg_plan_ms=" << avg_ms << '\n';
  expect(switch_count >= 2, "spinning test should span at least 2 armor switches");
  expect(mpc_converged == kTotalSteps,
         "centered MPC must achieve 100% convergence across full spin cycle, got "
           + std::to_string(mpc_converged) + "/" + std::to_string(kTotalSteps));
  expect(max_yaw_step_deg < 1.2,
         "centered MPC yaw step should stay smooth across switches, got "
           + std::to_string(max_yaw_step_deg) + " deg");

  // 2) 验证 135 fps（7.407 ms 非 10 ms 整数帧率）+ 真实 EskfTarget 快照下，
  // 全局 10 ms 网格相位锁定 + ZOH 子步求值彻底消除下降沿拍频回勾，且不增加额外跳变。
  {
    L4Planning::Planner planner135(tuning.planner);
    constexpr int kSteps135 = 240;  // ~1.78 s，跨越 2 次以上换板
    constexpr double kDt135 = 1.0 / 135.0;
    int conv135 = 0;
    double max_step135_deg = 0.0;
    int transition_hooks = 0;
    std::vector<double> yaws_deg;
    yaws_deg.reserve(kSteps135);

    L3Estimation::EskfTarget base_eskf(
      L3Estimation::ArmorName::Infantry3,
      4.0, -2.25, 0.25, 0.0);
    base_eskf.predict(1.0);

    const auto start135 = Clock::now();
    for (int step = 0; step < kSteps135; ++step) {
      const double t_s = step * kDt135;
      L3Estimation::EskfTarget eskf = base_eskf;
      if (t_s > 0.0) {
        eskf.predict(t_s);
      }
      auto target = L3Estimation::TargetState{};
      target.robot_id = static_cast<int>(L3Estimation::ArmorName::Infantry3);
      target.armor_count = 4;
      target.timestamp = eskf.t();
      const auto ex = eskf.ekf_x();
      target.center = Eigen::Vector3d(ex[0], ex[2], ex[4]);
      target.velocity = Eigen::Vector3d(ex[1], ex[3], ex[5]);
      target.yaw = ex[6];
      target.yaw_rate = ex[7];
      target.radius = ex[8];
      target.radius_offset = ex[9] - ex[8];
      target.covariance = L3Estimation::StateCovariance::Identity() * 1e-6;
      target.filter_state = eskf;

      ctx.planning_time = eskf.t() + std::chrono::milliseconds(10);
      robot.timestamp = ctx.planning_time;
      robot.rpy = {0.0, 0.0, -0.22};  // 静止云台（-12.6 deg）

      const auto plan = planner135.plan(target, robot, ctx);
      expect(plan.valid, "135fps ESKF centered MPC plan invalid at step " + std::to_string(step));
      if (plan.using_MPC) ++conv135;
      const double y_deg = plan.yaw * 180.0 / std::numbers::pi;
      if (!yaws_deg.empty()) {
        max_step135_deg = std::max(max_step135_deg, std::abs(y_deg - yaws_deg.back()));
      }
      yaws_deg.push_back(y_deg);
    }
    const double avg_ms135 =
      std::chrono::duration<double, std::milli>(Clock::now() - start135).count() / kSteps135;
    // 在下降过渡段（相邻步长 < -0.10 deg）中检查是否存在反向回勾（紧邻前一步 > +0.005 deg 后一步又 < -0.10 deg）。
    for (std::size_t i = 2; i + 1 < yaws_deg.size(); ++i) {
      const double d_prev = yaws_deg[i - 1] - yaws_deg[i - 2];
      const double d_curr = yaws_deg[i] - yaws_deg[i - 1];
      const double d_next = yaws_deg[i + 1] - yaws_deg[i];
      if (d_prev < -0.10 && d_curr > 0.005 && d_next < -0.10) {
        ++transition_hooks;
      }
    }
    std::cout << "  [info] 135fps ESKF centered MPC: converged=" << conv135 << "/" << kSteps135
              << " hooks=" << transition_hooks
              << " max_step_deg=" << max_step135_deg
              << " avg_plan_ms=" << avg_ms135 << '\n';
    expect(conv135 == kSteps135, "135fps ESKF centered MPC must achieve 100% convergence");
    expect(transition_hooks == 0,
           "135fps ESKF centered MPC must have zero falling-edge grid-aliasing hooks, got "
             + std::to_string(transition_hooks));
    expect(max_step135_deg < 0.9,
           "135fps ESKF centered MPC step should stay smooth, got "
             + std::to_string(max_step135_deg) + " deg");
  }
}

void testSerialConfigAndWorkerImuDelay() {
  using Clock = std::chrono::steady_clock;

  // 1) YAML 加载与非法值归一校验
  {
    const auto cfg_live = L1Sensor::loadSerialConfig("config/serial_config.yaml");
    expect(cfg_live.imu_delay_ms > 0.0 && cfg_live.imu_delay_ms <= 20.0,
           "config/serial_config.yaml should configure a reasonable positive imu_delay_ms");

    const auto tmp_dir = std::filesystem::temp_directory_path();
    const auto write_tmp = [&](const std::string& name, const std::string& content) {
      const auto p = tmp_dir / name;
      std::ofstream out(p);
      expect(out.good(), "failed to write temp serial yaml");
      out << content;
      return p;
    };

    const auto p_valid = write_tmp("test_serial_imu_delay_valid.yaml",
                                   "enable: false\nimu_delay_ms: 4.25\n");
    const auto p_missing = write_tmp("test_serial_imu_delay_missing.yaml",
                                     "enable: false\n");
    const auto p_negative = write_tmp("test_serial_imu_delay_neg.yaml",
                                      "enable: false\nimu_delay_ms: -2.5\n");
    expect(std::abs(L1Sensor::loadSerialConfig(p_valid.string()).imu_delay_ms - 4.25) < 1e-9,
           "valid imu_delay_ms should load verbatim");
    expect(std::abs(L1Sensor::loadSerialConfig(p_missing.string()).imu_delay_ms - 0.0) < 1e-9,
           "missing imu_delay_ms should default to 0.0");
    expect(std::abs(L1Sensor::loadSerialConfig(p_negative.string()).imu_delay_ms - 0.0) < 1e-9,
           "negative imu_delay_ms should clamp to 0.0");
    std::filesystem::remove(p_valid);
    std::filesystem::remove(p_missing);
    std::filesystem::remove(p_negative);
  }

  // 2) 真实 PTY 回环验证：rxLoop 将 IMU 时间戳按 imu_delay_ms 回退，
  //    并同步生效于 latestState、GimbalPoseCallback、waitPoseUntil 与 gimbalPoseAt 插值。
  auto crc8 = [](const std::uint8_t* data, std::size_t len) -> std::uint8_t {
    std::uint8_t crc = 0xFF;
    for (std::size_t i = 0; i < len; ++i) {
      crc ^= data[i];
      for (int bit = 0; bit < 8; ++bit) {
        crc = (crc & 0x01) ? static_cast<std::uint8_t>((crc >> 1) ^ 0x8C)
                           : static_cast<std::uint8_t>(crc >> 1);
      }
    }
    return crc;
  };
  auto crc16 = [](const std::uint8_t* data, std::size_t len) -> std::uint16_t {
    std::uint16_t crc = 0xFFFF;
    for (std::size_t i = 0; i < len; ++i) {
      crc ^= data[i];
      for (int bit = 0; bit < 8; ++bit) {
        crc = (crc & 0x0001) ? static_cast<std::uint16_t>((crc >> 1) ^ 0x8408)
                             : static_cast<std::uint16_t>(crc >> 1);
      }
    }
    return crc;
  };
  auto encodeRx = [&](float yaw_rad, std::uint8_t seq) {
    L1Sensor::SerialProtocol::RxPacket pkt{};
    pkt.frame_header.sof = 0xA0;
    pkt.frame_header.data_length = sizeof(pkt.data);
    pkt.frame_header.seq = seq;
    pkt.frame_header.cmd_id = 0x0002;
    pkt.frame_header.crc8 = crc8(reinterpret_cast<const std::uint8_t*>(&pkt.frame_header),
                                 offsetof(L1Sensor::SerialProtocol::HeaderFrame, crc8));
    pkt.data.roll = 0.0F;
    pkt.data.yaw = yaw_rad;
    pkt.data.pitch = 0.0F;
    pkt.data.bullet_speed = 25.0F;
    pkt.data.heat = 0.0F;
    pkt.data.enemy_color = 0;
    pkt.data.mode = 1;
    pkt.crc16 = crc16(reinterpret_cast<const std::uint8_t*>(&pkt),
                      sizeof(pkt) - sizeof(pkt.crc16));
    std::vector<std::uint8_t> bytes(sizeof(pkt));
    std::memcpy(bytes.data(), &pkt, sizeof(pkt));
    return bytes;
  };

  int master_fd = ::posix_openpt(O_RDWR | O_NOCTTY);
  expect(master_fd >= 0, "posix_openpt failed for imu_delay test");
  expect(::grantpt(master_fd) == 0 && ::unlockpt(master_fd) == 0,
         "grantpt/unlockpt failed for imu_delay test");
  const char* slave_name = ::ptsname(master_fd);
  expect(slave_name != nullptr, "ptsname failed for imu_delay test");

  L1Sensor::SerialConfig cfg;
  cfg.enable = true;
  cfg.device = slave_name;
  cfg.baud_rate = 115200;
  cfg.read_timeout_ms = 2;
  cfg.tx_rate_hz = 20;
  cfg.pose_wait_ms = 50;
  cfg.imu_delay_ms = 8.0;

  std::mutex cb_mutex;
  std::vector<Clock::time_point> cb_timestamps;
  L1Sensor::SerialWorker worker(cfg);
  worker.setGimbalPoseCallback(
    [&](const Eigen::Quaterniond&, Clock::time_point ts) {
      std::lock_guard<std::mutex> lock(cb_mutex);
      cb_timestamps.push_back(ts);
    });
  expect(worker.start(), "SerialWorker failed to start for imu_delay test");

  // 等从端打开并配置好串口再发 RX 帧。
  const auto open_deadline = Clock::now() + std::chrono::seconds(1);
  while (worker.sentCommandCount() == 0 && Clock::now() < open_deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  expect(worker.sentCommandCount() > 0, "SerialWorker did not open slave PTY");

  auto sendPacketAndWait = [&](float yaw_rad, std::uint8_t seq, std::uint64_t expected_count) {
    const auto send_time = Clock::now();
    const auto raw = encodeRx(yaw_rad, seq);
    const ssize_t written = ::write(master_fd, raw.data(), raw.size());
    expect(written == static_cast<ssize_t>(raw.size()), "failed writing RX packet to PTY");
    const auto deadline = Clock::now() + std::chrono::milliseconds(200);
    while (worker.receivedStateCount() < expected_count && Clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    expect(worker.receivedStateCount() >= expected_count,
           "SerialWorker did not receive RX packet #" + std::to_string(expected_count));
    return send_time;
  };

  const auto wall_t1 = sendPacketAndWait(0.0F, 1, 1);
  const auto st1 = worker.latestState();
  expect(st1.has_value(), "missing first RobotState");
  const double shift1_ms =
    std::chrono::duration<double, std::milli>(wall_t1 - st1->timestamp).count();
  // st1->timestamp = arrival - 8ms；由于 arrival >= wall_t1，wall_t1 - st1->timestamp 应接近 8ms（略小于 8ms）。
  expect(shift1_ms > 4.0 && shift1_ms <= 8.5,
         "first IMU timestamp not pulled back by ~8ms, got shift=" + std::to_string(shift1_ms) + " ms");
  // 未收到第 2 包前，历史末端早于 wall_t1 - 2ms，hasPoseCovering 应为 false。
  expect(!worker.hasPoseCovering(wall_t1 - std::chrono::milliseconds(2)),
         "shifted history must not yet cover timestamp after shifted packet #1");

  std::this_thread::sleep_for(std::chrono::milliseconds(24));
  const auto wall_t2 = sendPacketAndWait(0.4F, 2, 2);
  const auto st2 = worker.latestState();
  expect(st2.has_value(), "missing second RobotState");
  expect(worker.hasPoseCovering(wall_t1 - std::chrono::milliseconds(2)),
         "shifted history should cover query once packet #2 arrives");

  // 回调时间戳必须与 latestState 完全一致。
  {
    std::lock_guard<std::mutex> lock(cb_mutex);
    expect(cb_timestamps.size() == 2, "expected 2 gimbal pose callbacks");
    expect(cb_timestamps[0] == st1->timestamp && cb_timestamps[1] == st2->timestamp,
           "callback timestamps must match compensated RobotState timestamps");
  }

  // 在两包到达壁钟中点 (wall_t1 + wall_t2)/2 查询姿态：
  // 无回退时插值 yaw ≈ 0.20 rad；回退 8 ms 后该时刻落在两包物理采样区间后半段（更接近第 2 包），
  // 插值 yaw 应显著大于 0.20 rad（约 (12 + 8)/24 * 0.4 ≈ 0.33 rad）。
  const auto wall_mid = wall_t1 + (wall_t2 - wall_t1) / 2;
  const auto pose_mid = worker.gimbalPoseAt(wall_mid);
  expect(pose_mid.has_value(), "gimbalPoseAt(wall_mid) returned empty");
  const double yaw_mid = L6Telemetry::eulers(pose_mid->toRotationMatrix(), 2, 1, 0)[0];
  expect(yaw_mid > 0.27 && yaw_mid <= 0.401,
         "compensated interpolation at wall_mid should shift toward newer yaw (>0.27 rad), got "
           + std::to_string(yaw_mid));

  worker.stop();
  ::close(master_fd);
}

}  // namespace

int main() {
  try {
    testSo3LogNearPi();
    std::cout << "[PASS] so3Log near pi (double + ceres::Jet)\n";
    testControllerPitchSignAndSafeHold();
    std::cout << "[PASS] Controller pitch feedforward sign & safeHold\n";
    testRoiPreservesNonSquareRatio();
    std::cout << "[PASS] Roi::net non-square aspect ratio\n";
    testPredictorSingleArmorAndMpcZeroLimits();
    std::cout << "[PASS] Predictor single-armor & MPC zero-limits feasibility\n";
    testColorAwareArmorRefiner();
    std::cout << "[PASS] Color-aware ArmorRefiner (clutter + near-border)\n";
    testSerialWorkerEventWakeup();
    std::cout << "[PASS] SerialWorker event-driven TX wakeup\n";
    testSerialConfigAndWorkerImuDelay();
    std::cout << "[PASS] SerialConfig & SerialWorker imu_delay_ms timestamp compensation\n";
    testEskfSnapshotCovariancePropagation();
    std::cout << "[PASS] ESKF snapshot analytical SO(3) covariance propagation\n";
    testPerAxisForeshorteningAndAimMargin();
    std::cout << "[PASS] Per-axis foreshortening & decoupled aim_margin_ratio\n";
    testClosedLoopMpcRecedingHorizonAndCenteredBackward();
    std::cout << "[PASS] Closed-loop 50-step MPC & centered backward armor switching\n";
    testAsymmetricFireTolerance();
    std::cout << "[PASS] Asymmetric signed fire tolerance for eccentric dynamic aim\n";
    testBulletSpeedEstimator();
    std::cout << "[PASS] BulletSpeedEstimator range gate, jam rejection & regime switch\n";
    testBallisticSolverQuadraticDragMuzzleAndJacobian();
    std::cout << "[PASS] BallisticSolver quadratic drag vs RK4, 3D muzzle offset & Jacobian\n";
    testSpinningCenteredMpcFullCycleSmoothness();
    std::cout << "[PASS] Spinning centered MPC 100% convergence & smooth transitions\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
