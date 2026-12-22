#include "l2_estimation/armor/eskf_target.hpp"
#include "l3_planning/dynamic_window_policy.hpp"
#include "l3_planning/planner.hpp"
#include "l3_planning/planner_config.hpp"
#include "l3_planning/planner_validation.hpp"
#include "l3_planning/tiny_mpc.hpp"
#include "runtime/l4_target_adapter.hpp"

#include <chrono>
#include <cmath>
#include <iostream>
#include <numbers>
#include <stdexcept>

namespace {

void require(bool condition, const char* message)
{
  if (!condition) throw std::runtime_error(message);
}

}  // namespace

int main()
{
  using namespace L4Planning;
  try {
    const auto tuning = loadPlannerTuning("config/planner_config.yaml");
    require(!DynamicWindowConfig{}.enable, "dynamic window default must be disabled");

    // 1) 静止旁路 + 高速缩窗 + 极高转速退化锁心
    DynamicWindowConfig config;
    config.enable = true;
    DynamicWindowFeatures features;
    features.armor_count = 4;
    DynamicWindowPolicy policy;
    const auto static_window = policy.update(config, features, 0.01);
    require(static_window.active && !static_window.center_lock,
      "static target must use wide window");

    features.inv_center_dist = 0.5;
    features.mean_radius = 0.26;
    features.abs_relative_yaw_rate = 8.0;
    features.peak_yaw_rate = 1.04;
    features.peak_yaw_accel = 8.32;
    const auto fast_window = policy.update(config, features, 1.0);
    require(fast_window.swing_amp_rad < static_window.swing_amp_rad,
      "high spin must reduce dynamic window");
    require(fast_window.wait_phase_rad <= 0.0 && fast_window.wait_phase_rad >= -fast_window.enter_angle_rad,
      "wait phase must lie in [-enter, 0]");

    // 单帧转速尖峰不会触发锁心，持续高转速进入锁心后需跨过退出阈值。
    DynamicWindowPolicy stable;
    auto hysteresis = config;
    hysteresis.smooth_tau_s = 0.0;
    hysteresis.max_rate_deg_per_s = 20000.0;
    const auto sample = [&](double omega) {
      features.abs_relative_yaw_rate = omega;
      features.peak_yaw_rate = 0.13 * omega;
      features.peak_yaw_accel = 0.13 * omega * omega;
      return stable.update(hysteresis, features, 0.01);
    };
    sample(2.0);
    const auto slow = sample(2.0);
    const auto slow_features = features;
    require(sample(60.0).swing_amp_rad == slow.swing_amp_rad, "single spike changed window");
    require(sample(60.0).center_lock, "sustained spin must lock center");
    sample(40.0);
    const auto held = sample(40.0);
    require(held.swing_amp_rad > 6.0 * std::numbers::pi / 180.0 && held.center_lock,
            "hysteresis must hold center lock");
    sample(20.0);
    require(!sample(20.0).center_lock, "center lock must release");
    sample(40.0);
    require(!sample(40.0).center_lock, "hysteresis must prevent re-entry");

    // 2) Override 模式校验
    config.override_enable = true;
    config.override_enter_deg = 25.0;
    config.override_leave_deg = 15.0;
    config.override_wait_deg = -18.0;
    const auto override_window = policy.update(config, features, 0.01);
    require(std::abs(override_window.enter_angle_rad - 25.0 * std::numbers::pi / 180.0) < 1e-12,
      "override enter angle mismatch");
    require(std::abs(override_window.leave_angle_rad - 15.0 * std::numbers::pi / 180.0) < 1e-12,
      "override leave angle mismatch");
    require(std::abs(override_window.wait_phase_rad + 18.0 * std::numbers::pi / 180.0) < 1e-12,
      "override wait angle mismatch");

    // 3) 完整 Planner + 窄窗空隙虚拟迎击点 + TinyMPC 收敛
    auto plan_tuning = tuning;
    plan_tuning.planner.dynamic_window.enable = true;
    plan_tuning.planner.dynamic_window.override_enable = true;
    plan_tuning.planner.dynamic_window.override_enter_deg = 15.0;
    plan_tuning.planner.dynamic_window.override_leave_deg = 10.0;
    plan_tuning.planner.dynamic_window.override_wait_deg = -12.0;
    Planner planner(plan_tuning.planner);
    PlannerContext ctx;
    ctx.config = plan_tuning.planner;
    ctx.latency = plan_tuning.latency;
    ctx.armor_score_weights = plan_tuning.armor_score_weights;
    ctx.facing_angle_good = plan_tuning.facing_angle_good;
    ctx.facing_angle_bad = plan_tuning.facing_angle_bad;

    // 45° 相位落在 [-15°, +10°] 之外（四板空隙区），应生成有效虚拟迎击点且 MPC 正常求解
    const auto t0 = TimePoint{} + std::chrono::seconds(1);
    L3Estimation::EskfTarget target(
      L3Estimation::ArmorName::Infantry3, 2.5, 6.0, 0.26, 45.0 * std::numbers::pi / 180.0,
      0.0, Eigen::Vector3d::Zero());
    target.setSyntheticCovariance(
      L3Estimation::EskfTarget::Filter::MatrixXX::Identity() * 1e-6);
    target.predict(t0);
    const auto l4_target = runtime::toL4TargetState(target);
    require(l4_target.has_value(), "synthetic target conversion failed");
    L1Sensor::RobotState robot;
    robot.timestamp = t0 + std::chrono::milliseconds(10);
    robot.bullet_speed = 25.0;
    ctx.planning_time = robot.timestamp;

    const auto feat_extracted = extractDynamicWindowFeatures(
      *l4_target, robot, Eigen::Vector3d::Zero(), 0.02);
    const auto packed = feat_extracted.packFeatures();
    for (double v : packed) require(std::isfinite(v), "packed feature must be finite");

    const auto plan = planner.plan(l4_target, robot, ctx);
    require(plan.valid, "narrow-window gap plan must be valid");
    require(plan.dynamic_window.active, "dynamic_window telemetry must be active");
    require(plan.using_MPC && !plan.samples.empty(), "TinyMPC must succeed in narrow-window mode");

    ctx.dynamic_window = plan.dynamic_window;
    ctx.config.in_plate_aim.enable = true;
    ctx.config.in_plate_aim.mode = InPlateAimMode::Mpc;
    auto ref = buildTinyMpcReference(
      plan, *l4_target, robot, ctx.T_barrel_world, ctx.config, &ctx);
    require(ref.valid && ref.optimize_in_plate, "missing dynamic plate regions");
    std::size_t waits = 0;
    for (std::size_t k = 0; k < ref.horizon; ++k) {
      if (!ref.waiting[k]) continue;
      ++waits;
      const Eigen::Vector2d angles{ref.yaw.angle[k], ref.pitch.angle[k]};
      require(ref.regions[k].limits.isZero() && ref.regions[k].center.isApprox(angles),
              "virtual wait region must be a fixed angular point");
    }
    require(waits > 0 && waits < ref.horizon, "missing narrow-window transition");

    // 停在窄窗外时保持实体板，跟踪就绪也不能绕过窗口限制。
    for (bool optimize : {false, true}) {
      auto stopped_ctx = ctx;
      stopped_ctx.config.in_plate_aim.enable = optimize;
      Planner stationary(stopped_ctx.config);
      auto feedback = robot;
      L3Estimation::EskfTarget pair(
        L3Estimation::ArmorName::Infantry3, 3.78, 0.0, 0.26, std::numbers::pi / 4);
      bool locked = false;
      for (int i = 0; i < 12; ++i) {
        feedback.timestamp = t0 + std::chrono::milliseconds(10 * i);
        stopped_ctx.planning_time = feedback.timestamp;
        pair.predict(feedback.timestamp);
        const auto cmd = stationary.plan(runtime::toL4TargetState(pair), feedback, stopped_ctx);
        require(cmd.valid && cmd.using_MPC && !cmd.within_firing_window && !cmd.fire_permitted,
                "stationary tracking must respect the narrow window");
        feedback.rpy.yaw = cmd.yaw;
        feedback.rpy.pitch = -cmd.pitch;
        locked = cmd.tracked_ready;
      }
      require(locked, "stationary pair failed to settle");
    }

    // 4) MLP 模型缺失时安全回退到 Analytic
    DynamicWindowConfig mlp_missing;
    mlp_missing.enable = true;
    mlp_missing.mode = DynamicWindowMode::Mlp;
    mlp_missing.model_path = "build/regression/nonexistent_dynamic_window_mlp.yaml";
    DynamicWindowPolicy fallback_policy;
    const auto fb_win = fallback_policy.update(mlp_missing, feat_extracted, 0.01);
    require(fb_win.active && !fallback_policy.mlpLoaded(), "missing MLP must fallback cleanly");

    // 5) 验证当前配置的 MLP 权重与输出范围。
    const auto& model_path = tuning.planner.dynamic_window.model_path;
    {
      DynamicWindowConfig mlp_cfg;
      mlp_cfg.enable = true;
      mlp_cfg.mode = DynamicWindowMode::Mlp;
      mlp_cfg.model_path = model_path;
      DynamicWindowPolicy mlp_policy;
      const auto t0 = std::chrono::steady_clock::now();
      DynamicWindow mlp_win;
      for (int i = 0; i < 1000; ++i) {
        mlp_win = mlp_policy.update(mlp_cfg, feat_extracted, 0.01);
      }
      const double us_per_call =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 1000.0;
      require(mlp_policy.mlpLoaded() && mlp_win.active, "MLP model must load and infer");
      mlp_policy.reset();
      const auto low = mlp_policy.update(mlp_cfg, slow_features, 0.01);
      require(std::abs(low.swing_amp_rad - slow.swing_amp_rad) < 1e-10,
              "low speed must retain analytic span");
      require(mlp_win.enter_angle_rad >= 0.0 && mlp_win.leave_angle_rad >= 0.0
              && mlp_win.wait_phase_rad <= 0.0 && mlp_win.wait_phase_rad >= -mlp_win.enter_angle_rad,
        "MLP output violated physical bounds");
      std::cout << "dynamic_window_smoke: MLP loaded, avg inference = " << us_per_call << " us\n";
    }

    // 车心静止时直接检查 MPC 输出摆幅，避免只检查窗口角度而漏掉跟板退化。
    for (double spin : {-5.15, 5.15}) {
      auto follow = tuning.planner;
      follow.dynamic_window.enable = true;
      follow.dynamic_window.mode = DynamicWindowMode::Mlp;
      follow.dynamic_window.override_enable = false;
      Planner tracking(follow);
      ctx.config = follow;
      ctx.dynamic_window.reset();
      L3Estimation::EskfTarget rotating(
        L3Estimation::ArmorName::Infantry3, 3.78, spin, 0.26, 0.0, 0.0, Eigen::Vector3d::Zero());
      rotating.setSyntheticCovariance(
        L3Estimation::EskfTarget::Filter::MatrixXX::Identity() * 1e-6);
      double low_yaw = std::numbers::pi;
      double high_yaw = -std::numbers::pi;
      for (int i = 0; i < 100; ++i) {
        robot.timestamp = t0 + std::chrono::milliseconds(10 * i);
        rotating.predict(robot.timestamp);
        ctx.planning_time = robot.timestamp;
        const auto cmd = tracking.plan(runtime::toL4TargetState(rotating), robot, ctx);
        require(cmd.valid && cmd.using_MPC && !cmd.samples.empty(), "missing rotation command");
        low_yaw = std::min(low_yaw, cmd.samples.front().yaw);
        high_yaw = std::max(high_yaw, cmd.samples.front().yaw);
      }
      const double swing = (high_yaw - low_yaw) * 180.0 / std::numbers::pi;
      std::cout << "spin=" << spin << " yaw_pp_deg=" << swing << '\n';
      require(swing > 1.0, "yaw command did not follow rotating plates");
    }

    // 目标停在两板同时可见的位置，转速估计在零附近反复变号。
    bool stable_stop = true;
    for (bool dynamic : {false, true}) {
      ctx.config = tuning.planner;
      ctx.config.dynamic_window.enable = dynamic;
      Planner stopped(ctx.config);
      int last_id = -1, changes = 0, ready = 0;
      double low_yaw = std::numbers::pi, high_yaw = -low_yaw;
      robot.rpy = {};
      for (int i = 0; i < 230; ++i) {
        const double dt = (i - 60) * 0.01;
        const double rate = dt < 0.0 ? 5.15 : 0.12 * std::cos(dt * 35.0);
        const double angle = std::numbers::pi / 4 + (dt < 0 ? 5.15 * dt : 0.12 / 35 * std::sin(dt * 35));
        robot.timestamp = t0 + std::chrono::milliseconds(10 * i);
        ctx.planning_time = robot.timestamp;
        const double seconds = std::chrono::duration<double>(robot.timestamp.time_since_epoch()).count();
        L3Estimation::EskfTarget observed(
          L3Estimation::ArmorName::Infantry3, 3.78, rate, 0.26, angle - rate * seconds);
        observed.predict(robot.timestamp);
        const auto cmd = stopped.plan(runtime::toL4TargetState(observed), robot, ctx);
        require(cmd.valid && cmd.using_MPC, "invalid stop plan");
        robot.rpy.yaw = cmd.yaw;
        robot.rpy.pitch = -cmd.pitch;
        if (i < 130) continue;
        if (last_id >= 0 && cmd.armor_id != last_id) ++changes;
        last_id = cmd.armor_id;
        ready += cmd.tracked_ready;
        low_yaw = std::min(low_yaw, cmd.yaw);
        high_yaw = std::max(high_yaw, cmd.yaw);
      }
      const double swing = (high_yaw - low_yaw) * 180.0 / std::numbers::pi;
      std::cout << "dynamic=" << dynamic << " changes=" << changes << " ready=" << ready
                << " yaw_pp_deg=" << swing << '\n';
      stable_stop &= changes == 0 && ready == 100 && swing < 0.5;

      // 持续反向起转后必须恢复切换，避免停转保护一直生效。
      int resumed_changes = 0;
      for (int i = 0; i < 130; ++i) {
        robot.timestamp = t0 + std::chrono::milliseconds(10 * (230 + i));
        ctx.planning_time = robot.timestamp;
        const double seconds = std::chrono::duration<double>(robot.timestamp.time_since_epoch()).count();
        const double angle = std::numbers::pi / 4 - 5.15 * 0.01 * i;
        L3Estimation::EskfTarget observed(
          L3Estimation::ArmorName::Infantry3, 3.78, -5.15, 0.26, angle + 5.15 * seconds);
        observed.predict(robot.timestamp);
        const auto cmd = stopped.plan(runtime::toL4TargetState(observed), robot, ctx);
        require(cmd.valid && cmd.using_MPC, "invalid restart plan");
        if (cmd.armor_id != last_id) ++resumed_changes;
        last_id = cmd.armor_id;
        robot.rpy.yaw = cmd.yaw;
        robot.rpy.pitch = -cmd.pitch;
      }
      require(resumed_changes >= 3, "plate switching did not resume after restart");
    }
    require(stable_stop, "stopped dual plates oscillated");

    // 6) 非法配置拦截
    config.override_enter_deg = 200.0;
    PlannerConfig invalid;
    invalid.dynamic_window = config;
    require(!validPlannerConfig(invalid), "invalid dynamic window must be rejected");
    std::cout << "dynamic_window_smoke: passed\n";
  } catch (const std::exception& error) {
    std::cerr << "dynamic_window_smoke: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
