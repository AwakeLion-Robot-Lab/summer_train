// Offline A/B of the production vision stage and bounded handoff. Uses fixed
// image/pose/planning timestamps to check output equivalence across scheduling.
// No USB, serial I/O, imshow or frame dropping; this is NOT end-to-end latency.
#define main autoAimExecutableMain
#include "../src/runtime/auto_aim_runtime.cpp"
#undef main

#include <bit>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <numeric>

namespace {
struct ReplayPose {
  Eigen::Quaterniond pose{Eigen::Quaterniond::Identity()};
  std::optional<Eigen::Quaterniond> roiPosePreview(Clock::time_point) const { return std::nullopt; }
  bool waitPoseUntil(Clock::time_point, Clock::time_point) const { return true; }
  std::optional<Eigen::Quaterniond> gimbalPoseAt(Clock::time_point) const {
    return pose;
  }
};

// 同一帧只执行一次检测和滤波，两个规划器独立维护跨帧状态。
void compareWindows(cv::VideoCapture& video, std::filesystem::path path,
                    const runtime::AutoAimConfig& config,
                    const L1Sensor::CameraCalibration& calibration,
                    const L4Planning::PlannerTuning& tuning, int stop_frame) {
  std::ifstream poses(path.replace_extension(".txt"));
  const auto rotation = L1Sensor::loadSerialConfig("config/serial_config.yaml").R_imu_barrel;
  auto detector = runtime::makeDetector(config);
  std::optional<L3Estimation::EskfTracker> tracker;
  tracker.emplace(calibration, config.armor, config.ieskf_tracker, config.ieskf_target);
  L4Planning::PlannerContext ctx;
  ctx.config = tuning.planner;
  ctx.latency = tuning.latency;
  ctx.armor_score_weights = tuning.armor_score_weights;
  ctx.facing_angle_good = tuning.facing_angle_good;
  ctx.facing_angle_bad = tuning.facing_angle_bad;
  std::array<L4Planning::Planner, 2> planners;
  std::array<std::vector<double>, 2> durations;
  std::array<int, 2> valid{};
  std::array<std::optional<double>, 2> last_yaw{};
  std::array<double, 2> last_delta{}, max_reversal{};
  std::array<int, 2> reversals{};
  std::array<int, 2> previous_id{-1, -1}, older_id{-1, -1}, switch_backs{};
  int frames = 0, lost = 0, active = 0, switches = 0, violations = 0;
  std::optional<L4Planning::DynamicWindow> previous;
  double last_time = -1.0;
  Eigen::Vector3d max_step = Eigen::Vector3d::Zero();
  cv::Mat stopped;
  ReplayPose stopped_pose;
  std::array<int, 2> changes{}, settled{}, last_plate{-1, -1};
  std::array<double, 2> min_yaw{1e9, 1e9}, max_yaw{-1e9, -1e9};
  int dual = 0;
  while (true) {
    ArmorVisionPacket packet;
    if (!stopped.empty()) {
      if (frames > stop_frame + 160) break;
      packet.image = stopped.clone();
    } else if (!video.read(packet.image)) break;
    double t, w, x, y, z;
    if (!(poses >> t >> w >> x >> y >> z) || !std::isfinite(t) || t <= last_time)
      throw std::runtime_error("录像姿态或时间戳无效");
    ReplayPose source;
    source.pose = Eigen::Quaterniond(w, x, y, z);
    if (!source.pose.coeffs().allFinite() || source.pose.squaredNorm() < 1e-12)
      throw std::runtime_error("录像四元数无效");
    if (!rotation.isIdentity(0.0))
      source.pose = Eigen::Quaterniond(source.pose.toRotationMatrix() * rotation);
    // 复用同一曝光图像与姿态，按原始时间间隔模拟突然停转。
    if (frames == stop_frame) {
      stopped = packet.image.clone();
      stopped_pose = source;
    } else if (!stopped.empty()) {
      source = stopped_pose;
    }
    packet.timing.captured_at = Clock::time_point(std::chrono::seconds(1000)) +
      std::chrono::microseconds(static_cast<long long>(t * 1e6));
    packet.timing.ready_at = Clock::now();
    auto& state = packet.state.emplace();
    state.enemy_color = L1Sensor::EnemyColor::Blue;
    state.mode = L1Sensor::WorkMode::AutoAim;
    state.bullet_speed = tuning.default_bullet_speed;
    state.timestamp = packet.timing.captured_at;
    const auto angles = L6Telemetry::eulers(source.pose.toRotationMatrix(), 2, 1, 0);
    state.rpy.yaw = angles[0];
    state.rpy.pitch = angles[1];
    state.rpy.roll = angles[2];
    processArmorVision(packet, detector, tracker, source, true, 20);
    const bool steady = !stopped.empty() && frames > stop_frame + 60;
    if (steady && packet.perception.armors.size() >= 2) ++dual;
    lost += packet.track_state == L3Estimation::TrackState::TempLost;
    const auto target = runtime::toL4TargetState(packet.target);
    ctx.planning_time = state.timestamp;
    for (int j = 0; j < 2; ++j) {
      const int mode = (frames + j) % 2;
      ctx.config.dynamic_window.enable = mode == 1;
      const auto start = Clock::now();
      const auto plan = planners[mode].plan(target, state, ctx);
      const auto ms = milliseconds(Clock::now(), start);
      if (target) durations[mode].push_back(ms);
      valid[mode] += plan.valid;
      // 连续三帧反向摆动，取往返两次位移中较小的一次，排除单向跟随。
      if (plan.valid && last_yaw[mode] && t - last_time <= 0.03) {
        const double delta = std::remainder(plan.yaw - *last_yaw[mode], 2 * std::numbers::pi)
          * 180.0 / std::numbers::pi;
        if (delta * last_delta[mode] < 0.0) {
          const double swing = std::min(std::abs(delta), std::abs(last_delta[mode]));
          max_reversal[mode] = std::max(max_reversal[mode], swing);
          reversals[mode] += swing > 0.2;
          if (swing > 0.2 && older_id[mode] == plan.armor_id
              && previous_id[mode] != plan.armor_id) ++switch_backs[mode];
          if (swing > 0.2 && mode && target) {
            std::cout << "reversal frame=" << frames << " ids=" << older_id[mode]
                      << ',' << previous_id[mode] << ',' << plan.armor_id
                      << " deg=" << swing << " rate=" << target->yaw_rate
                      << " mpc=" << plan.using_MPC << " matches=" << packet.match_count << '\n';
          }
        }
        last_delta[mode] = delta;
      } else {
        last_delta[mode] = 0;
      }
      if (plan.valid) last_yaw[mode] = plan.yaw;
      else last_yaw[mode].reset();
      older_id[mode] = previous_id[mode];
      previous_id[mode] = plan.armor_id;
      if (steady && plan.valid) {
        if (last_plate[mode] >= 0 && plan.armor_id != last_plate[mode]) ++changes[mode];
        last_plate[mode] = plan.armor_id;
        settled[mode] += plan.tracked_ready;
        min_yaw[mode] = std::min(min_yaw[mode], plan.yaw);
        max_yaw[mode] = std::max(max_yaw[mode], plan.yaw);
      }
      if (!mode) continue;
      const auto& win = plan.dynamic_window;
      if (!win.active) {
        previous.reset();
        continue;
      }
      ++active;
      if (previous) {
        const Eigen::Vector3d delta = Eigen::Vector3d(
          win.enter_angle_rad - previous->enter_angle_rad,
          win.leave_angle_rad - previous->leave_angle_rad,
          win.wait_phase_rad - previous->wait_phase_rad).cwiseAbs() * (180.0 / std::numbers::pi);
        if (!delta.allFinite()) throw std::runtime_error("窗口角度无效");
        max_step = max_step.cwiseMax(delta);
        switches += win.center_lock != previous->center_lock;
        violations += delta.maxCoeff() > (t - last_time + 1e-6) *
          ctx.config.dynamic_window.max_rate_deg_per_s + 1e-8;
      }
      previous = win;
    }
    ++frames;
    last_time = t;
  }
  if (!active || !valid[0] || !valid[1] || durations[0].empty())
    throw std::runtime_error("录像未覆盖动态窗口规划");
  if (stop_frame >= 0) {
    if (frames != stop_frame + 161 || last_plate[0] < 0 || last_plate[1] < 0)
      throw std::runtime_error("停转测试缺少有效帧");
    std::cout << "stop=" << stop_frame << " dual=" << dual << " drops=" << tracker->dropCount();
    for (int mode : {0, 1}) {
      std::cout << (mode ? " dynamic" : " fixed") << "_changes=" << changes[mode]
                << " ready=" << settled[mode] << " yaw_pp_deg="
                << (max_yaw[mode] - min_yaw[mode]) * 180.0 / std::numbers::pi;
    }
    std::cout << '\n';
  }
  std::cout << path.stem() << " frames=" << frames << " temp_lost=" << lost
            << " drops=" << tracker->dropCount() << " active=" << active << " center_switches=" << switches
            << " max_step_deg=" << max_step.transpose() << " rate_violations=" << violations;
  for (int mode : {0, 1}) {
    auto& d = durations[mode];
    std::sort(d.begin(), d.end());
    std::cout << (mode ? " dynamic" : " fixed") << "_p95_ms="
              << d[static_cast<std::size_t>(std::ceil(0.95 * d.size())) - 1]
              << " valid=" << valid[mode] << " reversals=" << reversals[mode]
              << " switch_backs=" << switch_backs[mode] << " max_reversal_deg=" << max_reversal[mode];
  }
  std::cout << '\n';
}

struct ReplaySummary {
  std::uint64_t hash{14695981039346656037ULL};
  int targets{0}, valid_plans{0}, detections{0};
};

ReplaySummary replay(const std::vector<cv::Mat>& images, double fps,
                     const runtime::AutoAimConfig& config,
                     const L1Sensor::CameraCalibration& calibration,
                     const L4Planning::PlannerTuning& tuning, bool pipelined) {
  auto detector = runtime::makeDetector(config);
  for (int i = 0; i < 30; ++i) detector.detect(images[i % images.size()]);
  std::optional<L3Estimation::EskfTracker> tracker;
  tracker.emplace(calibration, config.armor, config.ieskf_tracker, config.ieskf_target);
  L4Planning::Planner planner(tuning.planner);
  L4Planning::PlannerContext context;
  context.config = tuning.planner;
  context.latency = tuning.latency;
  context.armor_score_weights = tuning.armor_score_weights;
  context.facing_angle_good = tuning.facing_angle_good;
  context.facing_angle_bad = tuning.facing_angle_bad;
  L5Control::Controller controller(config.fire, config.runtime.command_jump_threshold);
  L3Estimation::PnpSolver overlay_solver(calibration, config.armor);
  L1Sensor::SerialConfig serial_config;
  serial_config.enable = false;
  L1Sensor::SerialWorker serial(serial_config); // Only read telemetry counters.
  const ReplayPose poses;
  tools::plotjuggler::GimbalCommandAligner gimbal_cmd_aligner;
  int index = 0;
  const int count = static_cast<int>(images.size());
  const auto produce = [&]() -> std::optional<ArmorVisionPacket> {
    if (index == count) return std::nullopt;
    ArmorVisionPacket packet;
    packet.image = images[index].clone(); // Consumer draws; never mutate replay inputs.
    packet.timing.captured_at = Clock::time_point(std::chrono::seconds(1000)) +
      std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(index / fps));
    packet.timing.ready_at = Clock::now();
    packet.state = L1Sensor::RobotState{};
    packet.state->enemy_color = L1Sensor::EnemyColor::Blue;
    packet.state->bullet_speed = tuning.default_bullet_speed;
    packet.state->timestamp = packet.timing.captured_at;
    processArmorVision(packet, detector, tracker, poses, true, 20);
    ++index;
    return packet;
  };
  ReplaySummary result;
  const auto mix = [&](std::uint64_t v) { result.hash ^= v; result.hash *= 1099511628211ULL; };
  std::vector<double> waits, consumers, visions, preprocs, infers, decodes, sides, estimates;
  const auto consume = [&](ArmorVisionPacket packet) {
    const auto started = Clock::now();
    waits.push_back(milliseconds(started, packet.completed_at));
    visions.push_back(packet.timing.detect_ms + packet.timing.estimate_ms + packet.timing.pose_wait_ms);
    preprocs.push_back(packet.timing.detection_stages.preprocess);
    infers.push_back(packet.timing.detection_stages.infer);
    decodes.push_back(packet.timing.detection_stages.decode);
    sides.push_back(packet.timing.detection_stages.side_light);
    estimates.push_back(packet.timing.estimate_ms);
    auto state = *packet.state;
    context.planning_time = packet.timing.captured_at + std::chrono::milliseconds(10);
    state.timestamp = context.planning_time;
    const auto plan = planner.plan(runtime::toL4TargetState(packet.target), state, context);
    const auto command = controller.update(packet.target, packet.track_state, plan,
                                          Eigen::Quaterniond::Identity(), true);
    mix(static_cast<unsigned>(packet.track_state));
    mix(packet.match_count);
    mix(packet.perception.armors.size());
    result.detections += packet.perception.armors.size();
    for (const auto& armor : packet.perception.armors) {
      mix(armor.class_id); mix(static_cast<unsigned>(armor.color));
      mix(std::bit_cast<std::uint32_t>(armor.confidence));
      for (const auto& p : armor.corners) {
        mix(std::bit_cast<std::uint32_t>(p.x)); mix(std::bit_cast<std::uint32_t>(p.y));
      }
    }
    if (packet.target) {
      ++result.targets;
      for (const double value : packet.target->rawState()) mix(std::bit_cast<std::uint64_t>(value));
    }
    mix(plan.valid);
    if (plan.valid) {
      ++result.valid_plans;
      mix(std::bit_cast<std::uint64_t>(plan.yaw));
      mix(std::bit_cast<std::uint64_t>(plan.pitch));
    }
    mix(command.has_value());
    if (command) {
      mix(command->shoot);
      mix(std::bit_cast<std::uint64_t>(static_cast<double>(command->yaw)));
      mix(std::bit_cast<std::uint64_t>(static_cast<double>(command->pitch)));
    }
    // Real telemetry serialization and overlay drawing, without network or GUI.
    const double t_sec = std::chrono::duration<double>(
      packet.timing.captured_at.time_since_epoch()).count();
    const auto gimbal_cmd_sample = gimbal_cmd_aligner.update(t_sec, packet.image_pose, command);
    const auto telemetry = telemetryFrame(gimbal_cmd_sample, state, {}, packet.target,
      packet.track_state, plan, controller.lastDecision(), command.has_value(), serial,
      packet.timing.captured_at, packet.match_count, packet.tracker_drops, 0).dump();
    if (telemetry.empty()) throw std::runtime_error("empty telemetry");
    overlay_solver.set_R_world_barrel(packet.image_pose);
    L6Telemetry::drawAimOverlay(packet.image,
      {.detections = packet.perception.armors, .observations = {}, .target = packet.target,
       .track_state = packet.track_state, .plan = plan, .fire = controller.lastDecision(),
       .q_world_barrel = packet.image_pose}, overlay_solver, calibration);
    consumers.push_back(milliseconds(Clock::now(), started));
  };
  const auto started = Clock::now();
  if (pipelined) {
    runtime::SingleFramePipeline<ArmorVisionPacket> pipe(produce);
    for (int i = 0; i < count; ++i) {
      ArmorVisionPacket packet;
      if (pipe.readFor(packet, std::chrono::seconds(10)) != decltype(pipe)::ReadStatus::Value)
        throw std::runtime_error("replay handoff timed out");
      consume(std::move(packet));
    }
  } else {
    while (auto packet = produce()) consume(std::move(*packet));
  }
  const double elapsed = milliseconds(Clock::now(), started);
  const auto mean = [](const auto& values) {
    return std::accumulate(values.begin(), values.end(), 0.0) / values.size();
  };
  std::sort(waits.begin(), waits.end());
  std::cout << (pipelined ? "pipeline" : "serial") << " fps=" << count * 1000.0 / elapsed
    << " cycle_ms=" << elapsed / count << " vision_ms=" << mean(visions)
    << " (pre=" << mean(preprocs) << " inf=" << mean(infers)
    << " dec=" << mean(decodes) << " side=" << mean(sides)
    << " est=" << mean(estimates) << ")"
    << " consumer_ms=" << mean(consumers) << " wait_p95_ms=" << waits[waits.size() * 95 / 100]
    << " targets=" << result.targets << " valid_plans=" << result.valid_plans
    << " detections=" << result.detections << " hash=" << result.hash << '\n';
  if (!result.targets || !result.valid_plans) throw std::runtime_error("replay did not exercise tracking/planning");
  return result;
}
} // namespace

int main(int argc, char** argv) {
  try {
    auto config = runtime::loadAutoAimConfig("config/auto_aim.yaml");
    const bool compare = argc > 2 && std::string_view(argv[2]) == "--compare-windows";
    if (argc > 2 && !compare) config.inference.device = argv[2];
    auto tuning = L4Planning::loadPlannerTuning("config/planner_config.yaml");
    runtime::applyHeavyModeOverrides(config, tuning, config.fire);
    const auto calibration = L1Sensor::loadCameraCalibration(
      YAML::LoadFile("config/camera_config.yaml")["calibration"], "replay");
    cv::VideoCapture video(argc > 1 ? argv[1] : "video/3m_run_mid.avi");
    if (compare) {
      compareWindows(video, argv[1], config, calibration, tuning, argc > 3 ? std::stoi(argv[3]) : -1);
      return 0;
    }
    double fps = video.get(cv::CAP_PROP_FPS);
    if (!std::isfinite(fps) || fps <= 0) throw std::runtime_error("invalid video fps");
    std::vector<cv::Mat> images;
    for (int i = 0; i < 240; ++i) {
      cv::Mat frame;
      if (!video.read(frame)) break;
      images.push_back(std::move(frame));
    }
    if (images.empty()) throw std::runtime_error("no replay frames");
    std::optional<std::uint64_t> expected;
    for (const bool pipelined : {false, true, true, false}) {
      const auto result = replay(images, fps, config, calibration, tuning, pipelined);
      if (expected && result.hash != *expected) throw std::runtime_error("serial/pipeline output mismatch");
      expected = result.hash;
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
