#include "l2_estimation/armor/eskf_target.hpp"
#include "l3_planning/dynamic_window_policy.hpp"
#include "l3_planning/planner.hpp"
#include "l3_planning/planner_config.hpp"
#include "l4_control/fire_decision.hpp"
#include "runtime/l4_target_adapter.hpp"

#include <Eigen/Core>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <deque>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct AxisConfig {
  double delay_s{0.02};
  double wn_rad_s{28.0};
  double zeta{0.85};
  double max_vel_rad_s{12.0};
  double max_accel_rad_s2{45.0};
  double friction_rad_s2{0.5};
};

struct PlantConfig {
  AxisConfig yaw;
  AxisConfig pitch;
};

struct AxisState {
  double angle{0.0};
  double velocity{0.0};
  double acceleration{0.0};
  double previous_command{0.0};
  double filtered_command_velocity{0.0};
  std::deque<std::array<double, 3>> command_history;
};

class GimbalPlant {
public:
  explicit GimbalPlant(PlantConfig config) : config_(std::move(config))
  {
    yaw_.command_history.push_back({0.0, 0.0, 0.0});
    pitch_.command_history.push_back({0.0, 0.0, 0.0});
  }

  void step(double yaw_command, double pitch_command)
  {
    enqueue(yaw_, yaw_command);
    enqueue(pitch_, pitch_command);
    constexpr int kSubsteps = 10;
    constexpr double kDt = 0.001;
    for (int index = 0; index < kSubsteps; ++index) {
      time_s_ += kDt;
      integrate(yaw_, config_.yaw, kDt, time_s_);
      integrate(pitch_, config_.pitch, kDt, time_s_);
    }
  }

  const AxisState& yaw() const { return yaw_; }
  const AxisState& pitch() const { return pitch_; }

private:
  void enqueue(AxisState& state, double command)
  {
    constexpr double kCommandPeriod = 0.01;
    constexpr double kVelocitySmoothing = 0.35;
    const double raw_velocity = (command - state.previous_command) / kCommandPeriod;
    state.filtered_command_velocity += kVelocitySmoothing
      * (raw_velocity - state.filtered_command_velocity);
    state.previous_command = command;
    state.command_history.push_back({time_s_, command, state.filtered_command_velocity});
    while (state.command_history.size() > 2
           && state.command_history[1][0] < time_s_ - 0.2) {
      state.command_history.pop_front();
    }
  }

  static std::array<double, 2> delayedInput(
    const AxisState& state, double sample_time, double delay_s)
  {
    const double query_time = sample_time - delay_s;
    if (query_time <= state.command_history.front()[0]) {
      return {state.command_history.front()[1], state.command_history.front()[2]};
    }
    for (std::size_t index = 1; index < state.command_history.size(); ++index) {
      const auto& previous = state.command_history[index - 1];
      const auto& next = state.command_history[index];
      if (query_time <= next[0]) {
        const double ratio = (query_time - previous[0]) / (next[0] - previous[0]);
        return {previous[1] + ratio * (next[1] - previous[1]),
                previous[2] + ratio * (next[2] - previous[2])};
      }
    }
    const auto& latest = state.command_history.back();
    return {latest[1], latest[2]};
  }

  static void integrate(AxisState& state, const AxisConfig& config, double dt, double time_s)
  {
    const auto [command, command_velocity] = delayedInput(state, time_s, config.delay_s);
    double acceleration = config.wn_rad_s * config.wn_rad_s * (command - state.angle)
      + 2.0 * config.zeta * config.wn_rad_s * (command_velocity - state.velocity)
      - config.friction_rad_s2 * std::tanh(state.velocity / 0.05);
    acceleration = std::clamp(acceleration, -config.max_accel_rad_s2, config.max_accel_rad_s2);
    state.velocity = std::clamp(state.velocity + acceleration * dt,
                                -config.max_vel_rad_s, config.max_vel_rad_s);
    state.angle += state.velocity * dt;
    state.acceleration = acceleration;
  }

  PlantConfig config_;
  AxisState yaw_;
  AxisState pitch_;
  double time_s_{0.0};
};

struct Scenario {
  double distance{3.0};
  double omega{2.0};
  double radius{0.26};
  double radius_difference{0.0};
  double height_difference{0.0};
  double lateral_velocity{0.0};
  double radial_velocity{0.0};
  double bullet_speed{25.0};
  double launch_delay_s{0.02};
  double observation_noise{0.0};
  double state_noise{0.0};
  L3Estimation::ArmorName name{L3Estimation::ArmorName::Infantry3};
};

struct Metrics {
  double hit_fire_ratio{0.0};
  double fire_ratio{0.0};
  double miss_rate{0.0};
  double edge_penalty{0.0};
  double acc_rms{0.0};
  double score{0.0};
};

void require(bool condition, const std::string& message)
{
  if (!condition) throw std::runtime_error(message);
}

AxisConfig readAxis(const YAML::Node& root, const std::string& name)
{
  const auto axis = root[name];
  require(axis && axis.IsMap(), "gimbal plant YAML is missing axis: " + name);
  for (const char* key : {"delay_s", "wn_rad_s", "zeta", "max_vel_rad_s",
                          "max_accel_rad_s2", "friction_rad_s2"}) {
    require(static_cast<bool>(axis[key]), "gimbal plant YAML is missing " + name + "." + key);
  }
  AxisConfig config;
  config.delay_s = axis["delay_s"].as<double>();
  config.wn_rad_s = axis["wn_rad_s"].as<double>();
  config.zeta = axis["zeta"].as<double>();
  config.max_vel_rad_s = axis["max_vel_rad_s"].as<double>();
  config.max_accel_rad_s2 = axis["max_accel_rad_s2"].as<double>();
  config.friction_rad_s2 = axis["friction_rad_s2"].as<double>();
  require(config.delay_s >= 0.0 && config.wn_rad_s > 0.0 && config.zeta > 0.0
          && config.max_vel_rad_s > 0.0 && config.max_accel_rad_s2 > 0.0
          && config.friction_rad_s2 >= 0.0
          && std::isfinite(config.delay_s) && std::isfinite(config.wn_rad_s)
          && std::isfinite(config.zeta) && std::isfinite(config.max_vel_rad_s)
          && std::isfinite(config.max_accel_rad_s2) && std::isfinite(config.friction_rad_s2),
          "invalid gimbal plant YAML values for " + name);
  return config;
}

PlantConfig loadPlant(const std::string& path)
{
  const auto root = YAML::LoadFile(path);
  PlantConfig config;
  config.yaw = readAxis(root, "yaw");
  config.pitch = readAxis(root, "pitch");
  require(root["yaw"] && root["pitch"], "gimbal plant YAML must define yaw and pitch");
  return config;
}

L3Estimation::EskfTarget makeTarget(
  const Scenario& scenario, double time_s, double yaw_offset, double distance_offset,
  double lateral_offset)
{
  const double safe_time = std::max(time_s, 0.01);
  const Eigen::Vector3d velocity(
    scenario.radial_velocity, scenario.lateral_velocity + lateral_offset / safe_time, 0.0);
  const double center_x = scenario.distance + scenario.radial_velocity * time_s + distance_offset;
  const double center_yaw = scenario.omega * time_s + yaw_offset;
  (void)lateral_offset;
  L3Estimation::EskfTarget target(
    scenario.name, center_x - velocity.x() * time_s, scenario.omega,
    scenario.radius,
    center_yaw - scenario.omega * time_s,
    scenario.height_difference, velocity);
  target.setSyntheticRadius2(scenario.radius + scenario.radius_difference);
  target.setSyntheticCovariance(
    L3Estimation::EskfTarget::Filter::MatrixXX::Identity() * 1e-6);
  if (time_s > 0.0) {
    target.predict(Clock::time_point{} + std::chrono::duration_cast<Clock::duration>(
      std::chrono::duration<double>(time_s)));
  }
  return target;
}

struct EpisodeSpec {
  enum class Kind { Fixed, CenterLock, AnalyticDyn, OverrideU, MlpDyn } kind{Kind::Fixed};
  std::array<double, 3> override_u{0.5, 0.5, 0.5};
  std::string mlp_model_path{};
  int steps{350};
  int warmup_steps{50};
  unsigned int seed{0x17A11U};
};

Metrics runEpisodeWithTuning(
  const L4Planning::PlannerTuning& base_tuning,
  const Scenario& scenario,
  const PlantConfig& plant_config,
  const EpisodeSpec& spec,
  bool stop_fire_on_aim_error)
{
  auto tuning = base_tuning;
  tuning.default_bullet_speed = scenario.bullet_speed;
  tuning.latency.high_speed_fire_delay = scenario.launch_delay_s;
  tuning.latency.low_speed_fire_delay = scenario.launch_delay_s;
  tuning.planner.normal_enter_angle = 70.0;
  tuning.planner.normal_leave_angle = 40.0;
  tuning.planner.center_aim.enable = (spec.kind == EpisodeSpec::Kind::CenterLock);
  tuning.planner.center_aim.enter_spin_rps = 0.0;
  tuning.planner.center_aim.exit_spin_rps = 0.0;

  auto& dw = tuning.planner.dynamic_window;
  dw.enable = (spec.kind == EpisodeSpec::Kind::AnalyticDyn
               || spec.kind == EpisodeSpec::Kind::OverrideU
               || spec.kind == EpisodeSpec::Kind::MlpDyn);
  dw.override_enable = (spec.kind == EpisodeSpec::Kind::OverrideU);
  if (spec.kind == EpisodeSpec::Kind::AnalyticDyn) {
    dw.mode = L4Planning::DynamicWindowMode::Analytic;
  } else if (spec.kind == EpisodeSpec::Kind::MlpDyn) {
    dw.mode = L4Planning::DynamicWindowMode::Mlp;
    dw.model_path = spec.mlp_model_path;
  } else if (spec.kind == EpisodeSpec::Kind::OverrideU) {
    const int armor_count = (scenario.name == L3Estimation::ArmorName::Outpost) ? 3 : 4;
    const double spacing_deg = 360.0 / static_cast<double>(armor_count);
    const double span_deg = std::clamp(spec.override_u[0] * spacing_deg, 0.0, spacing_deg);
    const double bias = 0.2 + 0.6 * std::clamp(spec.override_u[1], 0.0, 1.0);
    const double enter_deg = std::clamp(bias * span_deg, 0.0, dw.max_enter_angle_deg);
    const double leave_deg = std::clamp(span_deg - enter_deg, 0.0, dw.max_leave_angle_deg);
    const double wait_deg = -(1.0 - std::clamp(spec.override_u[2], 0.0, 1.0)) * enter_deg;
    dw.override_enter_deg = enter_deg;
    dw.override_leave_deg = leave_deg;
    dw.override_wait_deg = wait_deg;
  }

  L4Planning::Planner planner(tuning.planner);
  L4Planning::PlannerContext context;
  context.config = tuning.planner;
  context.latency = tuning.latency;
  context.armor_score_weights = tuning.armor_score_weights;
  context.facing_angle_good = tuning.facing_angle_good;
  context.facing_angle_bad = tuning.facing_angle_bad;

  L5Control::FireConfig fire_config;
  fire_config.shoot_enable = true;
  fire_config.stop_fire_on_aim_error = stop_fire_on_aim_error;
  fire_config.armor_width_small = 0.135;
  fire_config.armor_height = 0.125;
  L5Control::FireDecider fire_decider(fire_config);
  GimbalPlant plant(plant_config);
  std::mt19937 random(spec.seed);
  std::normal_distribution<double> noise(0.0, 1.0);
  const int kSteps = spec.steps;
  const int kWarmupSteps = spec.warmup_steps;
  int fire_count = 0;
  int hit_fire_count = 0;
  int missed_fire_count = 0;
  int scored_frames = 0;
  double edge_sum = 0.0;
  double acceleration_square_sum = 0.0;
  double command_yaw = 0.0;
  double command_pitch = 0.0;

  for (int step = 0; step < kSteps; ++step) {
    const double time_s = static_cast<double>(step) * 0.01;
    const auto timestamp = Clock::time_point{} + std::chrono::duration_cast<Clock::duration>(
      std::chrono::duration<double>(time_s));
    const auto truth = makeTarget(scenario, time_s, 0.0, 0.0, 0.0);
    const double observation_sigma = scenario.observation_noise;
    const double state_sigma = std::hypot(observation_sigma, scenario.state_noise);
    auto estimate = makeTarget(scenario, time_s,
      state_sigma * noise(random), state_sigma * noise(random),
      state_sigma * noise(random));
    L1Sensor::RobotState robot;
    robot.timestamp = timestamp;
    robot.bullet_speed = scenario.bullet_speed;
    robot.rpy.yaw = plant.yaw().angle;
    robot.rpy.pitch = -plant.pitch().angle;
    context.planning_time = timestamp;
    const auto plan = planner.plan(runtime::toL4TargetState(estimate), robot, context);
    if (plan.valid) {
      if (plan.using_MPC && !plan.samples.empty()) {
        command_yaw = plan.samples.front().yaw;
        command_pitch = plan.samples.front().pitch;
      } else {
        command_yaw = plan.yaw;
        command_pitch = plan.pitch;
      }
    }

    L5Control::FireInput input;
    input.target = truth;
    input.track_state = L3Estimation::TrackState::Tracking;
    input.plan = plan;
    input.actual_yaw = plant.yaw().angle;
    input.actual_pitch = plant.pitch().angle;
    input.compute_hit_diagnostics = true;
    const auto decision = fire_decider.decide(input);
    if (step >= kWarmupSteps) {
      ++scored_frames;
      if (decision.shoot) {
        ++fire_count;
        if (decision.hit_inside_plate) {
          ++hit_fire_count;
          const double half_width = 0.5 * fire_config.armor_width_small;
          const double normalized_u = std::abs(decision.predicted_hit_uv.x()) / half_width;
          edge_sum += std::pow(std::max(0.0, normalized_u - 0.7), 2.0);
        } else {
          ++missed_fire_count;
        }
      }
      acceleration_square_sum += std::pow(plant.yaw().acceleration, 2.0)
        + std::pow(plant.pitch().acceleration, 2.0);
    }
    plant.step(command_yaw, command_pitch);
  }

  Metrics metrics;
  metrics.hit_fire_ratio = static_cast<double>(hit_fire_count) / scored_frames;
  metrics.fire_ratio = static_cast<double>(fire_count) / scored_frames;
  metrics.miss_rate = static_cast<double>(missed_fire_count) / std::max(1, fire_count);
  metrics.edge_penalty = static_cast<double>(edge_sum) / std::max(1, hit_fire_count);
  metrics.acc_rms = std::sqrt(acceleration_square_sum / scored_frames);
  metrics.score = metrics.hit_fire_ratio - 0.6 * (metrics.fire_ratio - metrics.hit_fire_ratio)
    - 0.15 * metrics.edge_penalty - 1e-4 * metrics.acc_rms;
  return metrics;
}

Metrics runEpisode(const Scenario& scenario, const PlantConfig& plant_config, bool center_lock,
                   bool stop_fire_on_aim_error, bool analytic_dynamic = false)
{
  static const auto kBaseTuning = L4Planning::loadPlannerTuning("config/planner_config.yaml");
  EpisodeSpec spec;
  spec.kind = center_lock ? EpisodeSpec::Kind::CenterLock
    : analytic_dynamic ? EpisodeSpec::Kind::AnalyticDyn : EpisodeSpec::Kind::Fixed;
  return runEpisodeWithTuning(kBaseTuning, scenario, plant_config, spec, stop_fire_on_aim_error);
}

int runGenerateDataset(
  const PlantConfig& base_plant,
  const std::string& output,
  int num_scenarios,
  int candidates_per_scenario,
  bool stop_fire_on_aim_error)
{
  const auto base_tuning = L4Planning::loadPlannerTuning("config/planner_config.yaml");
  const auto parent = std::filesystem::path(output).parent_path();
  if (!parent.empty()) std::filesystem::create_directories(parent);

  // 预生成全部工况（分层采样 + 覆盖 17mm 步兵与前哨站）
  std::vector<Scenario> scenarios(static_cast<std::size_t>(num_scenarios));
  std::mt19937 gen(20261222U);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  for (int i = 0; i < num_scenarios; ++i) {
    Scenario s;
    // 对 1/d 均匀采样以密集覆盖近中距高甩动区间
    const double inv_d = 1.0 / 7.5 + (1.0 / 1.2 - 1.0 / 7.5) * u01(gen);
    s.distance = 1.0 / inv_d;
    // 分段加密采样 omega：45% 落在关键低中速相变带 [0.2, 3.5]，35% 落在 [3.5, 8.0]，20% 落在 [8.0, 14.0]
    const double w_band = (i + 0.5) / num_scenarios;
    if (w_band < 0.45) {
      s.omega = 0.2 + 3.3 * u01(gen);
    } else if (w_band < 0.80) {
      s.omega = 3.5 + 4.5 * u01(gen);
    } else {
      s.omega = 8.0 + 6.0 * u01(gen);
    }
    s.radius = 0.20 + 0.14 * u01(gen);
    s.radius_difference = (u01(gen) - 0.5) * 0.08;
    s.height_difference = 0.08 * u01(gen);
    s.lateral_velocity = (u01(gen) - 0.5) * 3.0;
    s.radial_velocity = (u01(gen) - 0.5) * 2.0;
    s.bullet_speed = 23.0 + 4.0 * u01(gen);
    s.launch_delay_s = 0.015 + 0.020 * u01(gen);
    s.state_noise = 0.004 + 0.008 * u01(gen);
    const double kind_r = u01(gen);
    if (kind_r < 0.15) {
      s.name = L3Estimation::ArmorName::Outpost;
      s.radius = 0.2765;
      s.radius_difference = 0.0;
      s.lateral_velocity = 0.0;
      s.radial_velocity = 0.0;
    } else if (kind_r < 0.30) {
      s.name = L3Estimation::ArmorName::Hero;
    } else {
      s.name = L3Estimation::ArmorName::Infantry3;
    }
    scenarios[static_cast<std::size_t>(i)] = s;
  }

  // 固定锚点 + 随机候选 (u0, u1, u2)
  const std::vector<std::array<double, 3>> anchor_candidates{
    {0.02, 0.50, 1.00}, // center lock
    {0.12, 0.65, 0.20},
    {0.22, 0.65, 0.25},
    {0.35, 0.65, 0.25},
    {0.50, 0.65, 0.25},
    {0.70, 0.65, 0.20},
    {0.99, 0.68, 0.20}, // full wide seamless window
    {0.25, 0.45, 0.50},
    {0.45, 0.80, 0.10},
    {0.85, 0.60, 0.25},
  };

  struct Row {
    std::array<double, 13> x;
    std::array<double, 3> u;
    double score;
  };
  std::vector<Row> all_rows;
  all_rows.reserve(static_cast<std::size_t>(num_scenarios * candidates_per_scenario));
  std::mutex rows_mutex;
  std::atomic<int> next_idx{0};

  const unsigned int num_threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
  std::vector<std::thread> workers;
  workers.reserve(num_threads);
  for (unsigned int tid = 0; tid < num_threads; ++tid) {
    workers.emplace_back([&]() {
      std::uniform_real_distribution<double> ru(0.0, 1.0);
      std::vector<Row> local_rows;
      while (true) {
        const int idx = next_idx.fetch_add(1);
        if (idx >= num_scenarios) break;
        std::mt19937 rng(9001U + idx * 7919U);
        const Scenario& sc = scenarios[static_cast<std::size_t>(idx)];
        const auto target0 = makeTarget(sc, 0.0, 0.0, 0.0, 0.0);
        L1Sensor::RobotState r0;
        r0.bullet_speed = sc.bullet_speed;
        const auto l4_target = runtime::toL4TargetState(target0);
        if (!l4_target.has_value()) continue;
        const auto feat = L4Planning::extractDynamicWindowFeatures(
          *l4_target, r0, Eigen::Vector3d::Zero(), sc.launch_delay_s);
        const auto x_vec = feat.packFeatures();

        // 域随机化：2 组云台扰动取平均得分
        std::array<PlantConfig, 2> dr_plants{base_plant, base_plant};
        for (auto& p : dr_plants) {
          const double s_wn = 0.85 + 0.30 * ru(rng);
          const double s_zeta = 0.85 + 0.30 * ru(rng);
          const double s_delay = 0.85 + 0.30 * ru(rng);
          p.yaw.wn_rad_s *= s_wn;
          p.yaw.zeta *= s_zeta;
          p.yaw.delay_s *= s_delay;
          p.pitch.wn_rad_s *= s_wn;
          p.pitch.zeta *= s_zeta;
        }

        for (int c = 0; c < candidates_per_scenario; ++c) {
          std::array<double, 3> u;
          if (c < static_cast<int>(anchor_candidates.size())) {
            u = anchor_candidates[static_cast<std::size_t>(c)];
          } else {
            u = {0.02 + 0.96 * ru(rng), ru(rng), ru(rng)};
          }
          EpisodeSpec spec;
          spec.kind = EpisodeSpec::Kind::OverrideU;
          spec.override_u = u;
          spec.steps = 250;        // 2.0s scored + 0.5s warmup
          spec.warmup_steps = 50;
          double score_sum = 0.0;
          for (int d = 0; d < 2; ++d) {
            spec.seed = static_cast<unsigned int>(idx * 131 + d);
            const auto m = runEpisodeWithTuning(
              base_tuning, sc, dr_plants[static_cast<std::size_t>(d)], spec, stop_fire_on_aim_error);
            score_sum += m.score;
          }
          local_rows.push_back(Row{x_vec, u, 0.5 * score_sum});
        }
      }
      std::lock_guard<std::mutex> lock(rows_mutex);
      all_rows.insert(all_rows.end(), local_rows.begin(), local_rows.end());
    });
  }
  for (auto& w : workers) w.join();
  std::sort(all_rows.begin(), all_rows.end(), [](const Row& a, const Row& b) {
    return a.x == b.x ? a.u < b.u : a.x < b.x;
  });

  std::ofstream csv(output);
  require(static_cast<bool>(csv), "cannot open dataset CSV: " + output);
  csv << "f0,f1,f2,f3,f4,f5,f6,f7,f8,f9,f10,f11,f12,u0,u1,u2,score\n";
  csv << std::fixed << std::setprecision(6);
  for (const auto& r : all_rows) {
    for (int i = 0; i < 13; ++i) csv << r.x[static_cast<std::size_t>(i)] << ',';
    csv << r.u[0] << ',' << r.u[1] << ',' << r.u[2] << ',' << r.score << '\n';
  }
  std::cout << "Generated dataset: rows=" << all_rows.size()
            << " scenarios=" << num_scenarios
            << " threads=" << num_threads
            << " -> " << output << '\n';
  return 0;
}

int runEvalMlp(
  const PlantConfig& plant_config,
  const std::string& mlp_path,
  const std::string& output,
  bool stop_fire_on_aim_error)
{
  const auto base_tuning = L4Planning::loadPlannerTuning("config/planner_config.yaml");
  const auto parent = std::filesystem::path(output).parent_path();
  if (!parent.empty()) std::filesystem::create_directories(parent);
  L4Planning::DynamicWindowMlpModel model;
  require(model.loadFromFile(mlp_path), "cannot load evaluation model: " + mlp_path);
  constexpr std::array<double, 7> distances{1.5, 2.0, 2.5, 3.0, 4.0, 5.5, 7.0};
  constexpr std::array<double, 7> rates{0.5, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0};
  std::ofstream csv(output);
  require(static_cast<bool>(csv), "cannot open CSV output: " + output);
  csv << "distance,omega,mode,hit_fire_ratio,fire_ratio,miss_rate,edge_penalty,acc_rms,score\n";

  const std::array<std::string, 4> names{"fixed_70_40", "center_lock", "analytic_dyn", "mlp_dyn"};
  std::array<double, 4> sum_hf{}, sum_miss{}, sum_acc{}, sum_score{};
  int count = 0;
  for (const double distance : distances) {
    std::vector<std::future<std::array<Metrics, 4>>> jobs;
    for (const double rate : rates) {
      jobs.emplace_back(std::async(std::launch::async, [&, distance, rate] {
        Scenario sc;
        sc.distance = distance;
        sc.omega = rate;
        std::array<Metrics, 4> metrics{};
        constexpr std::array kinds{EpisodeSpec::Kind::Fixed, EpisodeSpec::Kind::CenterLock,
                                   EpisodeSpec::Kind::AnalyticDyn, EpisodeSpec::Kind::MlpDyn};
        for (std::size_t m = 0; m < kinds.size(); ++m) {
          EpisodeSpec spec;
          spec.kind = kinds[m];
          spec.mlp_model_path = mlp_path;
          metrics[m] = runEpisodeWithTuning(base_tuning, sc, plant_config, spec, stop_fire_on_aim_error);
        }
        return metrics;
      }));
    }
    std::size_t idx = 0;
    for (const double rate : rates) {
      const auto metrics = jobs[idx++].get();
      ++count;
      for (int m = 0; m < 4; ++m) {
        const auto& res = metrics[m];
        sum_hf[static_cast<std::size_t>(m)] += res.hit_fire_ratio;
        sum_miss[static_cast<std::size_t>(m)] += res.miss_rate;
        sum_acc[static_cast<std::size_t>(m)] += res.acc_rms;
        sum_score[static_cast<std::size_t>(m)] += res.score;
        csv << distance << ',' << rate << ',' << names[static_cast<std::size_t>(m)] << ','
            << res.hit_fire_ratio << ',' << res.fire_ratio << ',' << res.miss_rate << ','
            << res.edge_penalty << ',' << res.acc_rms << ',' << res.score << '\n';
      }
    }
  }
  std::cout << "=== 4-Way A/B Summary (n=" << count << ") ===\n";
  for (int m = 0; m < 4; ++m) {
    std::cout << std::left << std::setw(14) << names[static_cast<std::size_t>(m)]
              << " mean_hit_fire=" << std::fixed << std::setprecision(4) << (sum_hf[m] / count)
              << " mean_miss=" << (sum_miss[m] / count)
              << " mean_acc=" << (sum_acc[m] / count)
              << " mean_score=" << (sum_score[m] / count) << '\n';
  }
  return 0;
}

void printMetrics(const std::string& name, const Metrics& metrics)
{
  std::cout << std::left << std::setw(16) << name
            << " hit_fire=" << std::fixed << std::setprecision(4) << metrics.hit_fire_ratio
            << " fire=" << metrics.fire_ratio << " miss=" << metrics.miss_rate
            << " edge=" << metrics.edge_penalty << " acc_rms=" << metrics.acc_rms
            << " score=" << metrics.score << '\n';
}

int runSmoke(const PlantConfig& plant_config, bool stop_fire_on_aim_error)
{
  const std::array<Scenario, 3> scenarios{{
    {.distance = 7.0, .omega = 0.5},
    {.distance = 2.0, .omega = 4.0},
    {.distance = 2.0, .omega = 10.0},
  }};
  std::array<Metrics, 3> metrics{};
  for (std::size_t index = 0; index < scenarios.size(); ++index) {
    metrics[index] = runEpisode(scenarios[index], plant_config, false, stop_fire_on_aim_error);
    require(std::isfinite(metrics[index].score) && std::isfinite(metrics[index].hit_fire_ratio)
            && std::isfinite(metrics[index].fire_ratio) && std::isfinite(metrics[index].miss_rate)
            && std::isfinite(metrics[index].edge_penalty) && std::isfinite(metrics[index].acc_rms),
            "smoke produced non-finite metrics");
    printMetrics("smoke_" + std::to_string(index), metrics[index]);
  }
  require(metrics[2].hit_fire_ratio <= metrics[1].hit_fire_ratio + 0.25,
          "high-spin hit ratio trend is physically implausible");
  return 0;
}

int runBaseline(const PlantConfig& plant_config, const std::string& output,
                bool stop_fire_on_aim_error)
{
  constexpr std::array<double, 7> distances{1.5, 2.0, 2.5, 3.0, 4.0, 5.5, 7.0};
  constexpr std::array<double, 7> rates{0.5, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0};
  std::ofstream csv(output);
  require(static_cast<bool>(csv), "cannot open CSV output: " + output);
  csv << "distance,omega,mode,hit_fire_ratio,fire_ratio,miss_rate,edge_penalty,acc_rms,score\n";
  std::cout << "distance omega mode             hit_fire fire miss edge acc_rms score\n";
  for (const double distance : distances) {
    for (const double rate : rates) {
      Scenario scenario;
      scenario.distance = distance;
      scenario.omega = rate;
      for (const int mode_index : {0, 1, 2}) {
        const bool center_lock = mode_index == 1;
        const bool analytic_dynamic = mode_index == 2;
        const Metrics metrics = runEpisode(
          scenario, plant_config, center_lock, stop_fire_on_aim_error, analytic_dynamic);
        const std::string mode = mode_index == 1 ? "center_lock"
          : mode_index == 2 ? "analytic_dyn" : "fixed_70_40";
        std::cout << std::fixed << std::setprecision(1) << distance << ' ' << std::setw(5) << rate << ' ';
        printMetrics(mode, metrics);
        csv << distance << ',' << rate << ',' << mode << ',' << metrics.hit_fire_ratio << ','
            << metrics.fire_ratio << ',' << metrics.miss_rate << ',' << metrics.edge_penalty << ','
            << metrics.acc_rms << ',' << metrics.score << '\n';
      }
    }
  }
  return 0;
}

} // namespace

int main(int argc, char** argv)
{
  try {
    bool smoke = false;
    bool baseline = false;
    bool generate_dataset = false;
    bool eval_mlp = false;
    bool stop_fire_on_aim_error = true;
    int num_scenarios = 600;
    int candidates_per_scenario = 20;
    std::string plant_path = "config/gimbal_plant.yaml";
    std::string output_path = "build/dynamic_window/baseline.csv";
    std::string mlp_path = "model/planning/dynamic_window_mlp.yaml";
    for (int index = 1; index < argc; ++index) {
      const std::string argument = argv[index];
      if (argument == "--smoke") smoke = true;
      else if (argument == "--baseline") baseline = true;
      else if (argument == "--generate-dataset") generate_dataset = true;
      else if (argument == "--eval-mlp" && index + 1 < argc) { eval_mlp = true; mlp_path = argv[++index]; }
      else if (argument == "--scenarios" && index + 1 < argc) num_scenarios = std::stoi(argv[++index]);
      else if (argument == "--candidates" && index + 1 < argc) candidates_per_scenario = std::stoi(argv[++index]);
      else if (argument == "--plant" && index + 1 < argc) plant_path = argv[++index];
      else if (argument == "--out" && index + 1 < argc) output_path = argv[++index];
      else if (argument == "--no-aim-error-gate") stop_fire_on_aim_error = false;
      else throw std::runtime_error("unknown or incomplete argument: " + argument);
    }
    const int modes = static_cast<int>(smoke) + static_cast<int>(baseline)
      + static_cast<int>(generate_dataset) + static_cast<int>(eval_mlp);
    require(modes == 1, "select exactly one of --smoke, --baseline, --generate-dataset, or --eval-mlp");
    if (baseline) {
      const auto output_parent = std::filesystem::path(output_path).parent_path();
      if (!output_parent.empty()) std::filesystem::create_directories(output_parent);
    }
    const auto plant_config = loadPlant(plant_path);
    if (smoke) return runSmoke(plant_config, stop_fire_on_aim_error);
    if (baseline) return runBaseline(plant_config, output_path, stop_fire_on_aim_error);
    if (generate_dataset) {
      return runGenerateDataset(
        plant_config, output_path, num_scenarios, candidates_per_scenario, stop_fire_on_aim_error);
    }
    return runEvalMlp(plant_config, mlp_path, output_path, stop_fire_on_aim_error);
  } catch (const std::exception& error) {
    std::cerr << "dynamic_window_bench: " << error.what() << '\n';
    return 1;
  }
}
