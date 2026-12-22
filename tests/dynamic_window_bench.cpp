#include "l2_estimation/armor/eskf_target.hpp"
#include "l3_planning/planner.hpp"
#include "l3_planning/planner_config.hpp"
#include "l4_control/fire_decision.hpp"
#include "runtime/l4_target_adapter.hpp"

#include <Eigen/Core>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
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
  std::deque<double> delayed_commands;
};

class GimbalPlant {
public:
  explicit GimbalPlant(PlantConfig config) : config_(std::move(config)) {}

  void step(double yaw_command, double pitch_command)
  {
    enqueue(yaw_, config_.yaw, yaw_command);
    enqueue(pitch_, config_.pitch, pitch_command);
    constexpr int kSubsteps = 10;
    constexpr double kDt = 0.001;
    for (int index = 0; index < kSubsteps; ++index) {
      integrate(yaw_, config_.yaw, kDt);
      integrate(pitch_, config_.pitch, kDt);
    }
  }

  const AxisState& yaw() const { return yaw_; }
  const AxisState& pitch() const { return pitch_; }

private:
  static void enqueue(AxisState& state, const AxisConfig& config, double command)
  {
    const auto delay_steps = static_cast<std::size_t>(std::ceil(config.delay_s / 0.01));
    state.delayed_commands.push_back(command);
    while (state.delayed_commands.size() > delay_steps + 1) {
      state.delayed_commands.pop_front();
    }
  }

  static void integrate(AxisState& state, const AxisConfig& config, double dt)
  {
    const double command = state.delayed_commands.empty()
      ? state.angle : state.delayed_commands.front();
    double acceleration = config.wn_rad_s * config.wn_rad_s * (command - state.angle)
      - 2.0 * config.zeta * config.wn_rad_s * state.velocity
      - config.friction_rad_s2 * std::tanh(state.velocity / 0.02);
    acceleration = std::clamp(acceleration, -config.max_accel_rad_s2, config.max_accel_rad_s2);
    state.velocity = std::clamp(state.velocity + acceleration * dt,
                                -config.max_vel_rad_s, config.max_vel_rad_s);
    state.angle += state.velocity * dt;
    state.acceleration = acceleration;
  }

  PlantConfig config_;
  AxisState yaw_;
  AxisState pitch_;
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
  AxisConfig config;
  const auto axis = root[name];
  if (!axis) return config;
  if (axis["delay_s"]) config.delay_s = axis["delay_s"].as<double>();
  if (axis["wn_rad_s"]) config.wn_rad_s = axis["wn_rad_s"].as<double>();
  if (axis["zeta"]) config.zeta = axis["zeta"].as<double>();
  if (axis["max_vel_rad_s"]) config.max_vel_rad_s = axis["max_vel_rad_s"].as<double>();
  if (axis["max_accel_rad_s2"]) config.max_accel_rad_s2 = axis["max_accel_rad_s2"].as<double>();
  if (axis["friction_rad_s2"]) config.friction_rad_s2 = axis["friction_rad_s2"].as<double>();
  require(config.delay_s >= 0.0 && config.wn_rad_s > 0.0 && config.zeta > 0.0
          && config.max_vel_rad_s > 0.0 && config.max_accel_rad_s2 > 0.0
          && config.friction_rad_s2 >= 0.0, "invalid gimbal plant YAML values");
  return config;
}

PlantConfig loadPlant(const std::string& path)
{
  if (!std::filesystem::exists(path)) return {};
  const auto root = YAML::LoadFile(path);
  PlantConfig config;
  config.yaw = readAxis(root, "yaw");
  config.pitch = readAxis(root, "pitch");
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
    scenario.radius + 0.5 * scenario.radius_difference,
    center_yaw - scenario.omega * time_s,
    scenario.height_difference, velocity);
  if (time_s > 0.0) {
    target.predict(Clock::time_point{} + std::chrono::duration_cast<Clock::duration>(
      std::chrono::duration<double>(time_s)));
  }
  return target;
}

Metrics runEpisode(const Scenario& scenario, const PlantConfig& plant_config, bool center_lock,
                   bool stop_fire_on_aim_error)
{
  auto tuning = L4Planning::loadPlannerTuning("config/planner_config.yaml");
  tuning.default_bullet_speed = scenario.bullet_speed;
  tuning.latency.high_speed_fire_delay = scenario.launch_delay_s;
  tuning.latency.low_speed_fire_delay = scenario.launch_delay_s;
  tuning.planner.center_aim.enable = center_lock;
  tuning.planner.center_aim.enter_spin_rps = 0.0;
  tuning.planner.center_aim.exit_spin_rps = 0.0;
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
  std::mt19937 random(0x17A11U);
  std::normal_distribution<double> noise(0.0, 1.0);
  constexpr int kSteps = 350;
  constexpr int kWarmupSteps = 50;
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
      command_yaw = plan.yaw;
      command_pitch = plan.pitch;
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
      for (const bool center_lock : {false, true}) {
        const Metrics metrics = runEpisode(scenario, plant_config, center_lock, stop_fire_on_aim_error);
        const std::string mode = center_lock ? "center_lock" : "fixed_70_40";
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
    bool stop_fire_on_aim_error = true;
    std::string plant_path = "config/gimbal_plant.yaml";
    std::string output_path = "build/dynamic_window/baseline.csv";
    for (int index = 1; index < argc; ++index) {
      const std::string argument = argv[index];
      if (argument == "--smoke") smoke = true;
      else if (argument == "--baseline") baseline = true;
      else if (argument == "--plant" && index + 1 < argc) plant_path = argv[++index];
      else if (argument == "--out" && index + 1 < argc) output_path = argv[++index];
      else if (argument == "--no-aim-error-gate") stop_fire_on_aim_error = false;
      else throw std::runtime_error("unknown or incomplete argument: " + argument);
    }
    require(smoke != baseline, "select exactly one of --smoke or --baseline");
    if (baseline) {
      const auto output_parent = std::filesystem::path(output_path).parent_path();
      if (!output_parent.empty()) std::filesystem::create_directories(output_parent);
    }
    const auto plant_config = loadPlant(plant_path);
    return smoke ? runSmoke(plant_config, stop_fire_on_aim_error)
                 : runBaseline(plant_config, output_path, stop_fire_on_aim_error);
  } catch (const std::exception& error) {
    std::cerr << "dynamic_window_bench: " << error.what() << '\n';
    return 1;
  }
}
