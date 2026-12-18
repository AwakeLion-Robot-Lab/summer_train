#include "l3_planning/tiny_mpc.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace L4Planning {

namespace {

constexpr double kPi = 3.14159265358979323846;

[[nodiscard]] double normalizeAngle(double angle) noexcept
{
  angle = std::remainder(angle, 2.0 * kPi);
  return angle <= -kPi ? angle + 2.0 * kPi : angle;
}

[[nodiscard]] TimePoint addSeconds(TimePoint time, double seconds)
{
  return time + std::chrono::duration_cast<TimePoint::duration>(
                  std::chrono::duration<double>(seconds));
}

}  // namespace

std::vector<AimSample> makeTinyMpcSamples(
  const TinyMpcReference& reference,
  const TinyMpcSolution& solution,
  TimePoint first_execute_time)
{
  std::vector<AimSample> samples;
  if (!reference.valid || !solution.valid
      || reference.horizon < 2
      || reference.horizon > kTinyMpcHorizon
      || reference.control_index >= reference.horizon) {
    return samples;
  }

  const double alpha = (reference.use_initial_state
      && std::isfinite(reference.control_substep_seconds)
      && reference.control_substep_seconds > 0.0)
    ? std::clamp(reference.control_substep_seconds, 0.0, kTinyMpcStepSeconds)
    : 0.0;

  samples.reserve(reference.horizon - reference.control_index);
  for (std::size_t index = reference.control_index;
       index < reference.horizon;
       ++index) {
    AimSample sample;
    sample.execute_time = addSeconds(
      first_execute_time,
      static_cast<double>(index - reference.control_index)
        * kTinyMpcStepSeconds);
    const double yaw_acc = solution.yaw.acceleration[index];
    const double pitch_acc = solution.pitch.acceleration[index];
    const double yaw_rel = solution.yaw.angle[index]
      + solution.yaw.angular_velocity[index] * alpha
      + 0.5 * yaw_acc * alpha * alpha;
    const double pitch_val = solution.pitch.angle[index]
      + solution.pitch.angular_velocity[index] * alpha
      + 0.5 * pitch_acc * alpha * alpha;
    sample.yaw = normalizeAngle(reference.yaw_origin + yaw_rel);
    sample.pitch = pitch_val;
    sample.yaw_rate = solution.yaw.angular_velocity[index] + yaw_acc * alpha;
    sample.pitch_rate = solution.pitch.angular_velocity[index] + pitch_acc * alpha;
    sample.yaw_acceleration = yaw_acc;
    sample.pitch_acceleration = pitch_acc;
    if (index > 0) {
      sample.yaw_jerk =
        (solution.yaw.acceleration[index]
         - solution.yaw.acceleration[index - 1])
        / kTinyMpcStepSeconds;
      sample.pitch_jerk =
        (solution.pitch.acceleration[index]
         - solution.pitch.acceleration[index - 1])
        / kTinyMpcStepSeconds;
    } else if (index + 1 < reference.horizon) {
      sample.yaw_jerk =
        (solution.yaw.acceleration[index + 1]
         - solution.yaw.acceleration[index])
        / kTinyMpcStepSeconds;
      sample.pitch_jerk =
        (solution.pitch.acceleration[index + 1]
         - solution.pitch.acceleration[index])
        / kTinyMpcStepSeconds;
    }
    if (!std::isfinite(sample.yaw) || !std::isfinite(sample.pitch)
        || !std::isfinite(sample.yaw_rate)
        || !std::isfinite(sample.pitch_rate)
        || !std::isfinite(sample.yaw_acceleration)
        || !std::isfinite(sample.pitch_acceleration)
        || !std::isfinite(sample.yaw_jerk)
        || !std::isfinite(sample.pitch_jerk)) {
      samples.clear();
      return samples;
    }
    samples.push_back(sample);
  }
  return samples;
}

} // namespace L4Planning
