#include "rune/f4-planning/planning_detail.hpp"

#include <Eigen/Geometry>
#include <cmath>
#include <limits>

namespace Rune::detail {

std::optional<Intercept> intercept(
    const Motion& motion, const Eigen::Vector3d& point,
    const Eigen::Vector3d& center, const Eigen::Vector3d& normal,
    bool center_hold, const ControlInput& control, const PlanningConfig& config,
    double command_offset_s) {
  const double age=std::chrono::duration<double>(control.command_at-motion.pose.captured_at).count();
  const double delay=age+control.fire_delay_s+command_offset_s;
  double flight=point.norm()/control.bullet_speed_m_s;
  if (!std::isfinite(flight) || flight<=0 || !std::isfinite(delay)) return {};
  std::optional<double> pitch_hint;
  double prev_in = std::numeric_limits<double>::quiet_NaN();
  double prev_out = std::numeric_limits<double>::quiet_NaN();
  for (int i=0;i<config.max_iterations;++i) {
    const double horizon=delay+flight;
    if (std::abs(horizon)>config.max_prediction_s) return {};
    Eigen::Vector3d future=point;
    if (!center_hold) {
      std::optional<double> phase;
      if (horizon>=0)
        phase=motion.phase_delta_rad ? motion.phase_delta_rad(horizon)
          : std::optional<double>(motion.angular_speed_rad_s*horizon);
      else if (motion.phase_delta_signed_rad) phase=motion.phase_delta_signed_rad(horizon);
      else if (motion.model==MotionModel::Linear) phase=motion.angular_speed_rad_s*horizon;
      if (!phase || !std::isfinite(*phase)) return {};
      future=center+Eigen::AngleAxisd(*phase,normal)*(point-center);
    }
    const auto ballistic=solveBallistic(future,control.bullet_speed_m_s,
      config.gravity_m_s2,config.enable_air_resistance,config.linear_drag_coefficient,
      config.quadratic_drag_coefficient,config.muzzle_offset_barrel,pitch_hint);
    if (!ballistic) return {};
    pitch_hint = ballistic->pitch;
    if (std::abs(ballistic->flight_time-flight)<config.flight_time_tolerance_s)
      return Intercept{*ballistic,future,horizon};
    double next_flight = ballistic->flight_time;
    if (std::isfinite(prev_in) && std::isfinite(prev_out)) {
      const double dt_in = flight - prev_in;
      if (std::abs(dt_in) > 1e-7) {
        const double slope = (ballistic->flight_time - prev_out) / dt_in;
        if (std::isfinite(slope) && std::abs(slope) < 0.7) {
          const double secant = flight - (ballistic->flight_time - flight) / (slope - 1.0);
          if (std::isfinite(secant) && secant > 0.0 && secant < 2.0 * ballistic->flight_time + 0.05)
            next_flight = secant;
        }
      }
    }
    prev_in = flight;
    prev_out = ballistic->flight_time;
    flight = next_flight;
  }
  return {};
}

} // namespace Rune::detail
