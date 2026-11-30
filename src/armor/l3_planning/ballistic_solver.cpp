#include "l3_planning/ballistic_solver.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

namespace L4Planning {

namespace {

constexpr double kAngleBoundaryMargin = 1e-9; // 避开阻力模型的无穷飞行时间边界
constexpr int kGoldenSectionIterations = 80; // 搜索高度残差最高点的固定次数
constexpr int kBisectionIterations = 80; // 求低/高弹道根的固定次数

[[nodiscard]] double normalizeAngle(double angle) noexcept
{
  angle = std::remainder(angle, 2.0 * std::numbers::pi);
  return angle <= -std::numbers::pi ? angle + 2.0 * std::numbers::pi : angle;
}

// 两种内部弹道模型统一返回的最小结果。
struct Trajectory {
  double pitch{0.0};    // 最终选中的弹道俯仰角，rad
  double fly_time{0.0}; // 弹丸飞行时间，s
  bool valid{false};    // 目标是否可达且数值结果有效
  bool used_fallback{false};
};

// 求解无空气阻力条件下的弹道。优先返回低弹道；低弹道数值校验失败时，
// 再尝试高弹道。低弹道根使用有理式，避免 v^2 与 sqrt(discriminant)
// 很接近时发生严重的浮点消减。
[[nodiscard]] Trajectory solveVacuumTrajectory(
  double distance,
  double height,
  double bullet_speed,
  double gravity)
{
  Trajectory trajectory;
  if (!std::isfinite(distance) || !std::isfinite(height)
      || !std::isfinite(bullet_speed) || !std::isfinite(gravity)
      || distance <= 0.0
      || bullet_speed <= 0.0 || gravity <= 0.0) {
    return trajectory;
  }

  const double speed_squared = bullet_speed * bullet_speed;
  const double speed_fourth = speed_squared * speed_squared;
  const double gravity_term =
    gravity * (gravity * distance * distance + 2.0 * height * speed_squared);
  double discriminant = speed_fourth - gravity_term;
  if (!std::isfinite(discriminant)) {
    return trajectory;
  }

  // 理论上恰好为零的判别式可能因舍入误差得到一个很小的负数。
  const double scale =
    std::max({1.0, std::abs(speed_fourth), std::abs(gravity_term)});
  const double discriminant_tolerance =
    32.0 * std::numeric_limits<double>::epsilon() * scale;
  if (discriminant < -discriminant_tolerance) {
    return trajectory;
  }
  discriminant = std::max(0.0, discriminant);

  const double root = std::sqrt(discriminant);
  const auto make_trajectory = [=](double tan_pitch) {
    Trajectory candidate;
    if (!std::isfinite(tan_pitch)) {
      return candidate;
    }

    const double pitch = std::atan(tan_pitch);
    const double horizontal_speed = bullet_speed * std::cos(pitch);
    if (!std::isfinite(pitch) || !std::isfinite(horizontal_speed)
        || horizontal_speed <= 0.0) {
      return candidate;
    }

    const double fly_time = distance / horizontal_speed;
    if (!std::isfinite(fly_time) || fly_time <= 0.0) {
      return candidate;
    }

    candidate.pitch = pitch;
    candidate.fly_time = fly_time;
    candidate.valid = true;
    return candidate;
  };

  // 先尝试低弹道根。这里使用有理化后的等价公式降低浮点消减。
  const double low_denominator = distance * (speed_squared + root);
  if (std::isfinite(low_denominator) && low_denominator > 0.0) {
    const double low_tan_pitch =
      (gravity * distance * distance + 2.0 * height * speed_squared)
      / low_denominator;
    const auto low_trajectory = make_trajectory(low_tan_pitch);
    if (low_trajectory.valid) {
      return low_trajectory;
    }
  }

  // 低弹道未通过数值校验时，使用另一个解析根尝试高弹道。
  const double high_denominator = gravity * distance;
  if (!std::isfinite(high_denominator) || high_denominator <= 0.0) {
    return trajectory;
  }
  const double high_tan_pitch = (speed_squared + root) / high_denominator;
  return make_trajectory(high_tan_pitch);
}

// 线性阻力模型：
//   dv/dt = -k*v + [0, 0, -g]
//
// 令 A(t)=(1-exp(-k*t))/k，则二维弹道满足：
//   distance = v0*cos(pitch)*A(t)
//   height   = v0*sin(pitch)*A(t) - g/k*(t-A(t))
//
// 对给定 pitch，可由第一式解析得到 t，再对第二式的高度残差求根。
// 高度残差在允许角度区间内先上升后下降；先用黄金分割找到最高点，
// 再在左半区二分求低弹道。低弹道校验失败时，在右半区求高弹道。
[[nodiscard]] Trajectory solveLinearDragTrajectoryReference(
  double distance,
  double height,
  double bullet_speed,
  double gravity,
  double drag_coefficient)
{
  Trajectory trajectory;
  if (!std::isfinite(distance) || !std::isfinite(height)
      || !std::isfinite(bullet_speed) || !std::isfinite(gravity)
      || !std::isfinite(drag_coefficient)
      || distance <= 0.0
      || bullet_speed <= 0.0 || gravity <= 0.0
      || drag_coefficient <= 0.0) {
    return trajectory;
  }

  const double horizontal_ratio =
    drag_coefficient * distance / bullet_speed;
  if (!std::isfinite(horizontal_ratio)
      || horizontal_ratio <= 0.0
      || horizontal_ratio >= 1.0) {
    // 线性阻力下水平位移上限为 v0/k；超过该距离必然不可达。
    return trajectory;
  }

  const double maximum_pitch = std::acos(horizontal_ratio);
  if (!std::isfinite(maximum_pitch)
      || maximum_pitch <= kAngleBoundaryMargin) {
    return trajectory;
  }

  const double lower_pitch = -maximum_pitch + kAngleBoundaryMargin;
  const double upper_pitch = maximum_pitch - kAngleBoundaryMargin;
  const auto evaluate = [=](double pitch, double* fly_time = nullptr) {
    const double cosine = std::cos(pitch);
    if (!std::isfinite(cosine) || cosine <= 0.0) {
      return -std::numeric_limits<double>::infinity();
    }

    const double ratio = horizontal_ratio / cosine;
    if (!std::isfinite(ratio) || ratio <= 0.0 || ratio >= 1.0) {
      return -std::numeric_limits<double>::infinity();
    }

    const double time = -std::log1p(-ratio) / drag_coefficient;
    const double attenuation_time =
      -std::expm1(-drag_coefficient * time) / drag_coefficient;
    const double drag_argument = drag_coefficient * time;
    // time-A(t) 等价于 (x+exp(-x)-1)/k。x 很小时直接相减会丢失
    // 有效数字，因此使用泰勒展开保证 k->0 时连续收敛到真空模型。
    const double gravity_drop_numerator =
      std::abs(drag_argument) < 1e-3
        ? drag_argument * drag_argument
            * (0.5 + drag_argument
                * (-1.0 / 6.0 + drag_argument
                    * (1.0 / 24.0 - drag_argument / 120.0)))
        : drag_argument + std::expm1(-drag_argument);
    const double gravity_drop =
      gravity * gravity_drop_numerator
      / (drag_coefficient * drag_coefficient);
    const double predicted_height =
      bullet_speed * std::sin(pitch) * attenuation_time
      - gravity_drop;
    if (!std::isfinite(time) || time <= 0.0
        || !std::isfinite(predicted_height)) {
      return -std::numeric_limits<double>::infinity();
    }

    if (fly_time != nullptr) {
      *fly_time = time;
    }
    return predicted_height - height;
  };

  // 寻找高度残差最大的位置，用它判断是否可达并分隔低/高弹道。
  constexpr double golden_ratio = 0.6180339887498948482;
  double search_left = lower_pitch;
  double search_right = upper_pitch;
  double left_probe =
    search_right - golden_ratio * (search_right - search_left);
  double right_probe =
    search_left + golden_ratio * (search_right - search_left);
  double left_value = evaluate(left_probe);
  double right_value = evaluate(right_probe);
  for (int i = 0; i < kGoldenSectionIterations; ++i) {
    if (left_value < right_value) {
      search_left = left_probe;
      left_probe = right_probe;
      left_value = right_value;
      right_probe =
        search_left + golden_ratio * (search_right - search_left);
      right_value = evaluate(right_probe);
    } else {
      search_right = right_probe;
      right_probe = left_probe;
      right_value = left_value;
      left_probe =
        search_right - golden_ratio * (search_right - search_left);
      left_value = evaluate(left_probe);
    }
  }

  const double peak_pitch = 0.5 * (search_left + search_right);
  const double peak_residual = evaluate(peak_pitch);
  const double residual_tolerance =
    1e-9 * std::max({1.0, distance, std::abs(height)});
  if (!std::isfinite(peak_residual)
      || peak_residual < -residual_tolerance) {
    return trajectory;
  }

  const auto make_trajectory = [&](double pitch) {
    Trajectory candidate;
    double fly_time = 0.0;
    const double final_residual = evaluate(pitch, &fly_time);
    if (!std::isfinite(pitch) || !std::isfinite(fly_time)
        || fly_time <= 0.0 || !std::isfinite(final_residual)
        || std::abs(final_residual) > 10.0 * residual_tolerance) {
      return candidate;
    }

    candidate.pitch = pitch;
    candidate.fly_time = fly_time;
    candidate.valid = true;
    return candidate;
  };

  if (peak_residual <= residual_tolerance) {
    // 与最大点相切时低、高弹道重合。
    return make_trajectory(peak_pitch);
  }

  // 左侧边界的弹道时间趋于无穷且落点趋于负无穷，因此它与残差
  // 最大点之间包围的第一个根就是低弹道根。
  {
    double root_left = lower_pitch;
    double root_right = peak_pitch;
    for (int i = 0; i < kBisectionIterations; ++i) {
      const double middle = 0.5 * (root_left + root_right);
      if (evaluate(middle) < 0.0) {
        root_left = middle;
      } else {
        root_right = middle;
      }
    }
    const auto low_trajectory =
      make_trajectory(0.5 * (root_left + root_right));
    if (low_trajectory.valid) {
      return low_trajectory;
    }
  }

  // 低弹道未通过最终校验时，在峰值右侧求第二个根作为高弹道回退。
  double root_left = peak_pitch;
  double root_right = upper_pitch;
  for (int i = 0; i < kBisectionIterations; ++i) {
    const double middle = 0.5 * (root_left + root_right);
    if (evaluate(middle) >= 0.0) {
      root_left = middle;
    } else {
      root_right = middle;
    }
  }
  return make_trajectory(0.5 * (root_left + root_right));
}

// 与原高度残差使用同一物理模型，解析求峰值后在低弹道区间内作受保护 Newton。
// 常规解不执行全区间搜索；相切、病态或未收敛时完整回退旧求解器。
[[nodiscard]] Trajectory solveLinearDragTrajectory(
  double distance, double height, double speed, double gravity, double k,
  const std::optional<double>& initial_pitch)
{
  const auto fallback = [&]() {
    auto result = solveLinearDragTrajectoryReference(distance, height, speed, gravity, k);
    result.used_fallback = true;
    return result;
  };
  if (!std::isfinite(distance) || !std::isfinite(height) || !std::isfinite(speed)
      || !std::isfinite(gravity) || !std::isfinite(k) || distance <= 0.0
      || speed <= 0.0 || gravity <= 0.0 || k <= 0.0) return {};
  const double ratio = k * distance / speed;
  if (!std::isfinite(ratio) || ratio <= 0.0 || ratio >= 1.0) return {};
  const double maximum_pitch = std::acos(ratio);
  if (maximum_pitch <= kAngleBoundaryMargin) return {};
  const double lower_pitch = -maximum_pitch + kAngleBoundaryMargin;
  // F'(theta)=0 等价于 cos(theta)-a*sin(theta)=ratio，a=g*r/v^2。
  // 用半角有理式避免峰值接近 0 时两个反三角函数相减损失精度。
  const double a = gravity * distance / (speed * speed);
  const double peak = 2.0 * std::atan((1.0 - ratio)
    / (a + std::hypot(a, std::sqrt((1.0 - ratio) * (1.0 + ratio)))));
  if (!std::isfinite(peak) || peak <= lower_pitch || peak >= maximum_pitch) return fallback();
  struct Evaluation { double residual, derivative, time; };
  const auto evaluate = [&](double pitch) -> Evaluation {
    const double cosine = std::cos(pitch);
    if (!std::isfinite(cosine) || cosine <= 0.0) {
      return {std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0};
    }
    const double u = ratio / cosine;
    if (!std::isfinite(u) || u <= 0.0 || u >= 1.0) {
      return {std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0};
    }
    // 由 k*t = -log1p(-u) 恒有 1 - exp(-k*t) = u，故 A(t)=u/k 且 v*sin(theta)*A(t)=distance*tan(theta)，
    // 省去每次迭代的 expm1 调用并在小 u 时用泰勒展开避免 x - u 浮点消减。
    const double x = -std::log1p(-u);
    const double time = x / k;
    const double attenuation = u / k;
    const double drop_numerator = u < 1e-3
      ? u * u * (0.5 + u * (1.0 / 3.0 + u * (0.25 + u * (0.2 + u / 6.0))))
      : x - u;
    const double sine = std::sin(pitch);
    const double inv_cos = 1.0 / cosine;
    const double tan_pitch = sine * inv_cos;
    const double residual =
      distance * tan_pitch - gravity * drop_numerator / (k * k) - height;
    const double derivative = distance * inv_cos * inv_cos
      - gravity * attenuation * attenuation * tan_pitch / (1.0 - u);
    return {residual, derivative, time};
  };
  const double tolerance = 1e-9 * std::max({1.0, distance, std::abs(height)});
  bool peak_verified = false;
  const auto ensurePeakReachable = [&]() -> bool {
    if (peak_verified) return true;
    const auto peak_value = evaluate(peak);
    // 切点附近优先保留旧实现的可达性及重根判定，而非接受微小残差的任意近似根。
    if (!std::isfinite(peak_value.residual) || peak_value.residual <= 100.0 * tolerance) {
      return false;
    }
    peak_verified = true;
    return true;
  };

  double left = lower_pitch, right = peak;
  double pitch = 0.0;
  if (initial_pitch && std::isfinite(*initial_pitch)
      && *initial_pitch > left && *initial_pitch < right) {
    pitch = *initial_pitch;
  } else {
    const auto vacuum = solveVacuumTrajectory(distance, height, speed, gravity);
    pitch = vacuum.valid
      ? std::clamp(vacuum.pitch, left + 1e-7, right - 1e-7)
      : 0.5 * (left + right);
  }
  for (int iteration = 0; iteration < 24; ++iteration) {
    const auto value = evaluate(pitch);
    if (!std::isfinite(value.residual) || !std::isfinite(value.derivative)
        || value.derivative <= 0.0 || !std::isfinite(value.time) || value.time <= 0.0) {
      return fallback();
    }
    const double step = value.residual / value.derivative;
    if (std::abs(value.residual) <= tolerance && std::abs(step) <= 1e-12) {
      if (peak - pitch < 1e-4 && !ensurePeakReachable()) {
        return fallback();
      }
      Trajectory result;
      result.pitch = pitch;
      result.fly_time = value.time;
      result.valid = true;
      return result;
    }
    if (value.residual < 0.0) left = pitch;
    else right = pitch;
    double next = pitch - step;
    if (!std::isfinite(next) || next <= left || next >= right
        || std::abs(step) > 0.75 * (right - left)) {
      if (right == peak && value.residual < 0.0 && !ensurePeakReachable()) {
        return fallback();
      }
      next = 0.5 * (left + right);
    }
    if (next == pitch) return fallback();
    pitch = next;
  }
  return fallback();
}

}  // namespace

double BallisticSolver::effectiveDragCoefficient(
  bool enable_air_resistance,
  double linear_drag_coefficient,
  double quadratic_drag_coefficient,
  double bullet_speed,
  double slant_distance) noexcept
{
  if (!enable_air_resistance) {
    return 0.0;
  }
  if (std::isfinite(quadratic_drag_coefficient) && quadratic_drag_coefficient > 0.0) {
    if (!std::isfinite(bullet_speed) || bullet_speed <= 0.0
        || !std::isfinite(slant_distance) || slant_distance < 0.0) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    // 对二次阻力 dv/ds = -c_q*v 取路径中点等效速度 v_avg = v0 * exp(-0.5*c_q*s)，
    // 得到速度无关物理常数 c_q 对应的等效阻尼 k_eff；在 17mm/42mm 全速段误差 < 1.6 mm。
    return quadratic_drag_coefficient * bullet_speed
      * std::exp(-0.5 * quadratic_drag_coefficient * slant_distance);
  }
  return linear_drag_coefficient;
}

BallisticSolution BallisticSolver::solve(const BallisticRequest& request) const
{
  BallisticSolution solution;
  if (!request.target_position_barrel.allFinite()
      || !request.muzzle_offset_barrel.allFinite()
      || !std::isfinite(request.bullet_speed) || request.bullet_speed <= 0.0
      || !std::isfinite(request.gravity) || request.gravity <= 0.0) {
    return solution;
  }
  if (request.enable_air_resistance) {
    const bool has_quad = std::isfinite(request.quadratic_drag_coefficient)
      && request.quadratic_drag_coefficient > 0.0;
    const bool has_lin = std::isfinite(request.linear_drag_coefficient)
      && request.linear_drag_coefficient > 0.0;
    if ((!has_quad && !has_lin)
        || (std::isfinite(request.quadratic_drag_coefficient)
            && request.quadratic_drag_coefficient < 0.0)) {
      return solution;
    }
  }

  const double x = request.target_position_barrel.x();
  const double y = request.target_position_barrel.y();
  const double z = request.target_position_barrel.z();
  const double r_xy = std::hypot(x, y);
  const double lx = request.muzzle_offset_barrel.x();
  const double dy = request.muzzle_offset_barrel.y();
  const double dz = request.muzzle_offset_barrel.z();

  double yaw = 0.0;
  double r_plane = r_xy;
  if (std::abs(dy) > 1e-12) {
    if (r_xy <= std::abs(dy) + 1e-6) {
      return solution;
    }
    yaw = normalizeAngle(std::atan2(y, x) - std::asin(dy / r_xy));
    r_plane = std::sqrt(std::max(0.0, r_xy * r_xy - dy * dy));
  } else {
    yaw = std::atan2(y, x);
  }

  const auto solvePlane = [&](double r_eff, double z_eff,
                              const std::optional<double>& hint,
                              double& out_k) -> Trajectory {
    const double slant = std::hypot(r_eff, z_eff);
    out_k = effectiveDragCoefficient(
      request.enable_air_resistance,
      request.linear_drag_coefficient,
      request.quadratic_drag_coefficient,
      request.bullet_speed,
      slant);
    if (!std::isfinite(out_k)) {
      return {};
    }
    return request.enable_air_resistance
      ? solveLinearDragTrajectory(
          r_eff, z_eff, request.bullet_speed, request.gravity, out_k, hint)
      : solveVacuumTrajectory(r_eff, z_eff, request.bullet_speed, request.gravity);
  };

  Trajectory trajectory;
  double effective_k = 0.0;
  if (std::abs(lx) <= 1e-12 && std::abs(dz) <= 1e-12) {
    trajectory = solvePlane(r_plane, z, request.initial_pitch, effective_k);
  } else {
    double pitch_est = (request.initial_pitch && std::isfinite(*request.initial_pitch))
      ? *request.initial_pitch
      : std::atan2(z, r_plane);
    bool converged = false;
    for (int iter = 0; iter < 20; ++iter) {
      const double cp = std::cos(pitch_est);
      const double sp = std::sin(pitch_est);
      const double r_eff = r_plane - lx * cp + dz * sp;
      const double z_eff = z - lx * sp - dz * cp;
      if (!std::isfinite(r_eff) || !std::isfinite(z_eff) || r_eff <= 1e-6) {
        return solution;
      }
      trajectory = solvePlane(r_eff, z_eff, std::optional<double>{pitch_est}, effective_k);
      if (!trajectory.valid) {
        return solution;
      }
      const double delta = std::abs(trajectory.pitch - pitch_est);
      pitch_est = trajectory.pitch;
      if (delta <= 1e-11) {
        converged = true;
        break;
      }
    }
    if (!converged) {
      return solution;
    }
  }

  solution.used_fallback = trajectory.used_fallback;
  if (!trajectory.valid) {
    return solution;
  }

  solution.yaw = yaw;
  solution.pitch = trajectory.pitch;
  solution.fly_time = trajectory.fly_time;
  solution.effective_drag_coefficient = effective_k;
  solution.valid = std::isfinite(solution.yaw) && std::isfinite(effective_k);
  solution.used_air_resistance = request.enable_air_resistance;
  return solution;
}

BallisticState BallisticSolver::evaluateTrajectory(
  const BallisticModel& model,
  double yaw,
  double pitch,
  double fly_time,
  double effective_drag_coefficient) const noexcept
{
  BallisticState state;
  if (!std::isfinite(yaw) || !std::isfinite(pitch)
      || !std::isfinite(fly_time) || fly_time < 0.0
      || !std::isfinite(model.bullet_speed) || model.bullet_speed <= 0.0
      || !std::isfinite(model.gravity) || model.gravity <= 0.0
      || !model.muzzle_offset_barrel.allFinite()) {
    return state;
  }

  double k = 0.0;
  if (effective_drag_coefficient >= 0.0) {
    if (!std::isfinite(effective_drag_coefficient)) return state;
    k = effective_drag_coefficient;
  } else if (model.enable_air_resistance) {
    k = effectiveDragCoefficient(
      true,
      model.linear_drag_coefficient,
      model.quadratic_drag_coefficient,
      model.bullet_speed,
      model.bullet_speed * fly_time);
    if (!std::isfinite(k) || k <= 0.0) return state;
  }

  double travel = fly_time;
  double drop = 0.5 * model.gravity * fly_time * fly_time;
  double decay = 1.0;
  if (k > 1e-12) {
    const double x = k * fly_time;
    decay = std::exp(-x);
    if (x < 1e-3) {
      // 小 x 泰勒展开，避免 1-exp(-x) 和 x+exp(-x)-1 有效数字消减。
      travel = fly_time * (1.0 - x * (0.5 - x * (1.0 / 6.0 - x * (1.0 / 24.0 - x / 120.0))));
      const double drop_num =
        x * x * (0.5 + x * (-1.0 / 6.0 + x * (1.0 / 24.0 - x / 120.0)));
      drop = model.gravity * drop_num / (k * k);
    } else {
      travel = (1.0 - decay) / k;
      drop = model.gravity * (fly_time - travel) / k;
    }
  }

  const double cy = std::cos(yaw), sy = std::sin(yaw);
  const double cp = std::cos(pitch), sp = std::sin(pitch);
  const Eigen::Vector3d ex{cp * cy, cp * sy, sp};
  const Eigen::Vector3d ey{-sy, cy, 0.0};
  const Eigen::Vector3d ez{-sp * cy, -sp * sy, cp};
  const Eigen::Vector3d muzzle =
    model.muzzle_offset_barrel.x() * ex
    + model.muzzle_offset_barrel.y() * ey
    + model.muzzle_offset_barrel.z() * ez;

  state.position_barrel =
    muzzle + (model.bullet_speed * travel) * ex - Eigen::Vector3d{0.0, 0.0, drop};
  state.velocity_barrel =
    (model.bullet_speed * decay) * ex - Eigen::Vector3d{0.0, 0.0, model.gravity * travel};
  state.valid = state.position_barrel.allFinite() && state.velocity_barrel.allFinite();
  return state;
}

BallisticJacobian BallisticSolver::positionJacobian(
  const BallisticRequest& request, const BallisticSolution& solution) const
{
  BallisticJacobian result;
  const auto& point = request.target_position_barrel;
  const double range = std::hypot(point.x(), point.y());
  const double speed = request.bullet_speed;
  if (!point.allFinite() || !request.muzzle_offset_barrel.allFinite()
      || !solution.valid || !std::isfinite(solution.pitch)
      || !std::isfinite(solution.fly_time) || solution.fly_time <= 0.0
      || !std::isfinite(range) || range <= 1e-9 || !std::isfinite(speed) || speed <= 0.0
      || !std::isfinite(request.gravity) || request.gravity <= 0.0
      || request.enable_air_resistance != solution.used_air_resistance) return result;

  const double lx = request.muzzle_offset_barrel.x();
  const double dy = request.muzzle_offset_barrel.y();
  const double dz = request.muzzle_offset_barrel.z();
  double r_plane = range;
  if (std::abs(dy) > 1e-12) {
    if (range <= std::abs(dy) + 1e-6) return result;
    r_plane = std::sqrt(std::max(0.0, range * range - dy * dy));
  }

  double attenuation = solution.fly_time, decay = 1.0;
  if (request.enable_air_resistance) {
    const double k = (std::isfinite(solution.effective_drag_coefficient)
                      && solution.effective_drag_coefficient > 0.0)
      ? solution.effective_drag_coefficient
      : effectiveDragCoefficient(
          true, request.linear_drag_coefficient, request.quadratic_drag_coefficient,
          speed, std::hypot(r_plane, point.z()));
    if (!std::isfinite(k) || k <= 0.0) return result;
    const double x = k * solution.fly_time;
    decay = std::exp(-x);
    attenuation = x < 1e-3
      ? solution.fly_time * (1.0 - x * (0.5 - x * (1.0 / 6.0 - x / 24.0)))
      : (1.0 - decay) / k;
  }

  const double sine = std::sin(solution.pitch), cosine = std::cos(solution.pitch);
  // [r_plane, z] 对 [theta, t] 的雅可比逆矩阵首行，包含枪口偏置 (lx, dz) 导数项。
  const double r_theta = -speed * sine * attenuation - lx * sine - dz * cosine;
  const double r_time = speed * cosine * decay;
  const double z_theta = speed * cosine * attenuation + lx * cosine - dz * sine;
  const double z_time = speed * sine * decay - request.gravity * attenuation;
  const double determinant = r_theta * z_time - r_time * z_theta;
  const double scale = std::abs(r_theta * z_time) + std::abs(r_time * z_theta);
  if (!std::isfinite(determinant) || !std::isfinite(scale)
      || std::abs(determinant) <= 1e-8 * std::max(1e-12, scale)) return result;
  const double pitch_range = z_time / determinant, pitch_height = -r_time / determinant;
  const double inv_r2 = 1.0 / (range * range);
  const double dy_term = std::abs(dy) > 1e-12 ? dy / (range * range * r_plane) : 0.0;
  const double yaw_x = -point.y() * inv_r2 + dy_term * point.x();
  const double yaw_y = point.x() * inv_r2 + dy_term * point.y();
  result.angles_position << yaw_x, yaw_y, 0.0,
    pitch_range * point.x() / r_plane, pitch_range * point.y() / r_plane, pitch_height;
  result.valid = result.angles_position.allFinite();
  return result;
}

}  // namespace L4Planning
