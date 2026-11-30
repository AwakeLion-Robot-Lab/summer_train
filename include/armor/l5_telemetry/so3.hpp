#pragma once

#include <ceres/jet.h>

#include <Eigen/Core>

#include <numbers>

// SO(3) 的指数与对数映射，模板化在标量类型上。
//
// 全程用 ceres:: 而不是 std::：ceres/jet.h 把 std 的数学函数重新导出到 ceres
// 命名空间，所以同一份写法对 double 和 ceres::Jet 都成立。这是整条链路能被
// 自动微分穿过去的前提——ESEKF 求 F = ∂(f(x̌ ⊞ δ) ⊟ f(x̌))/∂δ 就是把 Jet 播种
// 成单位阵推过 ⊞ → f → ⊟。
//
// 误差状态滤波把姿态的所有运算都关进"小角度"这个安全区：δ 恒在零附近，所以
// so3Exp 的泰勒分支才是常走的路径，而 so3Log 在 θ→π 处的奇异永远碰不到。
// 推导见 docs/esekf_uvl_port.md 第 1 节。与 math.hpp 同属各层共用的数学工具，
// 放在 L6 是沿用 math.hpp 的位置。
namespace L6Telemetry {

// 反对称矩阵（hat 算子），把叉乘写成矩阵乘法：so3Hat(w) * v == w × v。
template <typename T>
Eigen::Matrix<T, 3, 3> so3Hat(const Eigen::Matrix<T, 3, 1> & w)
{
  Eigen::Matrix<T, 3, 3> result;
  result << T(0.0), -w.z(), w.y(),
            w.z(), T(0.0), -w.x(),
            -w.y(), w.x(), T(0.0);
  return result;
}

// 指数映射：旋转向量 → 旋转矩阵（罗德里格斯公式）。
//
//   R = I + A·φ^ + B·(φ^)²,   A = sin θ / θ,   B = (1 - cos θ) / θ²
//
// θ → 0 时 A、B 都是 0/0。极限存在（1 和 1/2），但浮点直接算得到 NaN，所以
// 小角度必须走泰勒展开——这条分支在滤波器里是常态而非边界情况。
template <typename T>
Eigen::Matrix<T, 3, 3> so3Exp(const Eigen::Matrix<T, 3, 1> & phi)
{
  const T theta_squared = phi.squaredNorm();

  const Eigen::Matrix<T, 3, 3> hat = so3Hat<T>(phi);
  const Eigen::Matrix<T, 3, 3> hat_squared = hat * hat;

  T a;
  T b;
  if (theta_squared < T(1e-12)) {
    const T theta_fourth = theta_squared * theta_squared;
    a = T(1.0) - theta_squared / T(6.0) + theta_fourth / T(120.0);
    b = T(0.5) - theta_squared / T(24.0) + theta_fourth / T(720.0);
  } else {
    const T theta = ceres::sqrt(theta_squared);
    a = ceres::sin(theta) / theta;
    b = (T(1.0) - ceres::cos(theta)) / theta_squared;
  }

  Eigen::Matrix<T, 3, 3> result = Eigen::Matrix<T, 3, 3>::Identity();
  result += a * hat + b * hat_squared;
  return result;
}

// 对数映射：旋转矩阵 → 旋转向量，so3Exp 的逆。
//
//   cos θ = (tr(R) - 1) / 2            由迹取转角
//   R - Rᵀ = 2 sin θ · a^              由反对称部分取转轴
//   φ = θ / (2 sin θ) · vee(R - Rᵀ)
//
// 整车名义旋转会经过 θ = π（小陀螺跨越 ±180°），因此对 θ → 0、一般角、
// θ → π 三段分别处理：
//   - θ → 0：退化为 ½ vee，避免 0/0；
//   - 一般角：用 atan2(½‖vee‖, cos θ) 替代 acos，避免浮点越界和导数发散；
//   - θ → π：从对称矩阵 ½(R + Rᵀ) + I 的最大对角列提取单位轴（模长 ≥ √(2/3)），
//     角度取 π − atan2(½ u·vee, −cos θ)，在 π 两侧对 double 和 ceres::Jet
//     均保持有限且 C∞ 光滑。
template <typename T>
Eigen::Matrix<T, 3, 1> so3Log(const Eigen::Matrix<T, 3, 3> & rotation)
{
  const T cos_theta = (rotation.trace() - T(1.0)) * T(0.5);

  Eigen::Matrix<T, 3, 1> vee;
  vee << rotation(2, 1) - rotation(1, 2),
         rotation(0, 2) - rotation(2, 0),
         rotation(1, 0) - rotation(0, 1);

  // θ → 0 时 θ/(2 sin θ) → 1/2。
  if (cos_theta > T(1.0 - 1e-12)) {
    return T(0.5) * vee;
  }

  // θ → π 时 sin θ → 0，不能直接除 sin θ 或对 cos θ 求 acos。
  if (cos_theta < T(-1.0 + 1e-10)) {
    int best = 0;
    if (rotation(1, 1) > rotation(best, best)) {
      best = 1;
    }
    if (rotation(2, 2) > rotation(best, best)) {
      best = 2;
    }
    Eigen::Matrix<T, 3, 1> axis;
    for (int row = 0; row < 3; ++row) {
      axis[row] = T(0.5) * (rotation(row, best) + rotation(best, row));
    }
    axis[best] += T(1.0);
    Eigen::Matrix<T, 3, 1> unit_axis = axis / ceres::sqrt(axis.squaredNorm());
    T sin_signed = T(0.5) * unit_axis.dot(vee);
    if (sin_signed < T(0.0)) {
      unit_axis = -unit_axis;
      sin_signed = -sin_signed;
    }
    const T theta = T(std::numbers::pi) - ceres::atan2(sin_signed, -cos_theta);
    return theta * unit_axis;
  }

  const T sin_theta = T(0.5) * ceres::sqrt(vee.squaredNorm());
  const T theta = ceres::atan2(sin_theta, cos_theta);
  const T scale = theta / (T(2.0) * sin_theta);
  return scale * vee;
}

}  // namespace L6Telemetry
