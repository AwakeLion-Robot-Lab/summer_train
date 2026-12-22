#include "l2_estimation/armor/eskf_target.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <numbers>
#include <stdexcept>

int main()
{
  using namespace L3Estimation;
  using namespace std::chrono_literals;
  namespace VM = VehicleModel;
  ObsContext ctx;
  ctx.name = ArmorName::Infantry3;
  ctx.camera_matrix = (cv::Mat_<double>(3, 3) << 900, 0, 640, 0, 910, 480, 0, 0, 1);
  ctx.distortion_coefficients = cv::Mat::zeros(1, 5, CV_64F);
  ctx.camera_in_world.linear() << 0, 0, 1, -1, 0, 0, 0, -1, 0;
  Armor seed;
  seed.name = ctx.name;
  seed.xyz_in_world = {3.5, 0.18, 0.0};
  seed.ypr_in_world.x() = -std::numbers::pi / 4;
  EskfTarget target;
  const TimePoint t0 = TimePoint{} + 1s;
  target.reset(seed, {}, t0);
  target.predictEkf(t0 + 10ms);
  const auto prior = target.rawState();
  const auto covariance = target.covariance();
  const auto project = [&](int id, const EskfTarget::State& state) {
    const auto left = ctx.project(id, true, state);
    const auto right = ctx.project(id, false, state);
    Armor armor = seed;
    armor.points = {left.first, right.first, right.second, left.second};
    return MatchedArmor{id, armor};
  };

  // 两辆车各取一块板，错误关联到同一辆车上。
  auto other = prior;
  other[VM::idx::CY] -= 1.5;
  const int accepted = target.update({project(0, prior), project(1, other)}, t0 + 10ms, ctx);
  if (accepted || target.diverged() || target.jumped || target.last_id != 0
      || target.rawState() != prior || target.covariance() != covariance
      || target.lastNisDof() != 0) {
    throw std::runtime_error("异常双板观测污染了先验状态或关联记录");
  }
  target.predictEkf(t0 + 20ms);
  if (target.update({project(0, prior), project(1, prior)}, t0 + 20ms, ctx) != 4
      || target.diverged() || !target.jumped || target.last_id != 1
      || target.lastNisDof() != 16 || target.covariance().llt().info() != Eigen::Success) {
    throw std::runtime_error("拒绝异常观测后未恢复正常更新");
  }
  // 双板持续可见，横移速度在半秒内从 0.8 m/s 匀减速到反向 0.8 m/s。
  for (int period_ms : {20, 10}) {
    for (int sign : {-1, 1}) {
      EskfTargetConfig config;
      config.sigma_min_px = 6.32;
      target.reset(seed, config, t0);
      int crossing_ms = -1;
      double max_error = 0;
      for (int ms = period_ms; ms <= 1500; ms += period_ms) {
        const double t = ms * 0.001;
        const double ramp = std::clamp(t - 0.75, 0.0, 0.5);
        auto truth = prior;
        truth[VM::idx::CY] += sign * (0.8 * t - 1.6 * ramp * ramp
          - 1.6 * std::max(0.0, t - 1.25));
        const auto now = t0 + std::chrono::milliseconds(ms);
        target.predictEkf(now);
        if (target.update({project(0, truth), project(1, truth)}, now, ctx) != 4
            || target.diverged()) throw std::runtime_error("换向观测更新失败");
        const double vy = sign * target.rawState()[VM::idx::VCY];
        if (ms >= 800 && vy < 0 && crossing_ms < 0) crossing_ms = ms;
        if (ms >= 900 && ms <= 1100) {
          max_error = std::max(max_error, std::abs(vy - (0.8 - 3.2 * ramp)));
        }
        if (ms == 960) {
          auto missed = target;
          const auto step = std::chrono::milliseconds(period_ms);
          missed.predictEkf(now + step);
          const auto v = missed.rawState()[VM::idx::VCY];
          missed.predictEkf(now + 2 * step);
          if (missed.rawState()[VM::idx::VCY] != v)
            throw std::runtime_error("丢失观测后继续施加了换向加速度");
        }
        if (ms == 1000) {
          // 同样的减速过程也可能以停车结束。
          auto parked = target;
          double reverse_peak = 0.0;
          for (int offset = period_ms; offset <= 500; offset += period_ms) {
            const auto time = now + std::chrono::milliseconds(offset);
            parked.predictEkf(time);
            if (parked.update({project(0, truth), project(1, truth)}, time, ctx) != 4)
              throw std::runtime_error("停车观测更新失败");
            reverse_peak = std::max(reverse_peak, -sign * parked.rawState()[VM::idx::VCY]);
          }
          std::cout << "stop_reverse_peak=" << reverse_peak << '\n';
          if (reverse_peak > 0.15 || std::abs(parked.rawState()[VM::idx::VCY]) > 0.02)
            throw std::runtime_error("停车后出现过大的反向速度");
        }
      }
      std::cout << "period_ms=" << period_ms << " direction=" << sign
                << " lag_ms=" << crossing_ms - 1000 << " max_vy_error=" << max_error << '\n';
      if (crossing_ms < 1000 || crossing_ms > 1040 || max_error > 0.18)
        throw std::runtime_error("横向速度换向超出允许误差");
    }
  }
  std::cout << "eskf_update_smoke: passed\n";
}
