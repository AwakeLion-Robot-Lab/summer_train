#include "rune/f2-building/builder_detail.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace {
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
}

int main() {
  using namespace Rune::building_detail;
  cv::setNumThreads(1);
  const cv::Mat camera = (cv::Mat_<double>(3,3) << 900,0,640,0,910,480,0,0,1);
  const cv::Mat distortion = (cv::Mat_<double>(1,5) << -0.12,0.025,0.001,-0.002,0.003);
  Parameters truth;
  truth << 0.15,-0.25,0.08,0.05,-0.03,4.0;
  Rune::Geometry geometry;
  std::vector<cv::Point3d> anchors;
  std::vector<Field> fields;
  for (int sector=0; sector<5; ++sector) {
    const double angle = sector*2*std::numbers::pi/5;
    const double x = 0.65*std::cos(angle), y = 0.65*std::sin(angle);
    anchors.emplace_back(x,y,0);
    std::vector<cv::Point3d> model;
    for (int i=0; i<96; ++i) {
      const double a = i*2*std::numbers::pi/96;
      model.emplace_back(x+0.12*std::cos(a),y+0.06*std::sin(a),0);
    }
    std::vector<cv::Point> contour;
    for (const auto& pixel : project(model,truth,camera,distortion))
      contour.emplace_back(cvRound(pixel.x),cvRound(pixel.y));
    auto field = makeField(contour,model,geometry);
    require(field.has_value(), "distance field creation failed");
    fields.push_back(std::move(*field));
  }
  const auto pixels = project(anchors,truth,camera,distortion);
  const std::vector<double> weights{1.0,0.5,0.75,1.0,0.25};
  const auto r = rotation(truth);
  const Eigen::Vector3d vertical(r(0,1),r(1,1),r(2,1));
  const auto exact = evaluate(truth,anchors,pixels,{},camera,distortion,geometry,vertical,weights);
  require(exact.anchor_rms<1e-12 && exact.cost<1e-20, "exact pose residual mismatch");
  Parameters behind = truth;
  behind[5] = -4;
  require(!std::isfinite(evaluate(behind,anchors,pixels,fields,camera,distortion,geometry,vertical).cost),
          "behind-camera pose accepted");
  Parameters invalid = truth;
  invalid[0] = std::numeric_limits<double>::quiet_NaN();
  require(!std::isfinite(evaluate(invalid,anchors,pixels,fields,camera,distortion,geometry,vertical).cost),
          "non-finite pose accepted");
  auto invalid_fields = fields;
  invalid_fields.back().model.back().z = -10;
  require(!std::isfinite(evaluate(truth,anchors,pixels,invalid_fields,camera,distortion,geometry,vertical).cost),
          "behind-camera contour accepted");
  Parameters anchor_pose = truth;
  anchor_pose[3] += 0.01;
  auto anchor_evaluation = evaluate(anchor_pose,anchors,pixels,{},camera,distortion,geometry,{},weights);
  refine(anchor_pose,anchor_evaluation,anchors,pixels,{},camera,distortion,geometry,{},weights);
  require(anchor_evaluation.anchor_rms<1e-5, "anchor-only refinement inaccurate");
  for (std::size_t count=1; count<fields.size(); ++count) {
    const std::vector<Field> subset(fields.begin(),fields.begin()+count);
    const auto evaluation = evaluate(truth,anchors,pixels,subset,camera,distortion,geometry,{});
    require(evaluation.residual.size()==static_cast<Eigen::Index>(2*pixels.size()+96*count),
            "residual count mismatch");
    require(evaluation.anchor_rms<1e-12 && std::isfinite(evaluation.cost), "batched projection mismatch");
  }
  std::vector<double> timings;
  std::cout << std::setprecision(17);
  for (int sample=0; sample<120; ++sample) {
    Parameters pose = truth;
    pose[0] += 0.02;
    pose[3] += 0.01;
    pose[5] += 0.08;
    const auto start = std::chrono::steady_clock::now();
    auto evaluation = evaluate(pose,anchors,pixels,fields,camera,distortion,geometry,vertical,weights);
    const double before = evaluation.cost;
    refine(pose,evaluation,anchors,pixels,fields,camera,distortion,geometry,vertical,weights);
    const double ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    require(evaluation.cost<before && evaluation.anchor_rms<0.5, "refinement failed to converge");
    require((pose.tail<3>()-truth.tail<3>()).norm()<0.03, "refined position inaccurate");
    if (sample>=20) timings.push_back(ms);
    if (sample==0) {
      // 相同输入在优化前的真实精修结果，用于检查批处理与内存复用的数值一致性。
      Parameters reference;
      reference << 0.14993019598811,-0.25026041156321088,0.080041790850742423,
                   0.050013053322001851,-0.030021557935609233,4.0001001629721857;
      require((pose-reference).norm()<1e-8, "refined pose regression");
      require(std::abs(evaluation.cost-1.0057098355563983)<1e-8, "refined cost regression");
      std::cout << "pose " << pose.transpose() << "\ncost " << evaluation.cost
                << " rms " << evaluation.anchor_rms << " chamfer " << evaluation.chamfer_rms << '\n';
      const auto checked = evaluate(pose,anchors,pixels,fields,camera,distortion,geometry,vertical,weights);
      require((checked.residual-evaluation.residual).norm()<1e-12, "stored residual mismatch");
    }
  }
  std::sort(timings.begin(),timings.end());
  std::cout << "PASS median_ms=" << timings[50] << " p95_ms=" << timings[95] << '\n';
}
