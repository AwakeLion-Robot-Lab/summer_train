// Algorithm reference: SZURPVision/RP-26Rune, PowerRunePlane.
// See README.md and RP-26Rune-LICENSE in this directory.
// R/inactive-seed layout selection also references Alliance-Algorithm/
// rmcs_auto_aim_v2 (MIT); see ../f3-estimator/ALLIANCE-LICENSE.
#include "rune/f2-building/builder_detail.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/calib3d.hpp>
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>

namespace Rune::building_detail {

std::optional<Field> makeField(const std::vector<cv::Point>& contour,
                              const std::vector<cv::Point3d>& model,
                              const Geometry& g) {
  auto image=tools::geometry::makeContourDistanceField(
    contour,g.distance_field_padding_px,g.max_distance_field_pixels);
  if (!image) return {};
  return Field{std::move(*image),model};
}
namespace {
struct EvaluationWorkspace {
  std::vector<cv::Point3d> model;
  std::vector<cv::Point2d> projected;

  EvaluationWorkspace(const std::vector<cv::Point3d>& anchors, const std::vector<Field>& fields) {
    std::size_t count = anchors.size();
    for (const auto& field : fields) count += field.model.size();
    model.reserve(count);
    model.insert(model.end(),anchors.begin(),anchors.end());
    for (const auto& field : fields)
      model.insert(model.end(),field.model.begin(),field.model.end());
    projected.resize(count);
  }
};

void evaluateInto(Evaluation& e, EvaluationWorkspace& workspace, const Parameters& p,
                    const std::vector<cv::Point2d>& image, const std::vector<Field>& fields,
                    const cv::Mat& camera, const cv::Mat& distortion, const Geometry& g,
                    const std::optional<Eigen::Vector3d>& vertical,
                    const std::vector<double>& anchor_weights) {
  e.cost = std::numeric_limits<double>::infinity();
  e.anchor_rms = e.chamfer_rms = e.worst_contour_mean_square = 0;
  if (!inFront(workspace.model,p)) {
    e.residual.resize(0);
    e.projected_anchors.clear();
    return;
  }
  std::size_t count = 2*image.size()+(vertical && g.normal_vertical_weight_px>0 ? 1 : 0);
  for (const auto& f : fields) {
    count += f.model.size();
  }
  e.residual.resize(count);
  int index = 0;
  const auto append = [&](double raw, double weight) {
    // Signed square root of the Huber loss: LM minimizes this robust objective.
    const double a = std::abs(raw), delta = g.huber_delta_px;
    const double robust = a <= delta ? raw : std::copysign(std::sqrt(2*delta*a-delta*delta), raw);
    e.residual[index++] = weight*robust;
  };
  // 同一位姿的锚点和各组轮廓共用一次投影，精修期间复用连续数组。
  cv::projectPoints(workspace.model,cv::Vec3d(p[0],p[1],p[2]),
                    cv::Vec3d(p[3],p[4],p[5]),camera,distortion,workspace.projected);
  e.projected_anchors.assign(workspace.projected.begin(),workspace.projected.begin()+image.size());
  double sum = 0;
  for (std::size_t i=0; i<image.size(); ++i) {
    const auto delta = e.projected_anchors[i]-image[i];
    const double weight = (i < anchor_weights.size() && std::isfinite(anchor_weights[i]) && anchor_weights[i] > 0)
        ? anchor_weights[i] : 1.0;
    sum += delta.dot(delta);
    append(delta.x,weight); append(delta.y,weight);
  }
  e.anchor_rms = std::sqrt(sum/image.size());
  double contour_sum = 0;
  const double cap = std::max(10.0,4*g.max_chamfer_error_px);
  std::size_t offset = image.size();
  for (const auto& f : fields) {
    double field_sum = 0;
    // Normalize each semantic class so dense arm samples cannot drown out R/armor.
    const double weight = std::sqrt(image.size()*g.contour_weight/(fields.size()*f.model.size()));
    for (std::size_t i=0; i<f.model.size(); ++i) {
      const auto& pixel = workspace.projected[offset++];
      const double distance = tools::geometry::sampleDistanceField(f.image,pixel,cap);
      field_sum += distance*distance;
      append(distance,weight);
    }
    const double mean_square = field_sum/f.model.size();
    contour_sum += mean_square;
    e.worst_contour_mean_square = std::max(e.worst_contour_mean_square, mean_square);
  }
  e.chamfer_rms = fields.empty() ? 0 : std::sqrt(contour_sum/fields.size());
  if (vertical && g.normal_vertical_weight_px>0) {
    const auto r=rotation(p);
    const Eigen::Vector3d normal(r(0,2),r(1,2),r(2,2));
    e.residual[index++]=std::sqrt(image.size()/5.0)*g.normal_vertical_weight_px*normal.dot(*vertical);
  }
  if (!e.residual.allFinite()) {
    e.residual.resize(0);
    e.projected_anchors.clear();
    return;
  }
  e.cost = e.residual.squaredNorm();
}
} // namespace

Evaluation evaluate(const Parameters& p, const std::vector<cv::Point3d>& anchors,
                    const std::vector<cv::Point2d>& image, const std::vector<Field>& fields,
                    const cv::Mat& camera, const cv::Mat& distortion, const Geometry& g,
                    const std::optional<Eigen::Vector3d>& vertical,
                    const std::vector<double>& anchor_weights) {
  EvaluationWorkspace workspace(anchors,fields);
  Evaluation e;
  evaluateInto(e,workspace,p,image,fields,camera,distortion,g,vertical,anchor_weights);
  return e;
}
void refine(Parameters& p, Evaluation& e, const std::vector<cv::Point3d>& anchors,
            const std::vector<cv::Point2d>& image, const std::vector<Field>& fields,
            const cv::Mat& k, const cv::Mat& d, const Geometry& g,
            const std::optional<Eigen::Vector3d>& vertical,
            const std::vector<double>& anchor_weights) {
  double lambda = 1e-3;
  EvaluationWorkspace workspace(anchors,fields);
  Evaluation a, b, next;
  Eigen::MatrixXd jacobian(e.residual.size(),6);
  for (int iteration=0; iteration<g.refinement_iterations; ++iteration) {
    for (int j=0; j<6; ++j) {
      const double step = 1e-5*std::max(1.0,std::abs(p[j]));
      Parameters plus=p, minus=p;
      plus[j]+=step; minus[j]-=step;
      evaluateInto(a,workspace,plus,image,fields,k,d,g,vertical,anchor_weights);
      evaluateInto(b,workspace,minus,image,fields,k,d,g,vertical,anchor_weights);
      if (a.residual.size()!=e.residual.size() || b.residual.size()!=e.residual.size()) return;
      jacobian.col(j)=(a.residual-b.residual)/(2*step);
    }
    Eigen::Matrix<double,6,6> h = jacobian.transpose()*jacobian;
    const Parameters gradient = jacobian.transpose()*e.residual;
    for (int j=0; j<6; ++j) h(j,j) += lambda*std::max(1.0,h(j,j));
    const Parameters delta = -h.ldlt().solve(gradient);
    if (!delta.allFinite() || delta.norm()<1e-8) break;
    const Parameters trial=p+delta;
    evaluateInto(next,workspace,trial,image,fields,k,d,g,vertical,anchor_weights);
    if (next.cost < e.cost && next.anchor_rms <= g.max_reprojection_error_px) {
      const double improvement=e.cost-next.cost;
      p=trial; std::swap(e,next);
      lambda=std::max(1e-9,lambda*0.3);
      if (improvement < 1e-7) break;
    } else {
      lambda*=10;
      if (lambda>1e9) break;
    }
  }
}
} // namespace Rune::building_detail
