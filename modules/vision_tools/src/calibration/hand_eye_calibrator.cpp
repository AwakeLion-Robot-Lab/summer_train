#include "vision_tools/calibration/hand_eye_calibrator.hpp"

#include <Eigen/Dense>
#include <Eigen/SVD>
#include <opencv2/calib3d.hpp>
#include <opencv2/core/eigen.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vision_tools {
namespace {

constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;
constexpr double kDegToRad = 3.14159265358979323846 / 180.0;

std::string lowerCase(std::string s)
{
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
}

std::string escapeJson(const std::string& input)
{
  std::ostringstream out;
  for (const unsigned char ch : input) {
    switch (ch) {
      case '"': out << "\\\""; break;
      case '\\': out << "\\\\"; break;
      case '\n': out << "\\n"; break;
      case '\r': out << "\\r"; break;
      case '\t': out << "\\t"; break;
      default: out << static_cast<char>(ch); break;
    }
  }
  return out.str();
}

Eigen::Matrix3d projectToSO3(const Eigen::Matrix3d& M)
{
  Eigen::JacobiSVD<Eigen::Matrix3d> svd(
    M, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Eigen::Matrix3d R = svd.matrixU() * svd.matrixV().transpose();
  if (R.determinant() < 0.0) {
    Eigen::Matrix3d U = svd.matrixU();
    U.col(2) *= -1.0;
    R = U * svd.matrixV().transpose();
  }
  return R;
}

std::vector<cv::Point3f> makeBoardPointsMeters(
  CalibrationPatternType pattern_type,
  cv::Size pattern_size,
  double square_size_mm)
{
  const double s = square_size_mm * 1e-3;
  std::vector<cv::Point3f> points;
  points.reserve(static_cast<std::size_t>(pattern_size.width * pattern_size.height));
  for (int row = 0; row < pattern_size.height; ++row) {
    for (int col = 0; col < pattern_size.width; ++col) {
      if (pattern_type == CalibrationPatternType::AsymmetricCircles) {
        points.emplace_back(
          static_cast<float>((2 * col + (row % 2)) * s),
          static_cast<float>(row * s),
          0.0F);
      } else {
        points.emplace_back(
          static_cast<float>(col * s),
          static_cast<float>(row * s),
          0.0F);
      }
    }
  }
  return points;
}

void loadIntrinsicsFromYaml(
  const std::filesystem::path& path,
  cv::Mat& camera_matrix,
  cv::Mat& dist_coeffs)
{
  const YAML::Node root = YAML::LoadFile(path.string());
  const YAML::Node calib = root["calibration"] ? root["calibration"] : root;
  const YAML::Node km = calib["camera_matrix"];
  const YAML::Node dc = calib["distortion_coefficients"];
  if (!km || !km.IsSequence() || km.size() != 3 || !dc || !dc.IsSequence()) {
    throw std::runtime_error(
      "invalid camera intrinsics YAML: " + path.string());
  }
  camera_matrix = cv::Mat(3, 3, CV_64FC1);
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      camera_matrix.at<double>(r, c) = km[r][c].as<double>();
    }
  }
  dist_coeffs = cv::Mat(1, static_cast<int>(dc.size()), CV_64FC1);
  for (std::size_t i = 0; i < dc.size(); ++i) {
    dist_coeffs.at<double>(0, static_cast<int>(i)) = dc[i].as<double>();
  }
}

std::vector<HandEyePoseSample> loadPoseFile(const std::filesystem::path& path)
{
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("failed to open poses file: " + path.string());
  }
  std::vector<HandEyePoseSample> samples;
  std::string line;
  std::size_t line_no = 0;
  while (std::getline(input, line)) {
    ++line_no;
    const auto hash = line.find('#');
    if (hash != std::string::npos) {
      line.erase(hash);
    }
    std::istringstream iss(line);
    std::string filename;
    double qw = 0.0, qx = 0.0, qy = 0.0, qz = 0.0;
    if (!(iss >> filename >> qw >> qx >> qy >> qz)) {
      continue;
    }
    double tx = 0.0, ty = 0.0, tz = 0.0;
    if (!(iss >> tx >> ty >> tz)) {
      tx = ty = tz = 0.0;
    }
    Eigen::Quaterniond q(qw, qx, qy, qz);
    if (!q.coeffs().allFinite() || q.norm() <= 1e-9) {
      throw std::runtime_error(
        "invalid quaternion on line " + std::to_string(line_no));
    }
    q.normalize();
    samples.push_back({filename, q, Eigen::Vector3d{tx, ty, tz}});
  }
  return samples;
}

struct ConsistencyEval {
  double rot_rms_deg{std::numeric_limits<double>::infinity()};
  double trans_rms_mm{std::numeric_limits<double>::infinity()};
  Eigen::Vector3d refined_t_bc{Eigen::Vector3d::Zero()};
  double cond_number{std::numeric_limits<double>::infinity()};
};

// Given R_barrel_camera, solve for optimal (t_barrel_camera, t_world_board) via linear LS:
//   R_wb_i * t_bc - t_wb = -(R_wb_i * R_bc * t_cb_i + t_wb_i)
ConsistencyEval evaluateConsistency(
  const std::vector<Eigen::Isometry3d>& T_wb_list,
  const std::vector<Eigen::Isometry3d>& T_cb_list,
  const Eigen::Matrix3d& R_bc,
  const Eigen::Vector3d& initial_t_bc)
{
  ConsistencyEval eval;
  const std::size_t n = T_wb_list.size();
  if (n < 3) {
    return eval;
  }

  Eigen::Matrix3d R_sum = Eigen::Matrix3d::Zero();
  std::vector<Eigen::Matrix3d> R_world_boards(n);
  for (std::size_t i = 0; i < n; ++i) {
    R_world_boards[i] = T_wb_list[i].linear() * R_bc * T_cb_list[i].linear();
    R_sum += R_world_boards[i];
  }
  const Eigen::Matrix3d R_mean = projectToSO3(R_sum);

  double rot_sq_sum = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const Eigen::AngleAxisd delta(R_mean.transpose() * R_world_boards[i]);
    const double deg = std::abs(delta.angle()) * kRadToDeg;
    rot_sq_sum += deg * deg;
  }
  eval.rot_rms_deg = std::sqrt(rot_sq_sum / static_cast<double>(n));

  // Linear least-squares for t_bc and t_world_board simultaneously.
  Eigen::MatrixXd A(static_cast<Eigen::Index>(3 * n), 6);
  Eigen::VectorXd b(static_cast<Eigen::Index>(3 * n));
  for (std::size_t i = 0; i < n; ++i) {
    const Eigen::Index row = static_cast<Eigen::Index>(3 * i);
    A.block<3, 3>(row, 0) = T_wb_list[i].linear();
    A.block<3, 3>(row, 3) = -Eigen::Matrix3d::Identity();
    b.segment<3>(row) =
      -(T_wb_list[i].linear() * R_bc * T_cb_list[i].translation()
        + T_wb_list[i].translation());
  }

  Eigen::JacobiSVD<Eigen::MatrixXd> svd(
    A, Eigen::ComputeThinU | Eigen::ComputeThinV);
  const auto& sv = svd.singularValues();
  if (sv.size() == 6 && sv(5) > 1e-9) {
    eval.cond_number = sv(0) / sv(5);
  } else {
    eval.cond_number = std::numeric_limits<double>::infinity();
  }

  const auto transScatterMm = [&](const Eigen::Vector3d& t_bc) {
    Eigen::Vector3d mean_t = Eigen::Vector3d::Zero();
    std::vector<Eigen::Vector3d> pts(n);
    for (std::size_t i = 0; i < n; ++i) {
      pts[i] = T_wb_list[i].linear() * (R_bc * T_cb_list[i].translation() + t_bc)
               + T_wb_list[i].translation();
      mean_t += pts[i];
    }
    mean_t /= static_cast<double>(n);
    double sq = 0.0;
    for (const auto& p : pts) {
      sq += (p - mean_t).squaredNorm();
    }
    return std::sqrt(sq / static_cast<double>(n)) * 1000.0;
  };

  Eigen::Vector3d ls_t_bc = initial_t_bc;
  if (std::isfinite(eval.cond_number) && eval.cond_number < 1e5) {
    const Eigen::VectorXd x = svd.solve(b);
    if (x.allFinite()) {
      ls_t_bc = x.head<3>();
    }
  }

  const double init_scatter = initial_t_bc.allFinite()
    ? transScatterMm(initial_t_bc)
    : std::numeric_limits<double>::infinity();
  const double ls_scatter = transScatterMm(ls_t_bc);
  if (ls_scatter <= init_scatter) {
    eval.refined_t_bc = ls_t_bc;
    eval.trans_rms_mm = ls_scatter;
  } else {
    eval.refined_t_bc = initial_t_bc;
    eval.trans_rms_mm = init_scatter;
  }
  return eval;
}

std::string emitExtrinsicYaml(
  const Eigen::Matrix3d& R_bc,
  const Eigen::Vector3d& t_bc)
{
  YAML::Emitter out;
  out.SetDoublePrecision(12);
  out << YAML::BeginMap;
  out << YAML::Key << "T_barrel_camera" << YAML::Value << YAML::BeginMap;
  out << YAML::Key << "rotation" << YAML::Value << YAML::BeginSeq;
  for (int r = 0; r < 3; ++r) {
    out << YAML::Flow << YAML::BeginSeq
        << R_bc(r, 0) << R_bc(r, 1) << R_bc(r, 2) << YAML::EndSeq;
  }
  out << YAML::EndSeq;
  out << YAML::Key << "translation" << YAML::Value << YAML::Flow << YAML::BeginSeq
      << t_bc.x() << t_bc.y() << t_bc.z() << YAML::EndSeq;
  out << YAML::EndMap;
  out << YAML::EndMap;
  return std::string{out.c_str()} + '\n';
}

}  // namespace

Eigen::Matrix3d nominalOpticalToBarrelRotation() noexcept
{
  Eigen::Matrix3d R;
  R << 0.0,  0.0, 1.0,
      -1.0,  0.0, 0.0,
       0.0, -1.0, 0.0;
  return R;
}

Eigen::Matrix3d composeBarrelCameraRotation(
  double roll_deg, double pitch_deg, double yaw_deg) noexcept
{
  const Eigen::AngleAxisd rz(yaw_deg * kDegToRad, Eigen::Vector3d::UnitZ());
  const Eigen::AngleAxisd ry(pitch_deg * kDegToRad, Eigen::Vector3d::UnitY());
  const Eigen::AngleAxisd rx(roll_deg * kDegToRad, Eigen::Vector3d::UnitX());
  const Eigen::Matrix3d R_offset = (rz * ry * rx).toRotationMatrix();
  return R_offset * nominalOpticalToBarrelRotation();
}

Eigen::Vector3d decomposeBarrelCameraOffsetDeg(
  const Eigen::Matrix3d& R_barrel_camera) noexcept
{
  const Eigen::Matrix3d R_offset =
    R_barrel_camera * nominalOpticalToBarrelRotation().transpose();
  // ZYX Tait-Bryan extraction: R_offset = Rz(yaw) * Ry(pitch) * Rx(roll).
  const double sin_pitch = std::clamp(-R_offset(2, 0), -1.0, 1.0);
  const double pitch = std::asin(sin_pitch);
  const double roll = std::atan2(R_offset(2, 1), R_offset(2, 2));
  const double yaw = std::atan2(R_offset(1, 0), R_offset(0, 0));
  return Eigen::Vector3d{roll * kRadToDeg, pitch * kRadToDeg, yaw * kRadToDeg};
}

HandEyeCalibratorResult solveHandEyeFromPoses(
  const std::vector<Eigen::Isometry3d>& T_world_barrel_list,
  const std::vector<Eigen::Isometry3d>& T_camera_board_list,
  const std::string& method)
{
  if (T_world_barrel_list.size() != T_camera_board_list.size()
      || T_world_barrel_list.size() < 4) {
    throw std::invalid_argument(
      "hand-eye calibration requires at least 4 paired poses");
  }

  const std::size_t n = T_world_barrel_list.size();
  std::vector<cv::Mat> R_g2b(n), t_g2b(n), R_t2c(n), t_t2c(n);
  for (std::size_t i = 0; i < n; ++i) {
    const Eigen::Matrix3d R_wb = T_world_barrel_list[i].linear();
    const Eigen::Vector3d t_wb = T_world_barrel_list[i].translation();
    const Eigen::Matrix3d R_cb = T_camera_board_list[i].linear();
    const Eigen::Vector3d t_cb = T_camera_board_list[i].translation();
    cv::eigen2cv(R_wb, R_g2b[i]);
    cv::eigen2cv(t_wb, t_g2b[i]);
    cv::eigen2cv(R_cb, R_t2c[i]);
    cv::eigen2cv(t_cb, t_t2c[i]);
  }

  struct MethodSpec {
    std::string name;
    cv::HandEyeCalibrationMethod cv_method;
  };
  const std::array<MethodSpec, 5> all_methods{{
    {"tsai", cv::CALIB_HAND_EYE_TSAI},
    {"park", cv::CALIB_HAND_EYE_PARK},
    {"horaud", cv::CALIB_HAND_EYE_HORAUD},
    {"andreff", cv::CALIB_HAND_EYE_ANDREFF},
    {"daniilidis", cv::CALIB_HAND_EYE_DANIILIDIS},
  }};

  const std::string requested = lowerCase(method);
  HandEyeCalibratorResult result;
  result.total_samples = n;
  result.used_samples = n;

  double best_score = std::numeric_limits<double>::infinity();
  bool found = false;

  for (const auto& spec : all_methods) {
    if (requested != "auto" && requested != spec.name) {
      continue;
    }
    HandEyeMethodScore score;
    score.method = spec.name;
    try {
      cv::Mat R_cv;
      cv::Mat t_cv;
      cv::calibrateHandEye(
        R_g2b, t_g2b, R_t2c, t_t2c, R_cv, t_cv, spec.cv_method);
      if (R_cv.rows != 3 || R_cv.cols != 3 || !cv::checkRange(R_cv)) {
        result.method_scores.push_back(score);
        continue;
      }
      Eigen::Matrix3d R_bc;
      Eigen::Vector3d t_bc = Eigen::Vector3d::Zero();
      cv::cv2eigen(R_cv, R_bc);
      R_bc = projectToSO3(R_bc);
      if (t_cv.total() == 3 && cv::checkRange(t_cv)) {
        cv::cv2eigen(t_cv.reshape(1, 3), t_bc);
      }

      const auto eval = evaluateConsistency(
        T_world_barrel_list, T_camera_board_list, R_bc, t_bc);
      score.board_rotation_rms_deg = eval.rot_rms_deg;
      score.board_translation_rms_mm = eval.trans_rms_mm;
      score.valid = std::isfinite(eval.rot_rms_deg) && std::isfinite(eval.trans_rms_mm);
      result.method_scores.push_back(score);

      const double combined = eval.rot_rms_deg * 10.0 + eval.trans_rms_mm;
      if (score.valid && combined < best_score) {
        best_score = combined;
        found = true;
        result.selected_method = spec.name;
        result.R_barrel_camera = R_bc;
        result.t_barrel_camera = eval.refined_t_bc;
        result.board_rotation_rms_deg = eval.rot_rms_deg;
        result.board_translation_rms_mm = eval.trans_rms_mm;
        result.translation_condition_number = eval.cond_number;
      }
    } catch (const cv::Exception&) {
      result.method_scores.push_back(score);
    }
  }

  if (!found) {
    throw std::runtime_error("all hand-eye calibration solvers failed");
  }

  result.install_rpy_deg = decomposeBarrelCameraOffsetDeg(result.R_barrel_camera);
  if (!std::isfinite(result.translation_condition_number)
      || result.translation_condition_number > 80.0) {
    result.warnings.emplace_back(
      "translation observability is weak (high condition number); "
      "vary both yaw and pitch across larger angles or keep CAD translation");
  }
  if (result.board_rotation_rms_deg > 1.0) {
    result.warnings.emplace_back(
      "world-frame board rotation scatter exceeds 1.0 deg; check IMU time alignment");
  }
  if (result.board_translation_rms_mm > 15.0) {
    result.warnings.emplace_back(
      "world-frame board translation scatter exceeds 15 mm; check square_size and poses");
  }
  result.quality_passed =
    result.board_rotation_rms_deg <= 1.0 && result.board_translation_rms_mm <= 15.0;
  result.yaml_snippet = emitExtrinsicYaml(result.R_barrel_camera, result.t_barrel_camera);
  return result;
}

HandEyeCalibratorResult calibrateHandEyeDirectory(
  const HandEyeCalibratorOptions& options)
{
  if (options.input_directory.empty()) {
    throw std::invalid_argument("hand-eye input directory is empty");
  }
  if (options.camera_yaml.empty()) {
    throw std::invalid_argument("camera intrinsics YAML path is empty");
  }
  const auto poses_path =
    options.poses_file.empty()
    ? (options.input_directory / "poses.txt")
    : options.poses_file;

  cv::Mat camera_matrix;
  cv::Mat dist_coeffs;
  loadIntrinsicsFromYaml(options.camera_yaml, camera_matrix, dist_coeffs);
  const auto samples = loadPoseFile(poses_path);
  if (samples.size() < options.min_views) {
    throw std::runtime_error(
      "poses file contains fewer entries than min_views");
  }

  const auto board_points = makeBoardPointsMeters(
    options.pattern_type, options.pattern_size, options.square_size_mm);
  const int cb_flags =
    cv::CALIB_CB_NORMALIZE_IMAGE
    | cv::CALIB_CB_EXHAUSTIVE
    | cv::CALIB_CB_ACCURACY;

  std::vector<Eigen::Isometry3d> T_wb_list;
  std::vector<Eigen::Isometry3d> T_cb_list;
  double total_reproj_sq = 0.0;
  std::size_t total_reproj_pts = 0;

  for (const auto& sample : samples) {
    const auto img_path = options.input_directory / sample.filename;
    const cv::Mat gray = cv::imread(img_path.string(), cv::IMREAD_GRAYSCALE);
    if (gray.empty()) {
      continue;
    }
    std::vector<cv::Point2f> corners;
    bool detected = false;
    if (options.pattern_type == CalibrationPatternType::Checkerboard) {
      detected = cv::findChessboardCornersSB(
        gray, options.pattern_size, corners, cb_flags);
    } else if (options.pattern_type == CalibrationPatternType::SymmetricCircles) {
      detected = cv::findCirclesGrid(
        gray, options.pattern_size, corners,
        cv::CALIB_CB_SYMMETRIC_GRID | cv::CALIB_CB_CLUSTERING);
    } else {
      detected = cv::findCirclesGrid(
        gray, options.pattern_size, corners,
        cv::CALIB_CB_ASYMMETRIC_GRID | cv::CALIB_CB_CLUSTERING);
    }
    if (!detected) {
      continue;
    }

    cv::Mat rvec;
    cv::Mat tvec;
    if (!cv::solvePnP(
          board_points, corners, camera_matrix, dist_coeffs,
          rvec, tvec, false, cv::SOLVEPNP_ITERATIVE)) {
      continue;
    }
    std::vector<cv::Point2f> projected;
    cv::projectPoints(
      board_points, rvec, tvec, camera_matrix, dist_coeffs, projected);
    for (std::size_t k = 0; k < projected.size(); ++k) {
      const cv::Point2f d = projected[k] - corners[k];
      total_reproj_sq += static_cast<double>(d.dot(d));
    }
    total_reproj_pts += projected.size();

    cv::Mat R_cv;
    cv::Rodrigues(rvec, R_cv);
    Eigen::Matrix3d R_cb;
    Eigen::Vector3d t_cb;
    cv::cv2eigen(R_cv, R_cb);
    cv::cv2eigen(tvec.reshape(1, 3), t_cb);

    Eigen::Isometry3d T_wb = Eigen::Isometry3d::Identity();
    T_wb.linear() = sample.q_world_barrel.toRotationMatrix();
    T_wb.translation() = sample.t_world_barrel;

    Eigen::Isometry3d T_cb = Eigen::Isometry3d::Identity();
    T_cb.linear() = R_cb;
    T_cb.translation() = t_cb;

    T_wb_list.push_back(T_wb);
    T_cb_list.push_back(T_cb);
  }

  if (T_wb_list.size() < options.min_views) {
    throw std::runtime_error(
      "only " + std::to_string(T_wb_list.size())
      + " paired views detected target corners; need at least "
      + std::to_string(options.min_views));
  }

  auto result = solveHandEyeFromPoses(T_wb_list, T_cb_list, options.method);
  result.total_samples = samples.size();
  result.used_samples = T_wb_list.size();
  result.reprojection_rms_px =
    total_reproj_pts > 0
    ? std::sqrt(total_reproj_sq / static_cast<double>(total_reproj_pts))
    : 0.0;
  return result;
}

std::string formatHandEyeResultJson(const HandEyeCalibratorResult& result)
{
  std::ostringstream out;
  out << std::fixed << std::setprecision(8);
  out << '{'
      << "\"selected_method\":\"" << escapeJson(result.selected_method) << "\","
      << "\"total_samples\":" << result.total_samples << ','
      << "\"used_samples\":" << result.used_samples << ','
      << "\"board_rotation_rms_deg\":" << result.board_rotation_rms_deg << ','
      << "\"board_translation_rms_mm\":" << result.board_translation_rms_mm << ','
      << "\"reprojection_rms_px\":" << result.reprojection_rms_px << ','
      << "\"translation_condition_number\":"
      << (std::isfinite(result.translation_condition_number)
          ? result.translation_condition_number : -1.0) << ','
      << "\"quality_passed\":" << (result.quality_passed ? "true" : "false") << ','
      << "\"install_rpy_deg\":["
      << result.install_rpy_deg.x() << ','
      << result.install_rpy_deg.y() << ','
      << result.install_rpy_deg.z() << "],"
      << "\"rotation\":[";
  for (int r = 0; r < 3; ++r) {
    if (r > 0) out << ',';
    out << '[' << result.R_barrel_camera(r, 0) << ','
        << result.R_barrel_camera(r, 1) << ','
        << result.R_barrel_camera(r, 2) << ']';
  }
  out << "],\"translation\":["
      << result.t_barrel_camera.x() << ','
      << result.t_barrel_camera.y() << ','
      << result.t_barrel_camera.z() << "],\"warnings\":[";
  for (std::size_t i = 0; i < result.warnings.size(); ++i) {
    if (i > 0) out << ',';
    out << '"' << escapeJson(result.warnings[i]) << '"';
  }
  out << "],\"method_scores\":[";
  for (std::size_t i = 0; i < result.method_scores.size(); ++i) {
    const auto& s = result.method_scores[i];
    if (i > 0) out << ',';
    out << "{\"method\":\"" << escapeJson(s.method) << "\","
        << "\"valid\":" << (s.valid ? "true" : "false") << ','
        << "\"board_rotation_rms_deg\":"
        << (std::isfinite(s.board_rotation_rms_deg) ? s.board_rotation_rms_deg : -1.0) << ','
        << "\"board_translation_rms_mm\":"
        << (std::isfinite(s.board_translation_rms_mm) ? s.board_translation_rms_mm : -1.0)
        << '}';
  }
  out << "],\"yaml_snippet\":\"" << escapeJson(result.yaml_snippet) << "\"}";
  return out.str();
}

}  // namespace vision_tools
