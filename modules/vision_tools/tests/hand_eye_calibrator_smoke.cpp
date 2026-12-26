#include "vision_tools/calibration/hand_eye_calibrator.hpp"

#include <cmath>
#include <iostream>
#include <vector>

int main()
{
  // Ground-truth T_barrel_camera with non-zero mounting tilt + translation.
  const Eigen::Matrix3d true_R_bc =
    vision_tools::composeBarrelCameraRotation(1.2, -2.5, 0.8);
  const Eigen::Vector3d true_t_bc{0.072, 0.061, 0.043};
  Eigen::Isometry3d T_bc = Eigen::Isometry3d::Identity();
  T_bc.linear() = true_R_bc;
  T_bc.translation() = true_t_bc;

  // Stationary board placed 1.4 m in front of the gimbal in world frame.
  Eigen::Isometry3d T_world_board = Eigen::Isometry3d::Identity();
  T_world_board.linear() =
    (Eigen::AngleAxisd(0.15, Eigen::Vector3d::UnitZ())
     * Eigen::AngleAxisd(-0.1, Eigen::Vector3d::UnitY())).toRotationMatrix();
  T_world_board.translation() = Eigen::Vector3d{1.40, 0.05, 0.12};

  // Pure-rotation gimbal poses (t_world_barrel = 0) spanning yaw, pitch, and slight roll.
  std::vector<Eigen::Isometry3d> T_wb_list;
  std::vector<Eigen::Isometry3d> T_cb_list;
  for (int i = 0; i < 18; ++i) {
    const double phase = 2.0 * 3.14159265358979323846 * static_cast<double>(i) / 18.0;
    const double yaw = 0.35 * std::sin(phase);
    const double pitch = 0.25 * std::cos(phase * 1.5);
    const double roll = 0.08 * std::sin(phase * 2.0);
    Eigen::Isometry3d T_wb = Eigen::Isometry3d::Identity();
    T_wb.linear() =
      (Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ())
       * Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY())
       * Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX())).toRotationMatrix();

    // T_camera_board = (T_world_barrel * T_barrel_camera)^-1 * T_world_board
    const Eigen::Isometry3d T_cb = (T_wb * T_bc).inverse() * T_world_board;
    T_wb_list.push_back(T_wb);
    T_cb_list.push_back(T_cb);
  }

  const auto result = vision_tools::solveHandEyeFromPoses(T_wb_list, T_cb_list, "auto");
  const Eigen::AngleAxisd rot_err(true_R_bc.transpose() * result.R_barrel_camera);
  const double rot_err_deg = std::abs(rot_err.angle()) * 180.0 / 3.14159265358979323846;
  const double trans_err_mm = (true_t_bc - result.t_barrel_camera).norm() * 1000.0;

  if (rot_err_deg > 1e-2) {
    std::cerr << "Hand-eye rotation error too large: " << rot_err_deg << " deg\n";
    return 1;
  }
  if (trans_err_mm > 0.5) {
    std::cerr << "Hand-eye translation error too large: " << trans_err_mm << " mm\n";
    return 2;
  }
  if (!result.quality_passed) {
    std::cerr << "Hand-eye synthetic calibration failed quality check\n";
    return 3;
  }
  if (std::abs(result.install_rpy_deg.x() - 1.2) > 0.05
      || std::abs(result.install_rpy_deg.y() - (-2.5)) > 0.05
      || std::abs(result.install_rpy_deg.z() - 0.8) > 0.05) {
    std::cerr << "Install RPY decomposition mismatch: "
              << result.install_rpy_deg.transpose() << '\n';
    return 4;
  }

  std::cout << "Hand-eye calibrator smoke test passed (method="
            << result.selected_method << ", rot_err=" << rot_err_deg
            << " deg, trans_err=" << trans_err_mm << " mm)\n";
  return 0;
}
