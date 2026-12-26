# 相机标定方案调研与升级设计

本文档记录对 GitHub 高 Star 相机标定开源方案的调研总结，以及据此对本项目标定流水线与可视化 Web 工作台的优化方案。

---

## 一、GitHub 高 Star 相机标定方案调研

| 开源项目 | GitHub Stars（约） | 核心定位 | 值得借鉴的关键特性 |
|---|---:|---|---|
| [ethz-asl/kalibr](https://github.com/ethz-asl/kalibr) | ~5.9k | 多相机 + IMU 联合标定金标准 | 重投影残差空间分布可视化、异常观测鲁棒剔除、带唯一 ID 标定板（AprilGrid）抗遮挡 |
| [hengli/camodocal](https://github.com/hengli/camodocal) | ~1.3k | C++ 通用多模型相机内外参标定 | 多相机模型抽象、纯 C++ 离线标定工程结构 |
| [ros-perception/image_pipeline](https://github.com/ros-perception/image_pipeline) (`camera_calibration`) | ~970 | ROS 工业界标准交互式采图标定 | **X / Y / Size / Skew 四维覆盖进度条**，在采图阶段主动引导操作者覆盖四角、远近与倾角 |
| [TongjiSuperPower/sp_vision_25](https://github.com/TongjiSuperPower/sp_vision_25) | ~770+ | RoboMaster 非 ROS 视觉框架 | 完整的 `capture` → `calibrate_camera`（内参）→ `calibrate_handeye` / `calibrate_robotworld_handeye`（云台手眼外参）工程闭环 |
| [dkogan/mrcal](https://github.com/dkogan/mrcal) | ~350 | NASA JPL 下一代高精度相机建模工具 | **诚实的不确定度分析**、**交叉验证**、**非理想平面标定板形变建模**（对应 OpenCV `calibrateCameraRO`）、**残差向量场（Residual Vector Field）诊断图** |
| [castacks/tartancalib](https://github.com/castacks/tartancalib) | — | 大视场/广角迭代标定工具箱 | 边缘高畸变区域自适应精修与迭代重投影收敛 |
| [JokerJohn/IntrinsicCalib](https://github.com/JokerJohn/IntrinsicCalib) & [spectacularAI](https://github.com/spectacularAI/sdk) | — | 自动化内参标定与浏览器可视化报告 | 基于残差自动过滤低质图与选择畸变阶数；输出可直接在浏览器交互审查的诊断报告 |

### 对本项目的核心启发

1. **避免“拍了很多张但空间覆盖不均”**（借鉴 ROS `image_pipeline`）：在标定前和标定报告中引入定量 **X / Y / Size / Skew 四维覆盖率**与 **6×4 空间角点热力图 + 四角覆盖检查**。
2. **应对普通标定板非理想平面度**（借鉴 `mrcal` & OpenCV `calibrateCameraRO`）：支持 **Releasing Object（释放标定板物点）** 优化，在普通打印贴板/亚克力板存在轻微翘曲时显著降低系统性误差，并量化报告板面最大翘曲量。
3. **残差方向性诊断**（借鉴 `mrcal` / `kalibr`）：除整体 RMS 柱状图外，新增**重投影残差向量场 (`residual_field.png`)** 与**径向畸变曲线**，一眼识别高阶畸变未拟合、边缘拖影或滚动快门误差。
4. **补齐 RoboMaster 手眼外参标定闭环**（借鉴 `sp_vision_25`）：增加基于 `cv::calibrateHandEye` + 静止靶标一致性检验的 `hand_eye_calibrator`，利用云台多角度姿态 `q_world_barrel` 与标定板 PnP 位姿解算实测 `T_barrel_camera`，替代 CAD 名义值。
5. **运行时安全防线**：主程序读取相机帧后强制校验 `CameraCalibration::matchesImageSize()`，避免改 ROI/binning 后静默沿用错配内参。

---

## 二、本项目优化落地内容

### 1. 内参标定核心升级 (`modules/vision_tools/src/calibration/high_precision_calibrator.cpp`)
- **多标定板支持**：支持棋盘格（`checkerboard`，`findChessboardCornersSB`）、对称圆点阵列（`symmetric_circles`）、非对称圆点阵列（`asymmetric_circles`）。
- **Releasing Object 模式 (`--releasing-object`)**：调用 `cv::calibrateCameraRO` 联合优化相机内参与标定板 3D 物点微弯形变，并在报告中对比标准平面法与 RO 法 RMS 及最大物点偏移。
- **ROS 风格 4D 覆盖度 + 6×4 空间热力图**：计算 `x_progress / y_progress / size_progress / skew_progress`、四角边缘覆盖率与网格角点密度，写入 `report.yaml` 的 `coverage` 节。
- **扩展诊断产物**：新增 `residual_field.png`（60× 放大残差向量场）、水平/垂直/对角视场角 `fov_deg`、径向畸变采样曲线 `distortion_curve`，以及每帧归一化中心与倾角。
- **快速预检模式 (`--scan-only`)**：不跑全量非线性优化，直接输出 JSON 格式的角点检测结果、4D 覆盖进度与 6×4 网格密度，供 Web 工作台在标定前即时引导采图。

### 2. 云台手眼外参标定 (`modules/vision_tools/src/calibration/hand_eye_calibrator.cpp`)
- 新增 `hand_eye_calibrator` 库与命令行工具：读取标定板图像与对应 `T_world_barrel` 姿态（`poses.txt`），结合已知内参解算各帧 `T_camera_board`。
- 自动对比 OpenCV 多种手眼求解器（Tsai / Park / Horaud / Andreff / Daniilidis），并以静止标定板在 `world` 系中的位姿一致性（旋转离散度 deg、位置离散度 mm）作为客观指标自动择优并剔除离群帧。
- 对云台纯旋转（`t_world_barrel = 0`）场景额外支持最小二乘平移求解与可观性条件数提示，直接输出兼容 `config/camera_config.yaml` 的 `T_barrel_camera` YAML 片段。

### 3. 运行时分辨率一致性防线 (`src/runtime/auto_aim_runtime.cpp`)
- 首帧或分辨率变化时调用 `camera_calibration->matchesImageSize(frame.size())`，若不一致立即记录 `ERROR` 日志并禁用 `tracker` 与 `buff_runtime`，同时通过 `WebSink` 上报 `calibration_size_mismatch` 事件。

### 4. 可视化相机标定 Web 工作台 (`modules/vision_tools/web_debug/`)
- 集成到现有 FSVISION Web 调试台（`.venv/bin/python web.py`，路由 `/calibration`），100% 离线可用、零新增 Python 依赖。
- 提供 4 大工作区：**数据集与采图（含拖拽上传、硬件采图启停、4D 覆盖预检热力图）**、**内参标定与多维诊断（实时进度、误差柱状图联动看图、残差向量场、去畸变对比滑块、一键安全写入 `camera_config.yaml`）**、**手眼外参 `T_barrel_camera` 标定与微调**、**历史标定结果横向对比**。
