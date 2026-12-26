# 录像、标定与回放工具

通用实现在 [`modules/vision_tools/README.md`](../modules/vision_tools/README.md)，可以独立复制构建。此处只记录本项目的相机、串口和算法适配入口。

| 工具 | 构建 | 运行示例 |
|---|---|---|
| 原始视频及姿态采集 | `xmake build record_capture` | `xmake run record_capture --preview=false --fps=90 --output-dir=records` |
| 棋盘格采图 | `xmake build camera_capture` | `xmake run camera_capture --fps=1 --output-dir=calibration_images` |
| 相机内参标定 | `xmake build camera_calibrator` | `xmake run camera_calibrator calibration_images/<会话目录> --cols=11 --rows=8 --square-size=15 --releasing-object=true` |
| 手眼外参标定 | `xmake build hand_eye_calibrator` | `xmake run hand_eye_calibrator <采图目录> --camera-yaml=config/camera_config.yaml --cols=11 --rows=8 --square-size=15` |
| 打符视频回放 | `xmake build buff_video_replay` | `xmake run buff_video_replay <视频.mkv或视频.avi> --playback-mode=realtime --timing-source=auto` |
| Web 调试、标定与回放 | 无需 C++ 单独构建 | `.venv/bin/python web.py`（标定工作台位于 `/calibration`） |

`record_capture` 只接收串口姿态，不发送云台控制帧。它使用本项目的 `config/camera_config.yaml`、`config/serial_config.yaml`，输出同名 **MKV/TXT**。MKV 内每帧保存真实采集时间（毫秒精度），普通播放器也能按原速播放；TXT 保留原始秒数和 `w x y z`，每行对应一张原始画面，不补重复帧。

采集时先将图像存入有界队列，继续接收后续画面，等姿态历史覆盖图像时刻后再保存。`--pose-wait-ms=-1`（默认）自动采用 `max(0, pose_delay_ms) + max(20, pose_wait_ms)` 向上取整的等待预算，当前配置是 42 ms；也可显式指定等待毫秒数。只有超时或队列溢出才丢弃等待中的画面，结束时先等待最后几帧配对，再关闭串口。`--fps` 是采样上限，实际帧率低于它也不会快放。结束日志报告 `written`、`missing_pose`、`pending_overflow`、`writer_dropped`、`camera_dropped`；写盘失败或一帧也没保存时返回失败。

也可以在 `config/auto_aim.yaml` 顶层 `recorder` 节启用主程序原图录像；默认关闭。主程序保留原有 AVI 默认格式，设置 `capture_timestamps: true` 可启用 MKV。主程序录制时在叠加绘制前复制原图，处理完当前帧后写入，避免录像里混进调试标记。

标定 CLI 默认使用 11×8 **内角点**（对应 12×9 方格，单格 `15 mm`），也支持通过 `--pattern` 切换 `checkerboard` / `symmetric_circles` / `asymmetric_circles`，通过 `--releasing-object=true` 启用 OpenCV `calibrateCameraRO` 以补偿非理想平面标定板翘曲。`camera_calibrator` 输出 `calibration.yaml`、含 X/Y/Size/Skew 覆盖度和畸变曲线的 `report.yaml`、残差向量场 `residual_field.png`、覆盖热力图 `coverage.png` 及去畸变对比预览。`hand_eye_calibrator` 用于结合云台姿态 `poses.txt` 解算 `T_barrel_camera` 静态外参。推荐直接通过 Web 标定工作台（`/calibration`）可视化预检、标定并安全写入 `config/camera_config.yaml`（自动保留注释与未修改的外参/内参节）。详细调研与设计见 [`docs/camera_calibration_upgrade.md`](camera_calibration_upgrade.md)。

`buff_video_replay` 的 `--playback-mode=realtime` 按实际时间轴播放，处理跟不上时跳帧；`--playback-mode=all` 保留逐帧处理。`--timing-source=auto` 优先读取 AVI 同名 TXT 的实际采集时间。若只有 AVI，无法从容器的固定 FPS 还原采集掉帧造成的时间空洞。Web 调试回放使用 `frames/index.jsonl` 中的逐帧采集时刻，旧的无索引录制仍按固定间隔播放。
