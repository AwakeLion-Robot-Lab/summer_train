# 自瞄系统部署与帧率优化指南：Jetson Orin NX (Super)

本文档面向在 **NVIDIA Jetson Orin NX（Super 模式，JetPack 6.x）** 上部署本工程，并继续做帧率/延迟优化的开发者。内容来自在 x86 开发机（i7-13620H + Intel UHD + RTX 4060 Laptop）上已验证的优化与测量结果。

> **验证边界（请先读）**
> - x86 上已验证：OpenVINO 与 TensorRT 两条后端的构建、回放基准、精度回归、全部冒烟测试。
> - **Jetson / arm64 分支从未在真机上编译或运行过**。`xmake.lua` 的 arm64 库目录选择、`TensorRtBackend` 在 Jetson 上的行为、下文所有 Jetson 帧率数字，都需要你上机验证。文中凡标 **【待实测】** 的都是估计或建议，不是测量值。

---

## 1. 系统结构与帧率由什么决定

```text
相机线程(LatestBuffer) ──► 视觉线程 ──► 单槽交接(SingleFramePipeline) ──► 主线程
  Bayer 采集                camera->read(Bayer→BGR)                       规划 MPC / 火控
                            pre   letterbox 到 640x640                    串口下发(独立线程 200Hz)
                            infer TensorRT 推理(GPU)                      遥测 / 可选叠加层
                            dec   解码 + NMS
                            side  侧边灯条剖面搜索(藏在 infer 窗口里)
                            est   PnP + ESKF 跟踪
```

稳态帧率 = `min(相机硬限, 视觉线程上限, 主线程上限)`：

| 环节 | 位置 | 说明 |
| --- | --- | --- |
| 相机硬限 | [hikrobot.cpp:148-149](tools/camera_sdk/hikrobot/hikrobot.cpp#L148-L149) | 目前显式锁 `AcquisitionFrameRate = 165`，周期 6.06 ms |
| 视觉线程 | [auto_aim_runtime.cpp](src/runtime/auto_aim_runtime.cpp) `processArmorVision` | 采图转码 + pre + infer + dec + est，是通常的瓶颈 |
| 主线程 | 同上 `run()` | 规划/控制/遥测；`debug.overlay` 打开时画图是大头 |
| 串口 | [serial_config.yaml](config/serial_config.yaml) `tx_rate_hz: 200` | 独立线程，不限制视觉帧率 |

已有的流水线是**有界单槽**：视觉线程最多比主线程提前 1 帧，不会积压旧帧。

---

## 2. x86 开发机上的参考数据（用于对照，不是 Jetson 数据）

离线回放工具 `armor_pipeline_replay`（模型 `szu-v8n-fp16`，1440x1080 录像，流水线模式）：

| 后端 / 硬件 | 流水线 FPS | `vision_ms` | `infer` | 备注 |
| --- | ---: | ---: | ---: | --- |
| OpenVINO + Intel UHD 核显（优化前） | 100–102 | 9.1–9.25 | ~8 ms | 基线 |
| OpenVINO + Intel UHD 核显（优化后） | 110–115 | 8.2–8.5 | 7.5–7.8 ms | 已吃满核显 |
| TensorRT + RTX 4060 Laptop | 388–439 | 1.9–2.0 | 1.45–1.6 ms | `pre` 0.18–0.25 ms，`est` ~0.19 ms |

要点：
- 回放不含相机采集、Bayer 转码、串口、UDP、显示，**不等于实车帧率**。
- 实机 TensorRT 日志里曾稳定跑到 `fps ≈ 162–165`（打满 165 Hz 相机上限），见 `logs/logger_l6_telemetry.log` 的 `runtime performance`。
- 曾出现过掉到 30 FPS：原因不是算力，是笔记本**拔掉电源后 CPU 被限到 400 MHz、GPU 被限功耗**，所有纯 CPU 阶段同时慢约 8 倍。Jetson 上对应的是 **功耗模式 / 温控降频**，见第 6 节。

---

## 3. 在 Orin NX Super 上构建

### 3.1 系统前提

- JetPack 6.x（Ubuntu 22.04，自带 CUDA / TensorRT / OpenCV）。先确认版本：
  ```bash
  cat /etc/nv_tegra_release
  dpkg -l | grep -E "nvinfer|cuda-toolkit|libopencv" | head
  nvcc --version
  ```
- 依赖包（按实际缺什么补）：
  ```bash
  sudo apt install -y build-essential libusb-1.0-0-dev libyaml-cpp-dev \
      libeigen3-dev libceres-dev libx11-dev nlohmann-json3-dev
  ```
- xmake：官方脚本安装即可。

### 3.2 编译器

`xmake.lua` 现在**仅当 `/usr/bin/g++-13` 存在时才固定 gcc-13**，否则用系统默认 g++（JetPack 6 为 gcc 11）。本工程是 C++20（用到 `std::jthread`、`std::stop_token`、`std::span`、`requires`、`std::bit_cast`），gcc 11 理论上够用，但**未验证**。若编译报 C++20 特性缺失：
```bash
sudo apt install -y g++-13   # 需要额外源时再加 ppa:ubuntu-toolchain-r/test
```

### 3.3 配置并编译（只开 TensorRT）

Jetson 上没有 OpenVINO，必须关掉：

```bash
xmake f -m release --use_tensorrt=y --use_openvino=n -y
xmake build auto_aim
xmake build armor_pipeline_replay   # 离线基准，依赖任一推理后端
xmake build track_diag
```

`xmake.lua` 已做的 Jetson 适配：
- 相机 SDK 链接目录按 `is_arch("arm64","aarch64")` 选 `lib/arm64`（[xmake.lua:131-134](xmake.lua#L131-L134)）。**请先确认 `tools/camera_sdk/hikrobot/lib/arm64`、`mindvision/lib/arm64` 里确实有对应的 `.so`**，仓库里只确认过目录存在。
- `armor_pipeline_replay` / `auto_aim_test_armor` / `track_diag` 在 `use_openvino` 或 `use_tensorrt` 任一开启时生成。
- TensorRT/CUDA 探测路径已包含 `aarch64-linux-gnu`；若在非常规位置，加 `--tensorrt_root=... --cuda_root=...`。

### 3.4 在 Jetson 本机生成引擎（必须）

`.engine` 绑定 GPU 架构与 TensorRT 版本，**不能复用 x86 上生成的引擎**。

```bash
/usr/src/tensorrt/bin/trtexec \
  --onnx=model/armor_model/szu-v8n-fp16.onnx \
  --saveEngine=model/armor_model/szu-v8n-fp16-orin.engine \
  --stronglyTyped
```

说明：
- 该 ONNX 本身是 FP16，`--stronglyTyped` 就是 x86 上验证过的构建方式；`TensorRtBackend` 从 `.onnx` 现场构建时在 TensorRT ≥10 也走 strongly typed。
- `TensorRtBackend` 要求**静态形状、`[1,3,H,W]` 输入、FP16/FP32、`kLINEAR` I/O**。不要加会改 I/O 布局的 `--inputIOFormats` 之类参数。
- 记下 `trtexec` 输出的 `GPU Compute Time`，这是 `infer_ms` 的下限参考（x86 RTX 4060 上中位 0.647 ms）。

### 3.5 修改配置

[config/auto_aim.yaml](config/auto_aim.yaml)（`inference` 段）：

```yaml
inference:
  backend: "tensorrt"
  model_path: "/绝对路径/model/armor_model/szu-v8n-fp16-orin.engine"
  device: "CUDA:0"
```

上车前把 `debug.overlay` 设为 `false`（叠加层画图会占主线程）。`debug.plot` 保留 `true` 可以在 PlotJuggler 看 `pipeline` 耗时字段，开销很小。

---

## 4. 验证步骤（建议按顺序）

1. **引擎可加载 + 数值正确**
   ```bash
   xmake run armor_pipeline_optimization_smoke   # 含 TensorRT LUT 转换的逐位一致性测试
   xmake run armor_pipeline_replay video/armor/3m_run_mid.avi
   ```
   看三件事：能加载引擎；串行/流水线四次运行的 `hash=` 完全一致；`targets/valid_plans` 为 240。
2. **精度回归**
   ```bash
   xmake run track_diag video/armor/3m_high -o /tmp/diag_orin
   xmake run track_diag video/armor/3m_run_fast -o /tmp/diag_orin_fast
   ```
   x86 参考（`3m_high`）：`Tracking 1913 / 0 丢跟踪`，100 ms 车心预测 mean ≈ 15 mm。FP16 引擎在不同 GPU 上会有亚像素级差异，应基本重合；若 `丢跟踪` 不为 0 或 NIS 明显变大，先检查引擎是否在本机重新生成。
3. **实机运行并读指标**（见第 5 节）。

---

## 5. 帧率分析方法：先量，再改

实机运行后，日志每 2 秒输出一行 `runtime performance`（[auto_aim_runtime.cpp](src/runtime/auto_aim_runtime.cpp) 的 `PerformanceWindow`）：

```bash
grep 'runtime performance' logs/logger_l6_telemetry.log | tail -n 5
```

关键字段（均为 mean/p50/p95，单位 ms，`fps` 为窗口内帧数/秒）：

| 字段 | 含义 | 看它判断什么 |
| --- | --- | --- |
| `camera_read_ms` | `camera->read()`，含 **Bayer→BGR 转码** | 这在 ARM CPU 上可能偏大，是优先怀疑对象 |
| `preprocess_ms` | letterbox 缩放（直写 / 复用缓冲） | |
| `infer_ms` | TensorRT：CPU 查表预处理 + H2D + 推理 + D2H + FP16→FP32 | 对比 `trtexec` 的 GPU 时间，差值就是搬运与 CPU 转换开销 |
| `decode_ms` / `side_light_ms` / `estimate_ms` | 解码、侧灯条、PnP+ESKF | 纯 CPU，反映 CPU 频率是否被压 |
| `plan_control_ms` | MPC + 火控 | 同上 |
| `main_wait_ms` | 主线程等视觉结果的时间 | 大 ⇒ 视觉线程是瓶颈；≈0 ⇒ 主线程是瓶颈 |
| `result_age_ms` | 结果交接年龄 | |
| `draw_ms` | 叠加层绘制 | `overlay:false` 时应≈0 |
| `loop_ms` | 主线程整圈 | |

**读法**：
- `main_wait_ms` 明显 > 0 且 `fps` 低于相机 165 ⇒ 视觉线程是瓶颈，看 `camera_read_ms + preprocess + infer + decode + estimate` 谁最大。
- `main_wait_ms ≈ 0` ⇒ 主线程是瓶颈，看 `plan_control_ms`、`draw_ms`。
- **所有纯 CPU 阶段同时按同一倍数变慢** ⇒ CPU 降频（功耗模式/温度），不是算法问题（x86 上拔电就是这个现象：所有 CPU 阶段齐刷刷慢约 8 倍）。

同时开 `xmake run tegrastats`（或 `sudo tegrastats`）观察 CPU/GPU 频率、利用率、温度、功耗。

---

## 6. Jetson 专项调优清单

按"收益大且风险小"的顺序。每改一项都重新量一次第 5 节的指标。

### 6.1 功耗模式与时钟（第一步，必做）

```bash
sudo nvpmodel -q            # 查看当前模式
sudo nvpmodel -q --verbose  # 对照本机的模式表
sudo nvpmodel -m <MAXN/Super 对应编号>   # 编号以本机表为准，不要凭记忆写
sudo jetson_clocks          # 锁最高频；重启后失效
```

- Super 模式的编号与名称随 JetPack 版本不同，**以 `nvpmodel -q --verbose` 输出为准**。
- 比赛供电需确认能支撑所选模式；供电不足会触发降频，表现就是第 5 节里"所有 CPU 阶段同比变慢"。
- 注意散热：`tegrastats` 里温度逼近限制值时会降频，需要风扇/风道保证。

### 6.2 `infer_ms` 远大于 `trtexec` 的 GPU 时间

当前 `TensorRtBackend`（[tensorrt_backend.cpp](src/armor/l1_perception/inference/backends/tensorrt_backend.cpp)）每帧的 CPU 工作：
1. 用 256 项查表把 `U8 NHWC` 拆成 `FP16 NCHW`，写入页锁定缓冲（x86 上 640x640x3 约 0.34 ms；**ARM 核更慢，【待实测】**）；
2. `cudaMemcpyAsync` H2D → `enqueueV3` → D2H；
3. 输出 FP16→FP32 查表转换（输出 `[1,21,6300]`）。

可做的改进（由易到难）：
- **把预处理搬到 GPU**：写一个 CUDA kernel 做 `U8 NHWC BGR → FP16 NCHW`（含 BGR↔RGB、÷255），或把这些操作编进网络（ONNX 前加预处理层，让引擎直接吃 `U8 NHWC`，OpenVINO 后端已经是这样做的）。这一项收益最大，也能消掉第 1 步的 CPU 时间。
- **输出也在 GPU 上做 FP16→FP32**（或让解码器直接吃 FP16），省掉第 3 步和一次大拷贝。
- **统一内存零拷贝**：Orin 是 CPU/GPU 共享物理内存，可用 `cudaHostAlloc(..., cudaHostAllocMapped)` + `cudaHostGetDevicePointer` 让 GPU 直接读写主机缓冲，去掉 H2D/D2H。需验证一致性与实际延迟。
- **CUDA Graph**：把 `memcpy + enqueue + memcpy` 捕获成 graph，减少每帧提交开销（输入输出地址固定，已具备条件）。
- `TensorRtBackend::inferWithOverlap()` 已经在 `enqueue` 后、`cudaStreamSynchronize` 前执行 CPU 回调，侧灯条搜索与姿态等待藏在 GPU 窗口里；预处理搬上 GPU 之后这个窗口会更长，可继续往里塞 CPU 工作。

### 6.3 `camera_read_ms`：Bayer→BGR 转码

[hikrobot.cpp](tools/camera_sdk/hikrobot/hikrobot.cpp) 的 `read()` 在消费端用 `cv::cvtColor` 做去马赛克（1440x1080）。Orin 上：
- 先量它占多少（`camera_read_ms` 里扣掉等帧时间不好分，建议在 `read()` 里临时加计时）。
- 选项 A：用 NPP/CUDA 在 GPU 上做 `Bayer→RGB/BGR`；选项 B：用 OpenCV CUDA 模块（JetPack 自带的 OpenCV 通常带 CUDA，需确认）；选项 C：跟踪态下只对网络 ROI 区域去马赛克（需要改动图像传递方式，涉及面较大）。
- 另一个思路：让相机直接输出更省事的像素格式（如 BGR8/RGB8，视相机型号和 USB 带宽而定），免掉软件转码。要注意 `hikrobot.cpp` 里有一张 Bayer 格式表，**红蓝对调会直接反转敌我过滤**，改动后必须用合成图验证颜色。

### 6.4 相机帧率上限

[hikrobot.cpp:149](tools/camera_sdk/hikrobot/hikrobot.cpp#L149) 写死 `165.0`。如果视觉线程能跑到 165 以上，需要放开此限制（受相机硬件、USB3 带宽和 1 ms 曝光限制）。放开前先确认视觉线程 + 主线程都有余量，否则只是增加丢帧。

### 6.5 其他

- `debug.overlay: false`；`debug.plot` 可保留（UDP 非阻塞发送，拥塞时丢包不等待）。
- 线程亲和/优先级：把相机线程、视觉线程、串口线程分别绑核（`taskset`/`pthread_setaffinity_np`），避免与系统中断争抢；这是经验性优化，**【待实测】**。
- CPU 调度：`jetson_clocks` 已把频率锁高；确认 governor 不是长期 `powersave`。
- `ieskf.iteration_num: 8` 已在 x86 上做过 8/5/4 的精度对比，8 的 NIS 与预测误差最好，且优化后多出的 3 轮只占约 42 µs，**不建议为提帧率降它**；若 ARM 上 `estimate_ms` 确实成为瓶颈再评估。
- 精度：INT8 量化能进一步降 `infer`，但需要校准集和重新做 `track_diag` 精度回归，装甲板角点是亚像素精度敏感的，**不建议在没有回归数据前启用**。

---

## 7. 已有的优化（不要重复做）

| 优化 | 位置 | 说明 |
| --- | --- | --- |
| 有界单槽流水线 + 空闲消费者零往返交接 | [single_frame_pipeline.hpp](include/runtime/single_frame_pipeline.hpp) | 视觉线程最多提前 1 帧 |
| 推理期间并行做姿态等待与侧灯条搜索 | `ArmorDetector::detectFrame` + `inferWithOverlap` | OpenVINO 与 TensorRT 后端均支持 |
| 预处理缓冲复用 / 同尺寸零拷贝 / 直写后端输入 | [image_preprocessor.cpp](src/armor/l1_perception/inference/image_preprocessor.cpp) | 仅填补边区域 |
| YOLOv5 负 logit 快速拒绝 | [armor_decoder.cpp](src/armor/l1_perception/armor/armor_decoder.cpp) | |
| `YawCostCache` 解析重投影 | [pnp_solver.cpp](src/armor/l2_estimation/pnp_solver.cpp) | 数值与慢路一致 |
| `ErrorStateEkf` 热点内分配/求逆消除 | [error_state_ekf.hpp](include/armor/l2_estimation/filter/error_state_ekf.hpp)、[light_measure.hpp](include/armor/l2_estimation/armor/light_measure.hpp) | 17 位精度快照逐字节一致 |
| TensorRT 查表预处理 + 页锁定缓冲 + 异步重叠 | [tensorrt_backend.cpp](src/armor/l1_perception/inference/backends/tensorrt_backend.cpp)、[tensorrt_convert.hpp](include/armor/l1_perception/inference/backends/tensorrt_convert.hpp) | |

评估后**放弃**的方案：OpenVINO 多在途请求/THROUGHPUT 模式（吞吐涨一点，单帧延迟翻倍且让 ROI 滞后一帧）。同理，在 TensorRT 上也不建议用多请求换吞吐，自瞄要的是单帧延迟。

---

## 8. 改动后的回归清单

每次优化后都跑：

```bash
xmake build armor_pipeline_optimization_smoke armor_optimization_smoke heavy_mode_smoke \
            armor_filter_latency_smoke serial_batch_timestamp_smoke
for t in armor_pipeline_optimization_smoke armor_optimization_smoke heavy_mode_smoke \
         armor_filter_latency_smoke serial_batch_timestamp_smoke; do xmake run $t || break; done

xmake run armor_pipeline_replay video/armor/3m_run_mid.avi   # 串行/流水线 hash 必须一致
xmake run track_diag video/armor/3m_high -o /tmp/d1           # 丢跟踪次数应为 0
xmake run track_diag video/armor/3m_run_fast -o /tmp/d2
```

判定准则：
- 纯性能优化（预处理搬 GPU、零拷贝、CUDA Graph 等）应让 **回放 hash 不变**；若 hash 变了，说明数值路径变了，需要用 `track_diag` 的 NIS、预测误差确认精度没退化，而不是只看帧率。
- 更换/重导引擎后，用 `track_diag` 确认 `Tracking` 帧数与丢跟踪次数。

---

## 9. 常见问题

| 现象 | 可能原因 | 处理 |
| --- | --- | --- |
| `TensorRT/CUDA was not found` | 探测路径不对 | `xmake f ... --tensorrt_root=/usr --cuda_root=/usr/local/cuda` |
| `crt/host_defines.h` 找不到 | CUDA 头文件包不全（x86 上遇到过，缺 `cuda-crt`） | JetPack 一般完整；缺则补装对应 CUDA 开发包 |
| 加载引擎失败 / 反序列化失败 | 引擎不是在本机、同一 TensorRt 版本生成的 | 在 Jetson 上重新 `trtexec` |
| `requires linear I/O tensors` | 引擎用了向量化 I/O 格式 | 重新导出，别指定特殊 IO 格式 |
| 链接到 x86 的相机 `.so` / 找不到相机库 | `lib/arm64` 缺文件 | 补齐海康/迈德威视 arm64 SDK，确认 `ldd build/.../auto_aim` |
| 帧率忽高忽低、所有 CPU 阶段同时变慢 | 功耗模式/供电/温度降频 | 第 6.1 节，`tegrastats` 对照 |
| 颜色识别反了（红蓝对调） | 改过 Bayer 转换/像素格式 | 用合成图验证 `hikrobot.cpp` 中的格式映射 |

---

## 10. 建议的推进顺序

1. 按第 3 节编译、生成本机引擎、切配置，跑通第 4 节验证（先保证**能跑且精度不变**）。
2. 6.1 设置功耗模式与时钟，实机跑，记录一份 `runtime performance` 基线。
3. 对照第 5 节找最大一项：多数情况下是 `camera_read_ms`（转码）或 `infer_ms` 里的 CPU 预处理/搬运。
4. 先做 6.2 的预处理上 GPU，再按需要做 6.3，每步都按第 8 节回归。
5. 最后才考虑放开 165 Hz 限制和 INT8。
