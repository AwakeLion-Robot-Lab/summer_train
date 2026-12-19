#include "l1_perception/armor/armor_decoder.hpp"
#include "l1_perception/armor/armor_detector.hpp"
#include "l1_perception/inference/backends/tensorrt_convert.hpp"
#include "l1_perception/inference/image_preprocessor.hpp"
#include "l1_perception/inference/inference_backend.hpp"
#include "l2_estimation/armor/armor_observation.hpp"
#include "l2_estimation/armor/pnp_solver.hpp"
#include "runtime/pose_detection_schedule.hpp"
#include "runtime/pose_roi.hpp"
#include "runtime/single_frame_pipeline.hpp"

#include <ceres/jet.h>
#include <Eigen/Geometry>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

void expect(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error("FAILED: " + message);
  }
}

void testSingleFramePipelineBoundedAndDirectHandoff() {
  // 1. 慢消费者：严格最多提前生产 1 帧，不丢帧、不乱序。
  {
    std::atomic<int> produced{0};
    std::atomic<int> consumed{0};
    std::atomic<int> max_ahead{0};
    constexpr int kFrames = 12;

    runtime::SingleFramePipeline<int> pipe([&]() -> std::optional<int> {
      const int id = produced.fetch_add(1);
      if (id >= kFrames) {
        return std::nullopt;
      }
      const int ahead = (id + 1) - consumed.load();
      int prev = max_ahead.load();
      while (ahead > prev && !max_ahead.compare_exchange_weak(prev, ahead)) {}
      return id;
    });

    for (int i = 0; i < kFrames; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(4));
      int value = -1;
      const auto status = pipe.readFor(value, std::chrono::seconds(2));
      expect(status == runtime::SingleFramePipeline<int>::ReadStatus::Value,
             "slow consumer expected Value");
      expect(value == i, "slow consumer out-of-order frame");
      consumed.store(i + 1);
    }
    int tail = -1;
    expect(pipe.readFor(tail, std::chrono::seconds(2)) ==
             runtime::SingleFramePipeline<int>::ReadStatus::Closed,
           "slow consumer expected Closed after EOF");
    // 消费者处理 i 时槽内允许存着 i+1，但在消费者取走 i+1 前生产者不得继续启动 i+2。
    expect(max_ahead.load() <= 2,
           "slow consumer exceeded bounded lookahead: " + std::to_string(max_ahead.load()));
  }

  // 2. 等待中的消费者（慢生产者）：零往返直接交接 + 超时后不破坏状态。
  {
    std::atomic<int> idx{0};
    runtime::SingleFramePipeline<int> pipe([&]() -> std::optional<int> {
      const int id = idx.fetch_add(1);
      if (id >= 5) {
        return std::nullopt;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
      return id;
    });

    // 第 0 帧故意先短超时一次，确认 consumer_waiting_ 复位且后续能正常读回第 0 帧。
    int out = -1;
    const auto first = pipe.readFor(out, std::chrono::milliseconds(2));
    int expected = 0;
    if (first == runtime::SingleFramePipeline<int>::ReadStatus::Value) {
      expect(out == 0, "unexpected first value");
      expected = 1;
    } else {
      expect(first == runtime::SingleFramePipeline<int>::ReadStatus::Timeout,
             "expected Timeout on slow producer");
    }
    while (expected < 5) {
      const auto status = pipe.readFor(out, std::chrono::seconds(2));
      expect(status == runtime::SingleFramePipeline<int>::ReadStatus::Value,
             "waiting consumer expected Value");
      expect(out == expected, "waiting consumer sequence mismatch");
      ++expected;
    }
    expect(pipe.readFor(out, std::chrono::seconds(2)) ==
             runtime::SingleFramePipeline<int>::ReadStatus::Closed,
           "waiting consumer expected Closed");
  }

  // 3. 生产者异常向消费者传播。
  {
    runtime::SingleFramePipeline<int> pipe([]() -> std::optional<int> {
      throw std::runtime_error("boom");
    });
    int out = 0;
    bool caught = false;
    try {
      (void)pipe.readFor(out, std::chrono::seconds(2));
    } catch (const std::runtime_error& err) {
      caught = std::string(err.what()) == "boom";
    }
    expect(caught, "producer exception did not propagate");
  }

  // 4. 满槽或阻塞中调用 stop() 能干净退出不死锁。
  {
    runtime::SingleFramePipeline<int> pipe([]() -> std::optional<int> {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      return 42;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    pipe.stop();
  }
}

void testImagePreprocessorDirectTargetAndReuse() {
  L2Perception::InferenceInputSpec spec;
  spec.name = "images";
  spec.shape = {1, 64, 64, 3};

  cv::Mat wide(32, 96, CV_8UC3);
  cv::randu(wide, 10, 240);
  cv::Mat tall(96, 32, CV_8UC3);
  cv::randu(tall, 10, 240);
  cv::Mat exact(64, 64, CV_8UC3);
  cv::randu(exact, 10, 240);

  // 1. 直写 direct_target 应与新建 run() 逐字节一致，且切换纵横比时四边干净不残留旧图。
  std::vector<std::uint8_t> direct_buf(64 * 64 * 3, 0xEE);
  L2Perception::PreprocessedImage reused;
  for (const cv::Mat* img : {&wide, &tall, &exact, &wide}) {
    const auto ref = L2Perception::ImagePreprocessor::run(*img, spec);
    L2Perception::ImagePreprocessor::runInto(*img, spec, reused, {}, direct_buf);
    expect(reused.input.values().data() == direct_buf.data(),
           "runInto with direct_target did not bind direct_buf");
    expect(reused.input.values().size() == ref.input.values().size(),
           "direct_target size mismatch");
    expect(std::memcmp(reused.input.values().data(), ref.input.values().data(),
                       ref.input.values().size()) == 0,
           "direct_target pixel content mismatch vs run()");
  }

  // 2. 不传 direct_target 时，同尺寸连续带所有权 Mat 应零拷贝借用原像素指针。
  L2Perception::ImagePreprocessor::runInto(exact, spec, reused);
  expect(reused.input.values().data() == exact.data,
         "same-size continuous Mat should zero-copy borrow exact.data");

  // 3. 裸指针外部 Mat（image.u == nullptr）不能借用，必须拷贝到自有存储。
  std::vector<std::uint8_t> raw(64 * 64 * 3, 77);
  cv::Mat raw_mat(64, 64, CV_8UC3, raw.data());
  L2Perception::ImagePreprocessor::runInto(raw_mat, spec, reused);
  expect(reused.input.values().data() != raw.data(),
         "raw-pointer Mat must not be zero-copy borrowed");
}

class MockOverlapBackend final : public L2Perception::IInferenceBackend {
public:
  MockOverlapBackend() {
    spec_.name = "images";
    spec_.shape = {1, 64, 64, 3};
    direct_input_.assign(64 * 64 * 3, 0);
  }

  void load(const L2Perception::InferenceModelConfig&) override {}
  bool ready() const noexcept override { return true; }
  const L2Perception::InferenceInputSpec& inputSpec() const override { return spec_; }

  std::span<std::uint8_t> mutableInputBuffer() noexcept override {
    return direct_input_;
  }

  L2Perception::InferenceResult infer(const L2Perception::InferenceInput& input) override {
    return inferWithOverlap(input, {});
  }

  L2Perception::InferenceResult inferWithOverlap(
    const L2Perception::InferenceInput& input,
    const std::function<void()>& on_running) override {
    ++infer_calls;
    if (input.values().data() == direct_input_.data()) {
      ++direct_buffer_hits;
    }
    if (on_running) {
      ++overlap_callback_calls;
      on_running();
    }
    if (fail_next) {
      fail_next = false;
      throw std::runtime_error("simulated inference failure");
    }

    // 返回 yolov8_21 契约 [1, 21, 32]，第 0 个候选给出一个高置信蓝方 3 号装甲板。
    constexpr std::size_t kFields = 21;
    constexpr std::size_t kCandidates = 32;
    std::vector<float> data(kFields * kCandidates, 0.0F);
    if (emit_armor) {
      const auto setField = [&](std::size_t field, float value) {
        data[field * kCandidates + 0] = value;
      };
      setField(0, 1.0F);   // blue
      setField(4 + 3, 0.95F);  // class 3
      // 四角点在 64x64 模型空间（原图 256x256 缩放 0.25 -> 对应原图 x=40..80, y=100..140）
      setField(13, 10.0F); setField(14, 25.0F);
      setField(15, 10.0F); setField(16, 35.0F);
      setField(17, 20.0F); setField(18, 35.0F);
      setField(19, 20.0F); setField(20, 25.0F);
    }

    L2Perception::InferenceTensor tensor;
    tensor.name = "output0";
    tensor.shape = {1, kFields, kCandidates};
    tensor.setOwnedData(std::move(data));
    L2Perception::InferenceResult result;
    result.outputs.push_back(std::move(tensor));
    return result;
  }

  bool emit_armor{true};
  bool fail_next{false};
  int infer_calls{0};
  int direct_buffer_hits{0};
  int overlap_callback_calls{0};

private:
  L2Perception::InferenceInputSpec spec_;
  std::vector<std::uint8_t> direct_input_;
};

void testDetectorDirectBufferOverlapAndSideLights() {
  auto backend_ptr = std::make_unique<MockOverlapBackend>();
  MockOverlapBackend* backend = backend_ptr.get();

  L2Perception::ArmorDetectorConfig cfg;
  cfg.decoder = L2Perception::yolov8Preset();
  L2Perception::ArmorDetector detector(std::move(backend_ptr), cfg);

  // 合成 256x256 黑图，在右侧 (x=180, y=100..140) 画一根带蓝边和白核的侧边灯条，
  // 并在装甲板内部 (x=40, y=100..140) 画一根属于已检出板的灯条（应被去重剔除）。
  cv::Mat image(256, 256, CV_8UC3, cv::Scalar(0, 0, 0));
  for (int y = 100; y <= 140; ++y) {
    for (int cx : {40, 180}) {
      image.at<cv::Vec3b>(y, cx - 2) = {200, 30, 10};
      image.at<cv::Vec3b>(y, cx - 1) = {255, 120, 20};
      image.at<cv::Vec3b>(y, cx)     = {255, 255, 255};
      image.at<cv::Vec3b>(y, cx + 1) = {255, 120, 20};
      image.at<cv::Vec3b>(y, cx + 2) = {200, 30, 10};
    }
  }
  const std::vector<L2Perception::LightHint> hints{
    {cv::Point2f(40.0F, 100.0F), cv::Point2f(40.0F, 140.0F)},
    {cv::Point2f(180.0F, 100.0F), cv::Point2f(180.0F, 140.0F)},
  };

  // 1. 常规 detectFrame 带 hints：直写默认输入缓冲 + GPU 异步重叠搜索侧灯条 + 外部回调。
  bool external_cb_ran = false;
  const int calls_before = backend->infer_calls;
  const auto frame_inline = detector.detectFrame(
    image, std::nullopt, L2Perception::ArmorColor::Blue, hints,
    [&] { external_cb_ran = true; });
  expect(frame_inline.inference_valid, "frame_inline should be inference_valid");
  expect(external_cb_ran, "on_gpu_running callback did not execute");
  expect(backend->infer_calls == calls_before + 1, "expected 1 infer call");
  expect(backend->direct_buffer_hits == 1, "expected direct_target buffer hit");
  expect(backend->overlap_callback_calls == 1, "expected inferWithOverlap callback");
  expect(frame_inline.armors.size() == 1, "expected 1 decoded armor");
  expect(frame_inline.lights.size() == 1,
         "expected 1 deduplicated side light, got " + std::to_string(frame_inline.lights.size()));
  expect(std::abs(frame_inline.lights[0].center.x - 180.0F) < 2.0F,
         "deduplicated side light should be the x=180 light");

  // 2. 拆分路径 searchSideLightCandidates + applySideLightCandidates 与 completeSideLights 严格等价。
  auto frame_split = detector.detectFrame(image, std::nullopt, L2Perception::ArmorColor::Blue);
  expect(frame_split.lights.empty(), "no hints should yield no side lights");
  auto candidates = detector.searchSideLightCandidates(image, hints, L2Perception::ArmorColor::Blue);
  detector.applySideLightCandidates(frame_split, std::move(candidates));
  expect(frame_split.lights.size() == frame_inline.lights.size(),
         "applySideLightCandidates light count mismatch");
  expect(cv::norm(frame_split.lights[0].top - frame_inline.lights[0].top) < 1e-4F &&
         cv::norm(frame_split.lights[0].bottom - frame_inline.lights[0].bottom) < 1e-4F,
         "applySideLightCandidates endpoints mismatch");

  auto frame_complete = detector.detectFrame(image, std::nullopt, L2Perception::ArmorColor::Blue);
  detector.completeSideLights(image, frame_complete, hints, L2Perception::ArmorColor::Blue);
  expect(frame_complete.lights.size() == frame_inline.lights.size(),
         "completeSideLights light count mismatch");
  expect(cv::norm(frame_complete.lights[0].top - frame_inline.lights[0].top) < 1e-4F &&
         cv::norm(frame_complete.lights[0].bottom - frame_inline.lights[0].bottom) < 1e-4F,
         "completeSideLights endpoints mismatch");

  // 3. 推理失败帧（inference_valid == false）不得补填侧边灯条。
  backend->fail_next = true;
  auto failed_frame = detector.detectFrame(image, std::nullopt, L2Perception::ArmorColor::Blue);
  expect(!failed_frame.inference_valid, "failed frame must have inference_valid == false");
  detector.completeSideLights(image, failed_frame, hints, L2Perception::ArmorColor::Blue);
  expect(failed_frame.lights.empty(), "completeSideLights must skip failed frames");
  detector.applySideLightCandidates(
    failed_frame, detector.searchSideLightCandidates(image, hints, L2Perception::ArmorColor::Blue));
  expect(failed_frame.lights.empty(), "applySideLightCandidates must skip failed frames");
}

void testYolov5DecoderFastRejectBoundary() {
  L2Perception::ArmorDecoderConfig cfg = L2Perception::yolov5Preset();
  cfg.confidence_threshold = 0.5F;
  cfg.nms_score_threshold = 0.49F;
  cfg.minimum_confidence = 0.49F;

  L2Perception::ArmorDecoder decoder(cfg);
  L2Perception::InferenceTensor tensor;
  tensor.name = cfg.contract.output_name;
  tensor.shape = {1, 2, 22};
  std::vector<float> values(2 * 22, 0.0F);
  // 候选 0：logit = 0.0 -> sigmoid(0) == 0.5，在 threshold == 0.5 时必须保留。
  values[0 * 22 + 0] = 10.0F; values[0 * 22 + 1] = 10.0F;
  values[0 * 22 + 2] = 10.0F; values[0 * 22 + 3] = 30.0F;
  values[0 * 22 + 4] = 30.0F; values[0 * 22 + 5] = 30.0F;
  values[0 * 22 + 6] = 30.0F; values[0 * 22 + 7] = 10.0F;
  values[0 * 22 + 8] = 0.0F;
  values[0 * 22 + 9] = 2.0F;
  values[0 * 22 + 13] = 2.0F;
  // 候选 1：logit = -2.0 -> sigmoid(-2) < 0.5，必须拒绝。
  values[1 * 22 + 0] = 40.0F; values[1 * 22 + 1] = 40.0F;
  values[1 * 22 + 2] = 40.0F; values[1 * 22 + 3] = 55.0F;
  values[1 * 22 + 4] = 55.0F; values[1 * 22 + 5] = 55.0F;
  values[1 * 22 + 6] = 55.0F; values[1 * 22 + 7] = 40.0F;
  values[1 * 22 + 8] = -2.0F;
  values[1 * 22 + 9] = 2.0F;
  values[1 * 22 + 13] = 2.0F;
  tensor.setOwnedData(std::move(values));

  L2Perception::InferenceResult result;
  result.outputs.push_back(std::move(tensor));
  L2Perception::ImageTransform tf;
  tf.source_size = {64, 64};
  tf.model_size = {64, 64};
  tf.source_to_model_scale = 1.0;

  const auto dets_eq = decoder.decode(result, tf);
  expect(dets_eq.size() == 1,
         "logit==0 with threshold==0.5 must survive, got " + std::to_string(dets_eq.size()));

  cfg.confidence_threshold = 0.7F;
  cfg.nms_score_threshold = 0.7F;
  cfg.minimum_confidence = 0.69F;
  L2Perception::ArmorDecoder strict_decoder(cfg);
  const auto dets_gt = strict_decoder.decode(result, tf);
  expect(dets_gt.empty(), "logit<=0 with threshold>0.5 must be rejected");
}

void testPnpYawCostCacheExactParity() {
  L1Sensor::CameraCalibration cal_fast;
  cal_fast.image_size = {1280, 1024};
  cal_fast.camera_matrix = (cv::Mat_<double>(3, 3) << 920.0, 0.0, 640.0, 0.0, 925.0, 512.0, 0.0, 0.0, 1.0);
  cal_fast.distortion_coefficients = (cv::Mat_<double>(1, 5) << -0.11, 0.04, 0.001, -0.002, 0.005);
  cal_fast.T_barrel_camera = Eigen::Isometry3d::Identity();
  cal_fast.T_barrel_camera->linear() << 0, 0, 1, -1, 0, 0, 0, -1, 0;
  cal_fast.T_barrel_camera->translation() = Eigen::Vector3d(0.08, 0.01, 0.04);

  // 8 系数畸变（尾部补 0）强制走原始 cv::projectPoints 慢路，与 5 系数快路数值等价。
  L1Sensor::CameraCalibration cal_slow = cal_fast;
  cal_slow.distortion_coefficients =
    (cv::Mat_<double>(1, 8) << -0.11, 0.04, 0.001, -0.002, 0.005, 0.0, 0.0, 0.0);

  L3Estimation::ArmorConfig armor_cfg;
  L3Estimation::PnpSolver fast_solver(cal_fast, armor_cfg);
  L3Estimation::PnpSolver slow_solver(cal_slow, armor_cfg);

  const Eigen::Quaterniond q_wb(
    Eigen::AngleAxisd(0.35, Eigen::Vector3d::UnitZ()) *
    Eigen::AngleAxisd(-0.12, Eigen::Vector3d::UnitY()));
  fast_solver.set_R_world_barrel(q_wb);
  slow_solver.set_R_world_barrel(q_wb);

  for (const auto name : {L3Estimation::ArmorName::Infantry3, L3Estimation::ArmorName::Outpost}) {
    const Eigen::Vector3d world_pos(3.2, 0.45, 0.25);
    const double true_yaw = 0.62;
    const auto type = L3Estimation::armorTypeOf(name).value_or(L3Estimation::ArmorType::Small);
    const auto pts = slow_solver.reproject_armor(world_pos, true_yaw, type, name);
    expect(pts.size() == 4, "synthetic armor projection failed");

    L3Estimation::Armor a_fast;
    a_fast.class_id = (name == L3Estimation::ArmorName::Outpost) ? 6 : 3;
    a_fast.name = name;
    a_fast.type = type;
    a_fast.color = L2Perception::ArmorColor::Blue;
    for (int i = 0; i < 4; ++i) a_fast.points[i] = pts[i];
    a_fast.center = 0.25F * (pts[0] + pts[1] + pts[2] + pts[3]);
    L3Estimation::Armor a_slow = a_fast;

    fast_solver.single_pnp(a_fast);
    slow_solver.single_pnp(a_slow);
    expect(a_fast.xyz_in_world.allFinite() && a_slow.xyz_in_world.allFinite(),
           "single_pnp failed to solve synthetic armor");
    expect(std::abs(a_fast.ypr_in_world[0] - a_slow.ypr_in_world[0]) < 1e-9,
           "optimize_yaw fast/slow mismatch");

    const auto d_fast = fast_solver.lights_depth_diff(a_fast);
    const auto d_slow = slow_solver.lights_depth_diff(a_slow);
    expect(d_fast.has_value() && d_slow.has_value(), "lights_depth_diff missing");
    expect(std::abs(*d_fast - *d_slow) < 1e-6,
           "lights_depth_diff fast/slow mismatch: " +
             std::to_string(std::abs(*d_fast - *d_slow)));
  }
}

void testLightMeasureCacheParityDoubleAndJet() {
  using namespace L3Estimation;
  namespace VM = VehicleModel;
  ObsContext ctx;
  ctx.name = ArmorName::Infantry3;
  ctx.camera_matrix = (cv::Mat_<double>(3, 3) << 910.0, 0.0, 640.0, 0.0, 915.0, 480.0, 0.0, 0.0, 1.0);
  ctx.distortion_coefficients = (cv::Mat_<double>(1, 5) << -0.10, 0.03, 0.001, -0.002, 0.004);
  ctx.camera_in_world.linear() << 0, 0, 1, -1, 0, 0, 0, -1, 0;
  ctx.camera_in_world.translation() = Eigen::Vector3d(0.05, -0.02, 0.03);

  VehicleFilter::MatrixX1 x = VehicleFilter::MatrixX1::Zero();
  x[VM::idx::CX] = 3.5;
  x[VM::idx::CY] = -0.3;
  x[VM::idx::CZ] = 0.2;
  x[VM::idx::ROT_Z] = 0.4;
  x[VM::idx::LOG_R1] = std::log(0.25);
  x[VM::idx::LOG_R2] = std::log(0.27);

  const LightMeasure measure{ctx.light(1, true)};
  const auto cached_pts = measure.projectPointsOf<double>(x.data());

  const auto pose_world = VM::armorPose<double>(x.data(), 1, ctx.armor_num, ctx.name);
  const auto pose_cam = ctx.camera_in_world.inverse() * pose_world;
  std::vector<Eigen::Vector2d> ref_pts;
  L6Telemetry::projectPoints<double>(
    lightPoints3D(ctx.name, true, ctx.armor), pose_cam,
    ctx.camera_matrix, ctx.distortion_coefficients, ref_pts);
  for (std::size_t i = 0; i < 2; ++i) {
    expect((cached_pts[i] - ref_pts[i]).norm() < 1e-12,
           "LightMeasure cached double projection mismatch");
  }

  // Jet 路径同样校验导数一致性。
  using Jet = ceres::Jet<double, VM::kStateSize>;
  Eigen::Matrix<Jet, VM::kStateSize, 1> x_jet;
  for (int i = 0; i < VM::kStateSize; ++i) x_jet[i] = Jet(x[i], i);
  const auto cached_jet = measure.projectPointsOf<Jet>(x_jet.data());
  expect(std::abs(cached_jet[0].x().a - ref_pts[0].x()) < 1e-12 &&
         std::abs(cached_jet[0].y().a - ref_pts[0].y()) < 1e-12,
         "LightMeasure cached Jet value mismatch");
  expect(cached_jet[0].x().v.allFinite() && cached_jet[1].y().v.allFinite(),
         "LightMeasure cached Jet derivatives non-finite");
}

void testPoseOverlapScheduleAndCooldown() {
  std::vector<int> order;
  (void)runtime::detectWithPose(
    true, [&] { order.push_back(1); }, [&] { order.push_back(2); return 0; });
  expect(order == std::vector<int>({1, 2}), "needs_pose_for_roi=true must resolve pose first");

  order.clear();
  (void)runtime::detectWithPose(
    false, [&] { order.push_back(1); }, [&] { order.push_back(2); return 0; });
  expect(order == std::vector<int>({2, 1}), "needs_pose_for_roi=false must detect first");

  runtime::PoseOverlapState state;
  expect(state.beginFrame(), "initial attempt should be allowed");
  state.finishAttempt(true);
  expect(state.beginFrame(), "single failure should not cool down");
  state.finishAttempt(true);
  for (int i = 0; i < 30; ++i) {
    expect(!state.beginFrame(), "cooldown must suppress overlap for 30 frames");
  }
  expect(state.beginFrame(), "overlap must resume after cooldown");

  const cv::Rect base(100, 100, 200, 200);
  const cv::Rect padded = runtime::paddedPoseRoi(base, cv::Size(1280, 1024));
  expect(runtime::coversPoseRoi(padded, base), "paddedPoseRoi must cover base ROI");
}

void testTensorRtLutConversionParity() {
  using namespace L2Perception::detail;

  // 1. 全部 65536 个 FP16 码值（含次正规、±0、±inf、NaN）查表与标量转换逐位一致。
  std::vector<std::uint16_t> all_halfs(65536);
  for (std::size_t i = 0; i < 65536; ++i) {
    all_halfs[i] = static_cast<std::uint16_t>(i);
  }
  std::vector<float> lut_floats(65536);
  convertHalfBufferToFloat(all_halfs.data(), lut_floats.data(), all_halfs.size());
  for (std::size_t i = 0; i < 65536; ++i) {
    const float ref = halfToFloat(all_halfs[i]);
    if (std::isnan(ref)) {
      expect(std::isnan(lut_floats[i]), "halfToFloat LUT NaN mismatch");
    } else {
      expect(std::bit_cast<std::uint32_t>(lut_floats[i]) == std::bit_cast<std::uint32_t>(ref),
             "halfToFloat LUT bit mismatch at " + std::to_string(i));
    }
  }

  // 2. 640x640x3 U8 NHWC -> FP16 / FP32 NCHW（RGB 与 BGR 两种顺序）与原公式逐位一致。
  constexpr std::size_t kH = 640;
  constexpr std::size_t kW = 640;
  constexpr std::size_t kPlane = kH * kW;
  std::vector<std::uint8_t> src(kPlane * 3);
  for (std::size_t i = 0; i < src.size(); ++i) {
    src[i] = static_cast<std::uint8_t>((i * 73U + 19U) & 0xffU);
  }

  const auto f32_lut = makeU8ToFloatLut(255.0F);
  const auto f16_lut = makeU8ToHalfLut(255.0F);
  std::vector<float> out_f32(kPlane * 3);
  std::vector<std::uint16_t> out_f16(kPlane * 3);

  for (const bool swap_rb : {true, false}) {
    convertU8NhwcToPlanar(src.data(), kPlane, swap_rb, f32_lut, out_f32.data());
    convertU8NhwcToPlanar(src.data(), kPlane, swap_rb, f16_lut, out_f16.data());
    for (std::size_t p = 0; p < kPlane; p += 137) {
      for (std::size_t c = 0; c < 3; ++c) {
        const std::size_t sc = swap_rb ? (2U - c) : c;
        const float ref_f = static_cast<float>(src[p * 3U + sc]) / 255.0F;
        const std::uint16_t ref_h = floatToHalf(ref_f);
        expect(std::bit_cast<std::uint32_t>(out_f32[c * kPlane + p]) ==
                 std::bit_cast<std::uint32_t>(ref_f),
               "TensorRT f32 planar LUT mismatch");
        expect(out_f16[c * kPlane + p] == ref_h,
               "TensorRT f16 planar LUT mismatch");
      }
    }
  }

  // 3. 简易耗时观测（640x640x3 U8 -> FP16 NCHW）。
  const auto t0 = Clock::now();
  for (int rep = 0; rep < 20; ++rep) {
    convertU8NhwcToPlanar(src.data(), kPlane, true, f16_lut, out_f16.data());
  }
  const double ms =
    std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / 20.0;
  std::cout << "  (640x640x3 U8->FP16 NCHW LUT mean=" << ms << " ms)\n";
}

}  // namespace

int main() {
  try {
    testSingleFramePipelineBoundedAndDirectHandoff();
    std::cout << "[PASS] SingleFramePipeline bounded lookahead & direct handoff\n";
    testImagePreprocessorDirectTargetAndReuse();
    std::cout << "[PASS] ImagePreprocessor direct_target & zero-copy reuse\n";
    testDetectorDirectBufferOverlapAndSideLights();
    std::cout << "[PASS] ArmorDetector direct input buffer, GPU overlap & side lights\n";
    testYolov5DecoderFastRejectBoundary();
    std::cout << "[PASS] ArmorDecoder YOLOv5 logit fast-reject boundary\n";
    testPnpYawCostCacheExactParity();
    std::cout << "[PASS] PnpSolver YawCostCache fast/slow exact parity\n";
    testLightMeasureCacheParityDoubleAndJet();
    std::cout << "[PASS] LightMeasure precomputed cache parity (double + Jet)\n";
    testPoseOverlapScheduleAndCooldown();
    std::cout << "[PASS] PoseOverlapState cooldown & detectWithPose ordering\n";
    testTensorRtLutConversionParity();
    std::cout << "[PASS] TensorRT U8->FP16/FP32 planar & FP16->FP32 LUT parity\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
