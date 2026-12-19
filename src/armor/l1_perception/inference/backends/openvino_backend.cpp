#include "l1_perception/inference/backends/openvino_backend.hpp"

#include "l5_telemetry/logger.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <atomic>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(NEWVISION_HAS_OPENVINO)
#include <openvino/openvino.hpp>
#endif

namespace L2Perception
{

struct OpenVinoBackend::Impl
{
#if defined(NEWVISION_HAS_OPENVINO)
  // SDK 类型被放在 PIMPL 内，公开头文件无需包含 OpenVINO，减少依赖传播。
  ov::Core core;
  // 整条自瞄链路是单帧同步的，所以只创建一个 InferRequest，没有请求池。
  // 输出走零拷贝：InferenceTensor 直接指向这个请求的输出缓冲区，因此在上一帧
  // 结果被释放之前不能开始下一帧推理，否则会就地改写别人正在读的检测结果。
  // busy 就是这道闸——占用中再次推理直接抛，而不是悄悄覆盖。
  struct Request
  {
    explicit Request(ov::CompiledModel model)
      : compiled_model(std::move(model))
      , infer_request(compiled_model.create_infer_request())
    {
      try {
        ov::Tensor tensor = infer_request.get_input_tensor();
        if (tensor && tensor.get_element_type() == ov::element::u8 && tensor.is_continuous()) {
          default_input_tensor = std::move(tensor);
          default_input_data = default_input_tensor.data<std::uint8_t>();
          default_input_size = default_input_tensor.get_size();
          using_default_input = true;
        }
      } catch (...) {
        default_input_data = nullptr;
        default_input_size = 0;
        using_default_input = false;
      }
    }

    ov::CompiledModel compiled_model;  // 必须活得比 infer_request 长。
    ov::InferRequest infer_request;
    ov::Tensor default_input_tensor;
    std::uint8_t* default_input_data{nullptr};
    std::size_t default_input_size{0};
    bool using_default_input{false};
    std::atomic_bool busy{false};
  };

  std::shared_ptr<Request> request;
  std::vector<std::string> output_names;

  // 结果租约。它被塞进 InferenceTensor 的零拷贝视图里，所以只要还有人拿着
  // 结果，请求就活着——Backend 先析构也安全。
  //
  // 反过来说：**不要跨帧保存 InferenceResult**。租约没释放，下一帧 infer()
  // 会抛异常。需要留数据就自己拷一份出来。
  struct ResultLease
  {
    explicit ResultLease(std::shared_ptr<Request> request)
      : request(std::move(request))
      , infer_request(this->request->infer_request)
    {
      if (this->request->busy.exchange(true)) {
        throw std::runtime_error(
          "OpenVINO infer request is still held by a previous InferenceResult; "
          "copy what you need instead of keeping the result across frames");
      }
    }

    ~ResultLease()
    {
      // 先放掉额外的 Tensor 句柄，再解除占用。
      output_tensors.clear();
      request->busy.store(false);
    }

    std::shared_ptr<Request> request;
    ov::InferRequest& infer_request;  // 就是 request->infer_request，省一层解引用。
    std::vector<ov::Tensor> output_tensors;
  };
#endif
};

OpenVinoBackend::OpenVinoBackend()
  : impl_(std::make_shared<Impl>())
{
}

OpenVinoBackend::~OpenVinoBackend() = default;
OpenVinoBackend::OpenVinoBackend(OpenVinoBackend&&) noexcept = default;
OpenVinoBackend& OpenVinoBackend::operator=(OpenVinoBackend&&) noexcept = default;

void OpenVinoBackend::load(const InferenceModelConfig& config)
{
#if defined(NEWVISION_HAS_OPENVINO)
  if (!impl_) {
    // 支持对 move 后的有效对象重新 load()；ready() 会把无 Impl 的对象视为未就绪。
    impl_ = std::make_shared<Impl>();
  }
  ready_ = false;

  if (config.model_path.empty()) {
    throw std::invalid_argument("OpenVinoBackend requires a model_path");
  }
  if (!std::filesystem::exists(config.model_path)) {
    throw std::runtime_error("OpenVINO model file does not exist: " + config.model_path.string());
  }

  // 读入 ONNX 或 OpenVINO IR（XML + 同名 BIN），此时尚未针对设备编译。
  auto model = impl_->core.read_model(config.model_path.string());
  if (model->inputs().size() != 1) {
    throw std::runtime_error("OpenVinoBackend currently supports exactly one model input");
  }
  if (model->input().get_partial_shape().is_dynamic()) {
    throw std::runtime_error(
      "OpenVinoBackend requires a static input model; export a static model before loading it");
  }
  if (!std::isfinite(config.normalization_divisor) || config.normalization_divisor <= 0.0F) {
    throw std::invalid_argument("OpenVinoBackend requires a positive normalization divisor");
  }

  // 先按原始模型契约取 NCHW 尺寸和数据类型。armor.xml 是 FP16，buff.xml 可以是 FP32；
  // 宿主侧不必跟随它们，后续 PrePostProcessor 会统一暴露 U8 NHWC 输入。
  const auto original_input = model->input();
  const ov::element::Type original_input_type = original_input.get_element_type();
  if (original_input_type != ov::element::f16 && original_input_type != ov::element::f32) {
    throw std::runtime_error("OpenVinoBackend only supports FP16 or FP32 image models");
  }

  const ov::Shape original_input_shape = original_input.get_shape();
  if (original_input_shape.size() != 4 || original_input_shape[0] != 1
      || original_input_shape[1] != 3 || original_input_shape[2] == 0
      || original_input_shape[3] == 0) {
    throw std::runtime_error(
      "OpenVinoBackend requires the original model shape [1, 3, H, W]");
  }

  // 输出名必须在 PrePostProcessor 之前取。build() 会为输出插转换节点，新张量
  // 不一定继承原名：OpenVINO 2026.3 会把 ovc 转出来的 output0 改成
  // graph_output_cast_0，2024.6 不会。解码器按名字认输出契约，跟着 Runtime
  // 版本变名字等于换个版本就报"no output named ..."。下游取张量本来就按下标
  // （get_output_tensor(index)），build() 不会重排输出，所以按下标记名是稳的。
  std::vector<std::string> output_names;
  output_names.reserve(model->outputs().size());
  for (std::size_t index = 0; index < model->outputs().size(); ++index) {
    const auto& names = model->output(index).get_tensor().get_names();
    if (names.empty()) {
      // 无名输出交给下面的 compile_model 去报错；这里只保证不在取名时先抛。
      output_names.push_back("output" + std::to_string(index));
      L6Telemetry::logWarn(
        "OpenVinoBackend: output", index, "has no name in the model; using",
        output_names.back());
    } else {
      output_names.push_back(model->output(index).get_any_name());
    }
  }

  // 宿主输入固定为 U8 NHWC BGR。颜色、归一化、布局与 FP16/FP32 转换都编入模型图，
  // 避免 CPU 每帧创建约 4.7 MiB 的 float NCHW 缓冲区。
  ov::preprocess::PrePostProcessor prepost(model);
  auto& input = prepost.input();
  const ov::PartialShape host_input_shape{
    1,
    static_cast<std::int64_t>(original_input_shape[2]),
    static_cast<std::int64_t>(original_input_shape[3]),
    3};
  input.tensor()
    .set_element_type(ov::element::u8)
    .set_shape(host_input_shape)
    .set_layout("NHWC")
    .set_color_format(ov::preprocess::ColorFormat::BGR);
  input.model().set_layout("NCHW");

  auto& preprocessing = input.preprocess();
  preprocessing.convert_element_type(ov::element::f32);
  if (config.model_color_order == ModelColorOrder::Rgb) {
    preprocessing.convert_color(ov::preprocess::ColorFormat::RGB);
  }
  if (config.normalization_divisor != 1.0F) {
    preprocessing.scale(config.normalization_divisor);
  }

  // Decoder 的公共输出固定为 float32，即使其他模型原始输出是 FP16 也不会被误读。
  for (std::size_t index = 0; index < model->outputs().size(); ++index) {
    prepost.output(index).tensor().set_element_type(ov::element::f32);
  }
  model = prepost.build();

  // build() 后的公开输入已经从模型 NCHW 改为宿主 NHWC。
  const auto input_port = model->input();
  if (input_port.get_element_type() != ov::element::u8) {
    throw std::runtime_error("OpenVinoBackend failed to expose a uint8 host input");
  }

  const ov::Shape input_shape = input_port.get_shape();
  if (input_shape.size() != 4 || input_shape[0] != 1 || input_shape[1] == 0
      || input_shape[2] == 0 || input_shape[3] != 3) {
    throw std::runtime_error("OpenVinoBackend failed to expose shape [1, H, W, 3]");
  }

  input_spec_.name = input_port.get_any_name();
  input_spec_.shape.assign(input_shape.begin(), input_shape.end());

  // compile_model 才会选择 CPU/GPU 并生成可执行模型。
  // 编译属性只影响调度，不改变数值结果。
  ov::AnyMap compile_properties;
  if (config.latency_hint) {
    // performance_mode 是设备无关的通用 hint，CPU 和 GPU 插件都接受。
    compile_properties.emplace(
      ov::hint::performance_mode.name(), ov::hint::PerformanceMode::LATENCY);
  }

  // 线程数、大小核调度和超线程只有 CPU 插件认识。GPU 插件收到这些会直接抛异常
  // 而不是忽略，所以必须按设备过滤；device 为 GPU 时它们无意义，静默跳过即可。
  const bool cpu_device = config.device == "CPU" || config.device.starts_with("CPU.");
  if (cpu_device) {
    if (config.inference_num_threads > 0) {
      compile_properties.emplace(
        ov::inference_num_threads.name(), static_cast<int>(config.inference_num_threads));
    }
    // Any 表示不下发这一项，保持插件默认；显式写 ANY_CORE 在只有大核的 CPU 上
    // 同样合法，但没必要多发一个属性。
    switch (config.scheduling_core_type) {
      case SchedulingCoreType::PCoreOnly:
        compile_properties.emplace(
          ov::hint::scheduling_core_type.name(), ov::hint::SchedulingCoreType::PCORE_ONLY);
        break;
      case SchedulingCoreType::ECoreOnly:
        compile_properties.emplace(
          ov::hint::scheduling_core_type.name(), ov::hint::SchedulingCoreType::ECORE_ONLY);
        break;
      case SchedulingCoreType::Any:
        break;
    }
    if (config.enable_hyper_threading) {
      compile_properties.emplace(
        ov::hint::enable_hyper_threading.name(), *config.enable_hyper_threading);
    }
  } else {
    // 核显/异构插件首次编译 OpenCL 内核较慢，启用磁盘缓存缩短后续启动耗时。
    std::error_code ec;
    const auto cache_dir = std::filesystem::temp_directory_path(ec) / "newvision_ov_cache";
    if (!ec) {
      std::filesystem::create_directories(cache_dir, ec);
      if (!ec) {
        compile_properties.emplace(ov::cache_dir.name(), cache_dir.string());
      }
    }
  }

  ov::CompiledModel compiled_model =
    impl_->core.compile_model(model, config.device, compile_properties);
  if (compiled_model.outputs().size() != output_names.size()) {
    throw std::runtime_error("OpenVinoBackend: preprocessing changed the number of outputs");
  }
  auto request = std::make_shared<Impl::Request>(std::move(compiled_model));

  // 所有可能抛错的准备完成后再发布新模型，避免留下半初始化的运行状态。
  impl_->output_names = std::move(output_names);
  impl_->request = std::move(request);

  ready_ = true;
#else
  (void)config;
  throw std::runtime_error(
    "OpenVINO support is not enabled; configure with xmake f --use_openvino=y first");
#endif
}

bool OpenVinoBackend::ready() const noexcept
{
#if defined(NEWVISION_HAS_OPENVINO)
  return ready_ && impl_ != nullptr && impl_->request != nullptr;
#else
  return false;
#endif
}

const InferenceInputSpec& OpenVinoBackend::inputSpec() const
{
  if (!ready()) {
    throw std::logic_error("OpenVinoBackend inputSpec() called before load()");
  }
  return input_spec_;
}

std::span<std::uint8_t> OpenVinoBackend::mutableInputBuffer() noexcept
{
#if defined(NEWVISION_HAS_OPENVINO)
  if (!ready() || impl_->request->busy.load() || impl_->request->default_input_data == nullptr) {
    return {};
  }
  return {impl_->request->default_input_data, impl_->request->default_input_size};
#else
  return {};
#endif
}

InferenceResult OpenVinoBackend::infer(const InferenceInput& input)
{
  return inferWithOverlap(input, {});
}

InferenceResult OpenVinoBackend::inferWithOverlap(
  const InferenceInput& input, const std::function<void()>& on_running)
{
  if (!ready()) {
    throw std::logic_error("OpenVinoBackend infer() called before load()");
  }
  // 提前检查 U8 NHWC shape 和长度，避免把错误大小的 host 内存交给 SDK。
  if (input.shape != input_spec_.shape || !input.isConsistent()) {
    throw std::invalid_argument("OpenVinoBackend received an input tensor with an invalid shape");
  }

#if defined(NEWVISION_HAS_OPENVINO)
  // lease 在 Result 的零拷贝 view 中继续存活，独占本帧请求及其输出缓冲区。
  auto lease = std::make_shared<Impl::ResultLease>(impl_->request);
  const std::span<const std::uint8_t> input_values = input.values();
  const bool matches_default =
    impl_->request->default_input_data != nullptr &&
    input_values.data() == impl_->request->default_input_data &&
    input_values.size() == impl_->request->default_input_size;
  if (matches_default) {
    // 预处理已直接写入默认输入张量：仅当上一帧曾绑定外部缓冲时才重绑一次，
    // 稳态路径彻底跳过每帧 set_input_tensor 的 OpenCL 缓冲重绑定开销。
    if (!impl_->request->using_default_input) {
      lease->infer_request.set_input_tensor(impl_->request->default_input_tensor);
      impl_->request->using_default_input = true;
    }
  } else {
    // OpenVINO Tensor 仅临时借用 input.values()；返回前 input 仍然有效。
    const ov::Shape input_shape(input.shape.begin(), input.shape.end());
    ov::Tensor input_tensor(
      ov::element::u8, input_shape, const_cast<std::uint8_t*>(input_values.data()));
    lease->infer_request.set_input_tensor(input_tensor);
    impl_->request->using_default_input = false;
  }

  if (on_running) {
    // 先把计算推给 GPU/加速器，再在等待窗口内并行执行 CPU 工作。
    // RAII 守卫保证即使回调抛异常也会先等请求结束，避免悬空输入内存。
    lease->infer_request.start_async();
    struct AsyncWaitGuard
    {
      ov::InferRequest& request;
      bool completed{false};
      ~AsyncWaitGuard()
      {
        if (!completed) {
          try {
            request.wait();
          } catch (...) {
          }
        }
      }
    } wait_guard{lease->infer_request};
    on_running();
    lease->infer_request.wait();
    wait_guard.completed = true;
  } else {
    lease->infer_request.infer();
  }

  InferenceResult result;
  result.outputs.reserve(impl_->output_names.size());
  lease->output_tensors.reserve(impl_->output_names.size());
  for (std::size_t index = 0; index < impl_->output_names.size(); ++index) {
    lease->output_tensors.push_back(lease->infer_request.get_output_tensor(index));
    const ov::Tensor& output_tensor = lease->output_tensors.back();
    if (output_tensor.get_element_type() != ov::element::f32) {
      throw std::runtime_error("OpenVinoBackend produced a non-float32 output tensor");
    }
    if (!output_tensor.is_continuous()) {
      throw std::runtime_error("OpenVinoBackend produced a non-contiguous output tensor");
    }

    // 不复制模型输出；InferenceTensor 通过 lease 保持 Tensor 和 InferRequest 的生命周期。
    const float* output_data = output_tensor.data<const float>();
    InferenceTensor output;
    output.name = impl_->output_names[index];
    const ov::Shape output_shape = output_tensor.get_shape();
    output.shape.assign(output_shape.begin(), output_shape.end());
    output.setExternalView(output_data, output_tensor.get_size(), lease);
    result.outputs.push_back(std::move(output));
  }
  return result;
#else
  (void)input;
  (void)on_running;
  throw std::runtime_error("OpenVINO support is not enabled");
#endif
}

}  // namespace L2Perception
