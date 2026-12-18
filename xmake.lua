set_project("newvision")
set_version("0.1.0")
set_xmakever("2.9.8")
set_languages("c++20")
set_toolchains("gcc-13")

add_rules("mode.debug", "mode.release")

if is_plat("windows") then
    add_cxxflags("/utf-8")
end

-- 相机标定工具（从 5cea87a 的文件树中独立引入）。这些源文件使用从项目
-- 根目录开始的 include 路径，因此为每个工具显式加入当前目录。
target("camera_capture")
    set_kind("binary")
    set_default(false)
    set_rundir("$(projectdir)")
    add_files("tools/camera_calibration/camera_capture.cpp")
    add_files("tools/camera_calibration/timed_image_saver.cpp")
    add_includedirs(".")
    add_deps("newvision")

target("camera_calibrator")
    set_kind("binary")
    set_default(false)
    set_rundir("$(projectdir)")
    add_files("tools/camera_calibration/camera_calibrator.cpp")
    add_files("tools/camera_calibration/high_precision_calibrator.cpp")
    add_includedirs(".")
    add_deps("newvision")

target("camera_calibrator_smoke")
    set_kind("binary")
    set_default(false)
    set_rundir("$(projectdir)")
    add_files("tools/camera_calibration/camera_calibrator_smoke.cpp")
    add_files("tools/camera_calibration/high_precision_calibrator.cpp")
    add_includedirs(".")
    add_deps("newvision")

target("timed_image_saver_smoke")
    set_kind("binary")
    set_default(false)
    set_rundir("$(projectdir)")
    add_files("tools/camera_calibration/timed_image_saver_smoke.cpp")
    add_files("tools/camera_calibration/timed_image_saver.cpp")
    add_includedirs(".")
    add_deps("newvision")

option("use_xrepo_deps")
    set_default(false)
    set_showmenu(true)
    set_description("Use xmake-repo packages for OpenCV and yaml-cpp")
option_end()

option("use_system_deps")
    set_default(true)
    set_showmenu(true)
    set_description("Use system OpenCV and yaml-cpp development packages")
option_end()

option("use_openvino")
    set_default(false)
    set_showmenu(true)
    set_description("Enable the optional OpenVINO inference backend")
option_end()

option("use_tensorrt")
    set_default(false)
    set_showmenu(true)
    set_description("Enable the optional TensorRT/CUDA inference backend")
option_end()

option("tensorrt_root")
    set_default("")
    set_showmenu(true)
    set_description("TensorRT SDK prefix (used only when use_tensorrt=y)")
option_end()

option("cuda_root")
    set_default("")
    set_showmenu(true)
    set_description("CUDA SDK prefix (used only when use_tensorrt=y)")
option_end()

target("rune_detect")
    set_kind("binary")
    set_default(false)
    set_rundir("$(projectdir)")
    add_files("src/rune/f6_telemetry/rune_obeservation/rune_detect.cpp")
    add_deps("newvision")
target_end()

if has_config("use_xrepo_deps") then
    add_requires("opencv", {optional = true})
    add_requires("yaml-cpp", {optional = true})
end

target("newvision")
    set_kind("static")
    add_files("src/**/*.cpp")
    remove_files("src/rune/f6_telemetry/rune_obeservation/rune_detect.cpp")
    remove_files("src/runtime/auto_aim_runtime.cpp")
    add_files("include/armor/l3_planning/planner_config.cpp")
    add_files("tools/tiny_MPC/*.cpp")
    add_files("tools/geometry/*.cpp")
    add_headerfiles("tools/geometry/*.hpp")
    add_files("tools/plotjuggler_recorder/*.cpp")
    add_headerfiles("tools/plotjuggler_recorder/*.hpp")
    add_includedirs("tools", {public = true})
    add_files("tools/camera_sdk/hikrobot/hikrobot.cpp")
    add_files("tools/camera_sdk/mindvision/mindvision.cpp")
    add_files("tools/serial/src/serial.cc")
    add_files("tools/serial/src/impl/unix.cc")
    add_headerfiles("include/**/*.hpp")
    add_headerfiles("tools/serial/include/**/*.h")
    add_includedirs("include", "include/armor", {public = true})
    add_includedirs("/usr/include/eigen3", {public = true})
    add_includedirs("tools/serial/include", {public = true})
    add_includedirs("tools/config_set/include", {public = true})
    add_includedirs("tools/LatestBuffer/include", {public = true})
    add_includedirs("tools/camera_sdk", {public = true})
    add_includedirs("tools/camera_sdk/hikrobot", {public = true})
    add_includedirs("tools/camera_sdk/hikrobot/include", {public = true})
    add_includedirs("tools/camera_sdk/mindvision", {public = true})
    add_includedirs("tools/camera_sdk/mindvision/include", {public = true})
    add_includedirs("tools/logger/include", {public = true})
    add_includedirs("tools/logger/include/3rdparty", {public = true})
    add_linkdirs("tools/camera_sdk/hikrobot/lib/amd64", "tools/camera_sdk/mindvision/lib/amd64", {public = true})
    add_rpathdirs("$(projectdir)/tools/camera_sdk/hikrobot/lib/amd64", "$(projectdir)/tools/camera_sdk/mindvision/lib/amd64", {public = true})
    add_links("MvCameraControl", "MVSDK", "usb-1.0", {public = true})
    add_syslinks("pthread", "rt", {public = true})
    if is_plat("linux") then
        add_syslinks("X11", {public = true})
    end
    if has_config("use_xrepo_deps") then
        add_packages("opencv", "yaml-cpp", {public = true})
    elseif has_config("use_system_deps") then
        add_includedirs("/usr/include/opencv4", {public = true})
        add_links("opencv_core", "opencv_imgproc", "opencv_imgcodecs", "opencv_videoio", "opencv_video", "opencv_calib3d", "opencv_dnn", "opencv_highgui", "yaml-cpp", {public = true})
    end
    -- OpenVINO 与 TensorRT 共用一个 on_load；xmake 对同一 target 的多个 on_load
    -- 使用覆盖语义，拆开写会让其中一个后端静默失效。
    on_load(function (target)
        if has_config("use_openvino") then
            -- SP-Vision 固定使用 /opt/intel/openvino_2024.6.0。模型推理的最后几个
            -- ulp 会随 Runtime 版本变化，而 SP 的 1 度离散 yaw 搜索会放大这种差异，
            -- 所以本机存在同一 SDK 时优先与 SP 链接同一版本；其他机器再回退 pkg-config。
            local sp_openvino_runtime = "/opt/intel/openvino_2024.6.0/runtime"
            local sp_openvino_include = path.join(sp_openvino_runtime, "include")
            local sp_openvino_lib = path.join(sp_openvino_runtime, "lib", "intel64")
            if os.isdir(sp_openvino_include) and os.isfile(path.join(sp_openvino_lib, "libopenvino.so")) then
                target:add("includedirs", sp_openvino_include)
                target:add("linkdirs", sp_openvino_lib, {public = true})
                target:add("rpathdirs", sp_openvino_lib, {public = true})
            else
                import("lib.detect.find_package")
                local openvino = find_package("pkgconfig::openvino", {version = true})
                assert(openvino,
                    "OpenVINO was not found; install 2024.6 like SP or expose it through pkg-config")
                target:add("includedirs", openvino.includedirs)
                if openvino.defines then
                    target:add("defines", openvino.defines)
                end
                target:add("linkdirs", openvino.linkdirs, {public = true})
                target:add("rpathdirs", openvino.linkdirs, {public = true})
            end
            target:add("defines", "NEWVISION_HAS_OPENVINO=1")
            target:add("links", "openvino", {public = true})
        end

        if has_config("use_tensorrt") then
            local function append_unique(values, value)
                if value == nil or value == "" then
                    return
                end
                for _, existing in ipairs(values) do
                    if existing == value then
                        return
                    end
                end
                table.insert(values, value)
            end

            local tensorrt_roots = {}
            append_unique(tensorrt_roots, get_config("tensorrt_root"))
            append_unique(tensorrt_roots, os.getenv("TENSORRT_ROOT"))
            append_unique(tensorrt_roots, "/usr/local/TensorRT")
            append_unique(tensorrt_roots, "/usr/local")
            append_unique(tensorrt_roots, "/usr")

            local cuda_roots = {}
            append_unique(cuda_roots, get_config("cuda_root"))
            append_unique(cuda_roots, os.getenv("CUDA_HOME"))
            append_unique(cuda_roots, os.getenv("CUDA_PATH"))
            append_unique(cuda_roots, "/usr/local/cuda")
            append_unique(cuda_roots, "/usr")

            local function find_header(roots, names)
                for _, root in ipairs(roots) do
                    for _, name in ipairs(names) do
                        local candidate = path.join(root, name)
                        if os.isfile(candidate) then
                            return path.directory(candidate)
                        end
                    end
                end
                return nil
            end

            local function find_library_dir(roots, required_names)
                for _, root in ipairs(roots) do
                    for _, relative in ipairs({"lib", "lib64", "lib/x86_64-linux-gnu", "lib/aarch64-linux-gnu"}) do
                        local directory = path.join(root, relative)
                        local found = true
                        for _, name in ipairs(required_names) do
                            if not os.isfile(path.join(directory, "lib" .. name .. ".so")) and
                               not os.isfile(path.join(directory, "lib" .. name .. ".a")) then
                                found = false
                                break
                            end
                        end
                        if found then
                            return directory
                        end
                    end
                end
                return nil
            end

            local tensorrt_include = find_header(tensorrt_roots, {
                "include/NvInfer.h",
                "include/x86_64-linux-gnu/NvInfer.h",
                "include/aarch64-linux-gnu/NvInfer.h",
                "NvInfer.h"
            })
            local cuda_include = find_header(cuda_roots, {
                "include/cuda_runtime_api.h",
                "include/x86_64-linux-gnu/cuda_runtime_api.h",
                "include/aarch64-linux-gnu/cuda_runtime_api.h"
            })
            local tensorrt_lib = find_library_dir(tensorrt_roots, {"nvinfer", "nvonnxparser"})
            local cuda_lib = find_library_dir(cuda_roots, {"cudart"})

            assert(tensorrt_include and tensorrt_lib and cuda_include and cuda_lib,
                "TensorRT/CUDA was not found; pass --tensorrt_root=<prefix> " ..
                "and --cuda_root=<prefix> (or set TENSORRT_ROOT/CUDA_HOME)")
            target:add("includedirs", tensorrt_include, cuda_include, {public = true})
            target:add("linkdirs", tensorrt_lib, cuda_lib, {public = true})
            target:add("rpathdirs", tensorrt_lib, cuda_lib, {public = true})
            target:add("defines", "NEWVISION_HAS_TENSORRT=1", {public = true})
            target:add("links", "nvinfer", "nvonnxparser", "cudart", {public = true})
        end
    end)

target("auto_aim")
    set_kind("binary")
    set_default(false)
    set_rundir("$(projectdir)")
    add_files("src/runtime/auto_aim_runtime.cpp")
    add_deps("newvision")
target_end()

-- ---------------------------------------------------------------------------
-- 测试目标按 tests/*.cpp 递归生成，文件名即目标名。新增一个 smoke 只需把文件
-- 放进 tests/，不必再手写一遍 target() 块。
--
-- 默认行为是 add_deps("newvision")。只有两类需要在下面登记：
--   standalone —— 不牵扯相机/串口 SDK，自己列出所需源文件，这样在没有硬件库
--                 的机器上也能单独构建；
--   gated      —— 依赖某个配置开关或平台才存在。
-- ---------------------------------------------------------------------------

local standalone_tests = {
    armor_filter_latency_smoke = {
        includes = {"include", "include/armor", "/usr/include/eigen3"},
        opencv = {"opencv_core"},
    },
    rune_refinement_smoke = {
        files = {"src/rune/f2-building/contour_refiner.cpp", "tools/geometry/*.cpp"},
        includes = {"include", "tools", "/usr/include/eigen3"},
        opencv = {"opencv_core", "opencv_imgproc", "opencv_calib3d"},
    },
    rune_zero_copy_smoke = {
        files = {"src/rune/f1-observation/detection.cpp", "src/rune/f1-observation/reobservation.cpp"},
        includes = {"include", "include/armor", "/usr/include/eigen3"},
        opencv = {"opencv_core", "opencv_imgproc"},
    },
    rune_scut_detector_smoke = {
        files = {"src/rune/f1-observation/scut_contour_detector.cpp",
                 "src/rune/f1-observation/scut_feature_points.cpp",
                 "src/rune/f1-observation/target_gap_refiner.cpp",
                 "src/rune/f1-observation/detection.cpp", "src/rune/f1-observation/reobservation.cpp"},
        includes = {"include", "include/armor", "/usr/include/eigen3"},
        opencv = {"opencv_core", "opencv_imgproc"},
        syslinks = {"yaml-cpp"},
    },
    rune_scut_features_smoke = {
        files = {"src/rune/f1-observation/scut_feature_points.cpp",
                 "src/rune/f6_telemetry/rune_debug_overlay.cpp"},
        includes = {"include", "include/armor", "/usr/include/eigen3"},
        opencv = {"opencv_core", "opencv_imgproc", "opencv_calib3d"},
    },
    image_preprocessor_smoke = {
        files = {"src/armor/l1_perception/inference/image_preprocessor.cpp",
                 "src/armor/l1_perception/inference/inference_backend.cpp"},
        includes = {"include", "include/armor"},
        opencv = {"opencv_core", "opencv_imgproc"},
    },
    single_frame_pipeline_smoke = {
        includes = {"include"},
        syslinks = {"pthread"},
    },
    rune_planning_control_smoke = {
        files = {"src/rune/f4-planning/*.cpp", "src/rune/f5-control/*.cpp",
                 "src/armor/l3_planning/ballistic_solver.cpp",
                 "tools/tiny_MPC/track_planner.cpp", "tools/tiny_MPC/plate_region.cpp", "tools/tiny_MPC/samples.cpp"},
        includes = {"include", "include/armor", "/usr/include/eigen3"},
        opencv = {"opencv_core"},
    },
    rune_estimator_smoke = {
        files = {"src/rune/f3-estimator/estimator.cpp",
                 "src/rune/f3-estimator/motion/big_rune_motion.cpp",
                 "src/rune/f3-estimator/motion/small_rune_motion.cpp",
                 "src/rune/f3-estimator/motion/motion_fitter.cpp",
                 "src/rune/f3-estimator/feature_filter.cpp",
                 "src/rune/f3-estimator/association.cpp"},
        includes = {"include", "/usr/include/eigen3"},
        opencv = {"opencv_core", "opencv_calib3d"},
    },
    rune_joint_building_smoke = {
        files = {
            "src/rune/processor.cpp",
            "src/rune/f1-observation/detection.cpp",
            "src/rune/f1-observation/reobservation.cpp",
            "src/rune/f1-observation/ring_reobservation.cpp",
            "src/rune/f1-observation/target_gap_refiner.cpp",
            "src/rune/f2-building/*.cpp", "tools/geometry/*.cpp",
            "src/rune/f3-estimator/estimator.cpp",
            "src/rune/f3-estimator/motion/big_rune_motion.cpp",
            "src/rune/f3-estimator/motion/small_rune_motion.cpp",
            "src/rune/f3-estimator/motion/motion_fitter.cpp",
            "src/rune/f3-estimator/feature_filter.cpp",
            "src/rune/f3-estimator/association.cpp",
            "src/rune/f4-planning/*.cpp",
            "src/armor/l3_planning/ballistic_solver.cpp",
            "tools/tiny_MPC/track_planner.cpp", "tools/tiny_MPC/plate_region.cpp", "tools/tiny_MPC/samples.cpp",
            "src/rune/f5-control/fire_control.cpp",
        },
        includes = {"include", "include/armor", "tools", "/usr/include/eigen3"},
        opencv = {"opencv_core", "opencv_imgproc", "opencv_calib3d"},
    },
    rune_building_smoke = {
        files = {"src/rune/f2-building/*.cpp", "tools/geometry/*.cpp",
                 "src/sensor/camera/camera_calibration.cpp",
                 "src/armor/l5_telemetry/logger.cpp"},
        includes = {"include", "tools", "include/armor", "/usr/include/eigen3",
                    "tools/logger/include", "tools/logger/include/3rdparty"},
        opencv = {"opencv_core", "opencv_imgproc", "opencv_calib3d"},
        syslinks = {"yaml-cpp"},
    },
    rune_pipeline_smoke = {
        files = {
            "src/rune/processor.cpp",
            "src/rune/f1-observation/detection.cpp",
            "src/rune/f1-observation/reobservation.cpp",
            "src/rune/f1-observation/ring_reobservation.cpp",
            "src/rune/f1-observation/target_gap_refiner.cpp",
            "src/rune/f2-building/*.cpp", "tools/geometry/*.cpp",
            "src/rune/f3-estimator/estimator.cpp",
            "src/rune/f3-estimator/motion/big_rune_motion.cpp",
            "src/rune/f3-estimator/motion/small_rune_motion.cpp",
            "src/rune/f3-estimator/motion/motion_fitter.cpp",
            "src/rune/f3-estimator/feature_filter.cpp",
            "src/rune/f3-estimator/association.cpp",
            "src/rune/f4-planning/*.cpp",
            "src/armor/l3_planning/ballistic_solver.cpp",
            "tools/tiny_MPC/track_planner.cpp", "tools/tiny_MPC/plate_region.cpp", "tools/tiny_MPC/samples.cpp",
            "src/rune/f5-control/fire_control.cpp",
        },
        includes = {"include", "include/armor", "tools", "/usr/include/eigen3"},
        opencv = {"opencv_core", "opencv_imgproc", "opencv_calib3d"},
    },
    logger_smoke = {
        files    = {"src/armor/l5_telemetry/logger.cpp"},
        includes = {"include", "include/armor", "tools/logger/include", "tools/logger/include/3rdparty"},
    },
    latest_buffer_smoke = {
        includes = {"tools/LatestBuffer/include"},
    },
    fps_counter_smoke = {
        files    = {"src/armor/l5_telemetry/fps_counter.cpp"},
        includes = {"include", "include/armor"},
    },
    udp_json_sender_smoke = {
        files    = {"src/armor/l5_telemetry/udp_json_sender.cpp"},
        includes = {"include", "include/armor", "tools/logger/include/3rdparty"},
        syslinks = {"pthread"},
    },
    serial_protocol_smoke = {
        files    = {"src/sensor/serial/serial_protocol.cpp", "src/armor/l5_telemetry/logger.cpp"},
        includes = {"include", "include/armor", "tools/logger/include", "tools/logger/include/3rdparty"},
    },
    plotjuggler_telemetry_smoke = {
        files    = {
            "tools/plotjuggler_recorder/plotjuggler_telemetry.cpp",
            "tools/plotjuggler_recorder/plotjuggler_recorder.cpp",
            "src/armor/l5_telemetry/math.cpp",
            "src/armor/l5_telemetry/udp_json_sender.cpp",
        },
        includes = {
            "include",
            "include/armor",
            "tools",
            "/usr/include/eigen3",
            "tools/logger/include/3rdparty",
        },
        opencv = {"opencv_core"},
        syslinks = is_plat("linux") and {"pthread", "X11"} or {"pthread"},
    },
    gimbal_pose_predictor_smoke = {
        files = {
            "src/runtime/gimbal_pose_predictor.cpp",
            "src/armor/l5_telemetry/math.cpp",
            "tools/tiny_MPC/track_planner.cpp",
            "tools/tiny_MPC/plate_region.cpp",
        },
        includes = {
            "include",
            "include/armor",
            "/usr/include/eigen3",
        },
        opencv = {"opencv_core"},
        syslinks = {"pthread"},
    },
    -- IESKF/车辆模型相关测试由完整 newvision 目标提供依赖。
}

-- 需要开关或平台才存在的目标。openvino 这几个都要模型；
-- 三个回放入口统一使用 auto_aim.yaml 的 debug 配置。
local gated_tests = {
    zero_copy_inference_smoke = "use_openvino",
    openvino_armor_smoke     = "use_openvino",
    armor_latency_smoke      = "use_openvino",
    armor_pipeline_replay    = "use_openvino",
    auto_aim_test_armor      = "use_openvino",
    track_diag               = "use_openvino",
    serial_worker_smoke      = "linux",
    serial_single_shot_smoke = "linux",
    armor_runtime_no_serial_smoke = "linux",
    pose_overlap_smoke       = "linux",
}

-- serial_worker_smoke 用 pty 造串口，需要额外链 util。
local extra_syslinks = {
    serial_worker_smoke = {"util"},
    serial_single_shot_smoke = {"util"},
}

for _, source in ipairs(os.files("tests/*.cpp")) do
    local name = path.basename(source)

    local gate = gated_tests[name]
    local enabled = true
    if gate == "linux" then
        enabled = is_plat("linux")
    elseif gate then
        enabled = has_config(gate)
    end

    if enabled then
        target(name)
            set_kind("binary")
            set_default(false)
            set_rundir("$(projectdir)")
            add_files(source)

            local spec = standalone_tests[name]
            if spec then
                for _, file in ipairs(spec.files or {}) do
                    add_files(file)
                end
                for _, dir in ipairs(spec.includes or {}) do
                    add_includedirs(dir)
                end
                for _, link in ipairs(spec.syslinks or {}) do
                    add_syslinks(link)
                end
                if spec.opencv then
                    if has_config("use_xrepo_deps") then
                        add_packages("opencv")
                    elseif has_config("use_system_deps") then
                        add_includedirs("/usr/include/opencv4")
                        add_links(table.unpack(spec.opencv))
                    end
                end
            else
                add_deps("newvision")
            end

            for _, link in ipairs(extra_syslinks[name] or {}) do
                add_syslinks(link)
            end
        target_end()
    end
end
