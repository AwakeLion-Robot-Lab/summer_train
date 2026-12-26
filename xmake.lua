set_project("newvision")
set_version("0.1.0")
set_xmakever("2.9.8")
set_languages("c++20")
set_toolchains("gcc-13")

includes("modules/vision_tools/targets.lua")

add_rules("mode.debug", "mode.release")

if is_plat("windows") then
    add_cxxflags("/utf-8")
end

-- 独立串口 Ping/Pong RTT 工具，不依赖相机、算法或主程序。
target("serial_rtt")
    set_kind("binary")
    set_default(false)
    set_rundir("$(projectdir)")
    add_files("tools/diagnostics/serial_rtt.cpp", "tools/serial/src/serial.cc", "tools/serial/src/impl/unix.cc")
    add_includedirs("tools/serial/include")
    add_syslinks("pthread")
target_end()

-- 云台阶跃响应采集，复用自瞄的串口协议和状态结构体。
target("gimbal_step_csv")
    set_kind("binary")
    set_default(false)
    set_rundir("$(projectdir)")
    add_files("tools/diagnostics/gimbal_step_csv.cpp", "src/l1_sensor/serial/serial_protocol.cpp",
              "src/l1_sensor/serial/serial_port.cpp", "src/l6_telemetry/logger.cpp",
              "tools/serial/src/serial.cc", "tools/serial/src/impl/unix.cc")
    add_includedirs("include", "tools/serial/include", "tools/logger/include",
                    "tools/logger/include/3rdparty", "/usr/include/eigen3")
    add_syslinks("pthread")
target_end()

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

option("nn_deployment_root")
    set_default("")
    set_showmenu(true)
    set_description("Path to 26_NNDeployment_Lib_and_Detection_Models for RuneModel")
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

option("web_logger")
    set_default(false)
    set_showmenu(true)
    set_description("Stream aw_logger records to the WebSocket relay on port 1234")
option_end()

if has_config("use_xrepo_deps") then
    add_requires("opencv", {optional = true})
    add_requires("yaml-cpp", {optional = true})
end

if has_config("web_logger") then
    add_requires("ixwebsocket v11.4.6")
end

target("newvision")
    set_kind("static")
    add_deps("vision_tools_recording", "vision_tools_web_ipc", {public = true})
    add_files("src/**/*.cpp")
    local nn_deployment_root = get_config("nn_deployment_root")
    if nn_deployment_root and nn_deployment_root ~= "" then
        if not has_config("use_openvino") then
            raise("RuneModel requires --use_openvino=y")
        end
        nn_deployment_root = path.absolute(nn_deployment_root)
        local nn_lib = path.join(nn_deployment_root, "src/core/algorithm/NNdeployment")
        if not os.isfile(path.join(nn_lib, "interface/network_deployment_interface.hpp")) then
            raise("nn_deployment_root does not contain the NNdeployment library")
        end
        add_files(
            path.join(nn_lib, "interface/network_deployment_interface.cpp"),
            path.join(nn_lib, "src/network_deployment_lib.cpp"),
            path.join(nn_lib, "src/preprocess/network_preprocess.cpp"),
            path.join(nn_lib, "src/postprocess/network_postprocess.cpp"),
            path.join(nn_lib, "src/inference/network_deployment_openvino.cpp"),
            path.join(nn_lib, "src/performance/network_performance.cpp"))
        add_includedirs(
            path.join(nn_lib, "interface"),
            path.join(nn_lib, "inc"),
            path.join(nn_lib, "inc/preprocess"),
            path.join(nn_lib, "inc/postprocess"),
            path.join(nn_lib, "inc/inference"),
            path.join(nn_lib, "inc/performance"))
        add_defines("NNDEPLOYMENT_WITH_OPENVINO=1", "NNDEPLOYMENT_WITH_TENSORRT=0")
        add_defines("NEWVISION_HAS_NNDEPLOYMENT_RUNE=1", {public = true})
        add_defines('NEWVISION_NNDEPLOYMENT_ROOT="' .. nn_deployment_root .. '"')
    end
    add_files("tools/camera_sdk/hikrobot/hikrobot.cpp")
    add_files("tools/camera_sdk/mindvision/mindvision.cpp")
    add_files("tools/serial/src/serial.cc")
    add_files("tools/serial/src/impl/unix.cc")
    add_headerfiles("include/**/*.hpp")
    add_headerfiles("tools/serial/include/**/*.h")
    add_includedirs("include", {public = true})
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
    if has_config("web_logger") then
        add_packages("ixwebsocket", {public = true})
        add_defines("AW_LOGGER_ENABLE_WEBSOCKET", {public = true})
    end
    if has_config("use_xrepo_deps") then
        add_packages("opencv", "yaml-cpp", {public = true})
    elseif has_config("use_system_deps") then
        add_includedirs("/usr/include/opencv4", {public = true})
        add_links("opencv_core", "opencv_imgproc", "opencv_imgcodecs", "opencv_videoio", "opencv_calib3d", "opencv_dnn", "opencv_highgui", "opencv_ximgproc", "yaml-cpp", {public = true})
    end
    -- OpenVINO 与 TensorRT 共用一个 on_load；xmake 对同一 target 的多个 on_load
    -- 使用覆盖语义，拆开写会让其中一个后端静默失效。
    on_load(function (target)
        if has_config("use_openvino") then
            -- SP-Vision 固定使用 /opt/intel/openvino_2024.6.0。模型推理的最后几个
            -- ulp 会随 Runtime 版本变化，而 SP 的 1 度离散 yaw 搜索会放大这种差异，
            -- 所以本机存在同一 SDK 时优先与 SP 链接同一版本；其他机器再回退 pkg-config。
            local sp_openvino_runtime = "/opt/intel/openvino2026.3/runtime"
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

-- Buff 离线回放不进入默认构建，也不接触相机/串口；显式构建或运行时才生成。
target("buff_video_replay")
    set_kind("binary")
    set_default(false)
    set_rundir("$(projectdir)")
    add_files("tools/replay/buff_video_replay.cpp")
    add_deps("newvision", "vision_tools_replay")
target_end()

target("record_capture")
    set_kind("binary")
    set_default(false)
    set_rundir("$(projectdir)")
    add_files("tools/capture/record_capture.cpp")
    add_deps("newvision", "vision_tools_recording")
target_end()

target("camera_capture")
    set_kind("binary")
    set_default(false)
    set_rundir("$(projectdir)")
    add_files("tools/capture/camera_capture.cpp")
    add_deps("newvision", "vision_tools_recording")
target_end()

target("camera_calibrator")
    set_kind("binary")
    set_default(false)
    set_rundir("$(projectdir)")
    add_files("modules/vision_tools/examples/calibrate.cpp")
    add_deps("vision_tools_calibration")
target_end()

target("hand_eye_calibrator")
    set_kind("binary")
    set_default(false)
    set_rundir("$(projectdir)")
    add_files("modules/vision_tools/examples/calibrate_hand_eye.cpp")
    add_deps("vision_tools_calibration")
target_end()

-- 与硬件主循环共用完整 L2-L5，仅把 RuntimeIo 切到 Talos 共享内存后端。
target("talos_auto_aim")
    set_kind("binary")
    set_default(false)
    set_rundir("$(projectdir)")
    add_files("tools/talos/talos_auto_aim.cpp")
    add_deps("newvision")
target_end()

target("talos_gimbal_check")
    set_kind("binary")
    set_default(false)
    set_rundir("$(projectdir)")
    add_files("tools/talos/talos_gimbal_check.cpp")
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
    capture_pose_queue_smoke = {
        includes = {".", "/usr/include/eigen3"},
        opencv   = {"opencv_core"},
    },
    logger_smoke = {
        files    = {"src/l6_telemetry/logger.cpp"},
        includes = {"include", "tools/logger/include", "tools/logger/include/3rdparty"},
    },
    latest_buffer_smoke = {
        includes = {"tools/LatestBuffer/include"},
    },
    fps_counter_smoke = {
        files    = {"src/l6_telemetry/fps_counter.cpp"},
        includes = {"include"},
    },
    udp_json_sender_smoke = {
        files    = {"src/l6_telemetry/udp_json_sender.cpp"},
        includes = {"include", "tools/logger/include/3rdparty"},
        syslinks = {"pthread"},
    },
    web_sink_smoke = {
        deps     = {"vision_tools_web_ipc"},
        includes = {"include", "tools/logger/include/3rdparty"},
        opencv   = {"opencv_core", "opencv_imgproc", "opencv_imgcodecs"},
        syslinks = {"pthread"},
    },
    web_cmd_smoke = {
        deps     = {"vision_tools_web_ipc"},
        includes = {"include", "tools/logger/include/3rdparty"},
        syslinks = {"pthread"},
    },
    serial_protocol_smoke = {
        files    = {"src/l1_sensor/serial/serial_protocol.cpp", "src/l6_telemetry/logger.cpp"},
        includes = {"include", "tools/logger/include", "tools/logger/include/3rdparty"},
    },
    -- 灯条精修只依赖 OpenCV，不牵扯相机/串口 SDK。
    armor_refiner_smoke = {
        files    = {"src/l2_perception/armor/armor_refiner.cpp"},
        includes = {"include", "/usr/include/eigen3"},
        opencv   = {"opencv_core", "opencv_imgproc"},
    },
    -- 五次多项式过渡段全是标量，刻意不碰 Eigen/OpenCV，这样数值部分
    -- （六系数、三次极值、二分）能在没有相机没有串口的机器上单独验完。
    aim_smoother_smoke = {
        files    = {"src/l4_planning/aim_smoother.cpp"},
        includes = {"include"},
    },
    buff_math_smoke = {
        files    = {
            "src/l3_estimation/buff/energy_fitter.cpp",
            "src/l1_sensor/buff/transform.cpp",
            "src/l4_planning/buff/trajectory_solver.cpp",
            "src/l4_planning/buff/attack_scheduler.cpp",
            "src/l5_control/buff/controller.cpp",
        },
        includes = {"include", "/usr/include/eigen3"},
        opencv   = {"opencv_core"},
    },
    talos_contract_smoke = {
        files    = {
            "src/l1_sensor/talos/gimbal_codec.cpp",
            "src/l1_sensor/talos/talos_reader.cpp",
            "src/l6_telemetry/math.cpp",
        },
        includes = {"include", "/usr/include/eigen3"},
        opencv   = {"opencv_core"},
        syslinks = {"pthread"},
    },
    talos_shm_smoke = {
        files    = {"src/l1_sensor/talos/talos_reader.cpp"},
        includes = {"include"},
        syslinks = {"pthread"},
    },
}

-- 需要开关或平台才存在的目标。openvino 这几个都要模型；
-- armor_refiner_video_test 和 auto_aim_test 还要显示器。
local gated_tests = {
    openvino_armor_smoke     = "use_openvino",
    openvino_buff_smoke      = "use_openvino",
    auto_aim_test            = "use_openvino",
    track_diag               = "use_openvino",
    armor_refiner_video_test = "use_openvino",
    serial_worker_smoke      = "linux",
}

-- serial_worker_smoke 用 pty 造串口，需要额外链 util。
local extra_syslinks = {
    serial_worker_smoke = {"util"},
}

-- tests/main.cpp 是完整运行时的入口，目标名不叫 main。
local renamed_tests = {
    main = "auto_aim",
}

for _, source in ipairs(os.files("tests/*.cpp")) do
    local name = renamed_tests[path.basename(source)] or path.basename(source)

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
                for _, dependency in ipairs(spec.deps or {}) do
                    add_deps(dependency)
                end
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
                if name == "logger_smoke" and has_config("web_logger") then
                    add_packages("ixwebsocket")
                    add_defines("AW_LOGGER_ENABLE_WEBSOCKET")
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
