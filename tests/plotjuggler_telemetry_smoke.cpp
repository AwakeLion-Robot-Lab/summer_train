#include "l5_telemetry/math.hpp"
#include "l5_telemetry/udp_json_sender.hpp"
#include "plotjuggler_recorder/plotjuggler_recorder.hpp"
#include "plotjuggler_recorder/plotjuggler_telemetry.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr double kDegToRad = std::numbers::pi / 180.0;

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void requireNear(double actual, double expected, double tolerance, const std::string& label) {
  if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
    throw std::runtime_error(
      label + ": expected " + std::to_string(expected) + ", got " + std::to_string(actual));
  }
}

void testPitchSignAndYawAlignment() {
  tools::plotjuggler::GimbalCommandAligner aligner;

  // 电控右手系 pitch 向下为正：-10 deg 表示枪口抬头 +10 deg。
  const Eigen::Quaterniond q1 = L6Telemetry::rpyToQuaternion(0.0, -10.0 * kDegToRad, 178.0 * kDegToRad);
  L1Sensor::SerialCommand cmd1;
  cmd1.yaw = -179.0 * kDegToRad;  // 与 +178 deg 相差 +3 deg（跨越 +-180 deg）
  cmd1.pitch = -12.0 * kDegToRad;  // 抬头 +12 deg
  cmd1.shoot = true;

  const auto s1 = aligner.update(10.0, q1, cmd1);
  require(s1.gimbal_yaw_deg.has_value() && s1.gimbal_pitch_deg.has_value(), "missing gimbal angles");
  require(s1.cmd_yaw_deg.has_value() && s1.cmd_pitch_deg.has_value(), "missing cmd angles");
  requireNear(*s1.gimbal_yaw_deg, 178.0, 1e-6, "s1 gimbal yaw");
  requireNear(*s1.gimbal_pitch_deg, 10.0, 1e-6, "s1 gimbal pitch up+");
  // cmd/yaw 必须对齐到 +181 deg，不能掉到 -179 deg 造成 360 deg 跳变。
  requireNear(*s1.cmd_yaw_deg, 181.0, 1e-6, "s1 aligned cmd yaw");
  requireNear(*s1.cmd_pitch_deg, 12.0, 1e-6, "s1 cmd pitch up+");
  requireNear(*s1.cmd_yaw_err_deg, -3.0, 1e-6, "s1 yaw_err");
  requireNear(*s1.cmd_pitch_err_deg, -2.0, 1e-6, "s1 pitch_err");
  require(s1.cmd_shoot.has_value() && *s1.cmd_shoot == 1, "s1 shoot flag");

  // 下一帧云台实际越过 +180 deg 到 -179.5 deg（连续值 +180.5 deg）。
  const Eigen::Quaterniond q2 = L6Telemetry::rpyToQuaternion(0.0, -11.5 * kDegToRad, -179.5 * kDegToRad);
  L1Sensor::SerialCommand cmd2;
  cmd2.yaw = -178.0 * kDegToRad;  // 连续值 +182.0 deg
  cmd2.pitch = -12.5 * kDegToRad;
  cmd2.shoot = false;

  const auto s2 = aligner.update(10.02, q2, cmd2);
  requireNear(*s2.gimbal_yaw_deg, 180.5, 1e-6, "s2 continuous gimbal yaw");
  requireNear(*s2.cmd_yaw_deg, 182.0, 1e-6, "s2 continuous cmd yaw");
  requireNear(*s2.gimbal_pitch_deg, 11.5, 1e-6, "s2 gimbal pitch");
  requireNear(*s2.cmd_pitch_deg, 12.5, 1e-6, "s2 cmd pitch");
  requireNear(*s2.cmd_yaw_err_deg, -1.5, 1e-6, "s2 yaw_err");
  requireNear(*s2.cmd_pitch_err_deg, -1.0, 1e-6, "s2 pitch_err");
  require(s2.cmd_shoot.has_value() && *s2.cmd_shoot == 0, "s2 shoot flag");

  // 反向跨回 +179 deg 时同样保持连续。
  const Eigen::Quaterniond q3 = L6Telemetry::rpyToQuaternion(0.0, 5.0 * kDegToRad, 179.0 * kDegToRad);
  const auto s3 = aligner.update(10.04, q3, std::nullopt);
  requireNear(*s3.gimbal_yaw_deg, 179.0, 1e-6, "s3 return gimbal yaw");
  requireNear(*s3.gimbal_pitch_deg, -5.0, 1e-6, "s3 negative pitch up+");
  require(!s3.cmd_yaw_deg.has_value() && !s3.cmd_pitch_deg.has_value(), "s3 cmd should be empty");
}

void testRecorderCsvOutput() {
  const std::filesystem::path test_dir = "build/test_plotjuggler_recorder";
  std::filesystem::remove_all(test_dir);

  tools::plotjuggler::GimbalCommandRecorder recorder(test_dir, 4);
  tools::plotjuggler::GimbalCommandAligner aligner;

  // 第一帧仅有 gimbal，无 cmd。
  const auto q0 = L6Telemetry::rpyToQuaternion(0.0, 2.0 * kDegToRad, 10.0 * kDegToRad);
  recorder.record(aligner.update(100.5, q0, std::nullopt));

  // 第二帧同时有 gimbal 与 cmd。
  const auto q1 = L6Telemetry::rpyToQuaternion(0.0, -3.5 * kDegToRad, 11.25 * kDegToRad);
  L1Sensor::SerialCommand cmd1;
  cmd1.yaw = 12.5 * kDegToRad;
  cmd1.pitch = -4.0 * kDegToRad;
  recorder.record(aligner.update(100.52, q1, cmd1));

  const auto saved = recorder.saveCsv();
  require(saved.sample_count == 2, "expected 2 saved samples");
  require(std::filesystem::exists(saved.file_path), "saved CSV file missing");

  std::ifstream in(saved.file_path);
  require(in.is_open(), "failed to open saved CSV");
  std::vector<std::string> lines;
  std::string line;
  while (std::getline(in, line)) {
    lines.push_back(line);
  }
  require(lines.size() == 3, "expected header + 2 data lines");
  require(lines[0] == "t,cmd/yaw,cmd/pitch,gimbal/yaw,gimbal/pitch", "unexpected CSV header: " + lines[0]);
  require(lines[1] == "0.000000,,,10.000000,-2.000000", "unexpected CSV line 1: " + lines[1]);
  require(lines[2] == "0.020000,12.500000,4.000000,11.250000,3.500000", "unexpected CSV line 2: " + lines[2]);

  // 验证环形上限与同毫秒不覆盖。
  for (int i = 0; i < 6; ++i) {
    recorder.record(aligner.update(101.0 + i * 0.02, q1, cmd1));
  }
  require(recorder.size() == 4, "bounded capacity violated");
  const auto saved2 = recorder.saveCsv();
  require(saved2.sample_count == 4, "expected 4 samples after ring cap");
  require(saved2.file_path != saved.file_path, "second save should not overwrite first file");

  std::filesystem::remove_all(test_dir);
}

void testHotkeyAndOpenCvCtrlP() {
  require(tools::plotjuggler::isOpenCvCtrlP(0x10), "ASCII 0x10 should match Ctrl+P");
  require(tools::plotjuggler::isOpenCvCtrlP(0x04000000 | 'P'), "Qt Ctrl+P should match");
  require(tools::plotjuggler::isOpenCvCtrlP(0x00040000 | 'p'), "GTK Ctrl+p should match");
  require(!tools::plotjuggler::isOpenCvCtrlP('p'), "plain p must not match Ctrl+P");
  require(!tools::plotjuggler::isOpenCvCtrlP(-1), "-1 must not match Ctrl+P");

  tools::plotjuggler::CtrlPHotkeyMonitor monitor(false, std::chrono::milliseconds(80));
  require(!monitor.takeTriggered(), "initial state should not be triggered");
  monitor.notifyPressed();
  require(monitor.takeTriggered(), "first press should trigger");
  // 防抖窗口内重复触发应被合并。
  monitor.notifyPressed();
  require(!monitor.takeTriggered(), "debounced press should not retrigger");
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  monitor.notifyPressed();
  require(monitor.takeTriggered(), "press after debounce should trigger");
}

void testUdpTelemetryPayload() {
  const int rx_fd = ::socket(AF_INET, SOCK_DGRAM, 0);
  require(rx_fd >= 0, "failed to create UDP receiver socket");

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  require(::bind(rx_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0, "bind failed");

  socklen_t len = sizeof(addr);
  require(::getsockname(rx_fd, reinterpret_cast<sockaddr*>(&addr), &len) == 0, "getsockname failed");
  const uint16_t port = ntohs(addr.sin_port);

  timeval tv{};
  tv.tv_sec = 1;
  ::setsockopt(rx_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

  L6Telemetry::UdpJsonSender sender("127.0.0.1", port);
  tools::plotjuggler::GimbalCommandAligner aligner;
  const auto q = L6Telemetry::rpyToQuaternion(0.0, -6.0 * kDegToRad, 15.0 * kDegToRad);
  L1Sensor::SerialCommand cmd;
  cmd.yaw = 16.0 * kDegToRad;
  cmd.pitch = -7.0 * kDegToRad;
  cmd.shoot = true;

  const auto sample = aligner.update(12.345, q, cmd);
  nlohmann::json payload{{"t", sample.t_seconds}};
  tools::plotjuggler::writeGimbalCommandTelemetry(payload, sample);
  require(sender.send(payload), "UDP send failed");

  char buf[4096]{};
  const ssize_t received = ::recv(rx_fd, buf, sizeof(buf) - 1, 0);
  ::close(rx_fd);
  require(received > 0, "UDP receive failed");

  const auto parsed = nlohmann::json::parse(std::string(buf, static_cast<std::size_t>(received)));
  requireNear(parsed.at("t").get<double>(), 12.345, 1e-6, "UDP t");
  requireNear(parsed.at("gimbal").at("yaw").get<double>(), 15.0, 1e-6, "UDP gimbal/yaw");
  requireNear(parsed.at("gimbal").at("pitch").get<double>(), 6.0, 1e-6, "UDP gimbal/pitch");
  requireNear(parsed.at("cmd").at("yaw").get<double>(), 16.0, 1e-6, "UDP cmd/yaw");
  requireNear(parsed.at("cmd").at("pitch").get<double>(), 7.0, 1e-6, "UDP cmd/pitch");
  requireNear(parsed.at("cmd").at("yaw_err").get<double>(), -1.0, 1e-6, "UDP cmd/yaw_err");
  requireNear(parsed.at("cmd").at("pitch_err").get<double>(), -1.0, 1e-6, "UDP cmd/pitch_err");
  require(parsed.at("cmd").at("shoot").get<int>() == 1, "UDP cmd/shoot");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 3 && std::strcmp(argv[1], "--stdin-ctrl-p") == 0) {
    const std::filesystem::path out_dir = argv[2];
    tools::plotjuggler::GimbalCommandAligner aligner;
    tools::plotjuggler::GimbalCommandRecorder recorder(out_dir);
    tools::plotjuggler::CtrlPHotkeyMonitor monitor(true);

    const auto q = L6Telemetry::rpyToQuaternion(0.0, -5.0 * kDegToRad, 14.0 * kDegToRad);
    L1Sensor::SerialCommand cmd;
    cmd.yaw = 15.0 * kDegToRad;
    cmd.pitch = -5.5 * kDegToRad;
    recorder.record(aligner.update(1.0, q, cmd));
    recorder.record(aligner.update(1.02, q, cmd));

    std::cout << "READY" << std::endl;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (std::chrono::steady_clock::now() < deadline) {
      if (monitor.takeTriggered()) {
        const auto saved = recorder.saveCsv();
        std::cout << "SAVED:" << saved.file_path.string() << ":" << saved.sample_count << std::endl;
        return 0;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    std::cerr << "timeout waiting for Ctrl+P\n";
    return 1;
  }

  testPitchSignAndYawAlignment();
  testRecorderCsvOutput();
  testHotkeyAndOpenCvCtrlP();
  testUdpTelemetryPayload();
  std::cout << "plotjuggler_telemetry_smoke passed\n";
  return 0;
}
