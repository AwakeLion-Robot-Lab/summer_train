import json
import tempfile
import unittest
from pathlib import Path

import web


YAML_FIXTURE = """# keep this comment
estimator:
  q_translation: 100.0
  q_rotation: 400.0
  angle_variance: 0.004
  distance_variance_factor: 0.0625
  armor_yaw_variance_base: 0.09
planning:
  # send_to_control_ms: 5.0
  yaw_offset_deg: 0.0
  pitch_offset_deg: 0.0
  fallback_bullet_speed_mps: 23.0
fire:
  hit_margin_ratio: 0.6
  min_yaw_tolerance_deg: 0.5
  min_pitch_tolerance_deg: 0.5
debug:
  overlay: false
  web_frame_every: 1
  force_work_mode: ""
"""


class WebAppTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        web.CMD_PATH = str(root / "cmd.json")
        web.DATA_PATH = str(root / "data.json")
        web.LOG_PATH = str(root / "log.json")
        web.YAML_PATH = str(root / "auto_aim.yaml")
        web.RECORD_ROOT = str(root / "records")
        Path(web.YAML_PATH).write_text(YAML_FIXTURE, encoding="utf-8")
        Path(web.DATA_PATH).write_text(
            json.dumps({"time": list(range(20)), "aim/yaw": list(range(20))}),
            encoding="utf-8",
        )
        Path(web.LOG_PATH).write_text(json.dumps({"boot": {"ok": True}}), encoding="utf-8")
        web._json_cache.clear()
        web.app.config.update(TESTING=True)
        self.client = web.app.test_client()

    def tearDown(self):
        web._json_cache.clear()
        self.temp.cleanup()

    def test_index_is_offline_safe(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        self.assertNotIn("cdn.jsdelivr.net", html)
        self.assertIn("video-status", html)
        self.assertIn('id="cameraFps"', html)
        self.assertIn('id="algorithmFps"', html)
        self.assertIn('id="webFps"', html)

    def test_data_is_trimmed(self):
        data = self.client.get("/data?max_points=10").get_json()
        self.assertEqual(data["time"], list(range(10, 20)))
        self.assertEqual(data["aim/yaw"], list(range(10, 20)))

    def test_params_validate_merge_and_clear(self):
        initial = self.client.get("/params").get_json()
        keys = {item["key"] for item in initial["catalog"]}
        self.assertIn("debug.overlay", keys)
        self.assertIn("debug.web_frame_every", keys)

        response = self.client.post(
            "/params",
            json={"plan.yaw_offset_deg": 1.5, "debug.force_work_mode": "outpost"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            json.loads(Path(web.CMD_PATH).read_text(encoding="utf-8"))["debug"]["force_work_mode"],
            "outpost",
        )
        # 先读一次制造缓存，再立即追加字段；合并不能丢失上一条覆盖。
        self.client.get("/params")
        response = self.client.post("/params", json={"debug.overlay": True})
        self.assertEqual(response.status_code, 200)
        command = json.loads(Path(web.CMD_PATH).read_text(encoding="utf-8"))
        self.assertEqual(command["plan"]["yaw_offset_deg"], 1.5)
        self.assertTrue(command["debug"]["overlay"])

        before = Path(web.CMD_PATH).read_text(encoding="utf-8")
        self.assertEqual(self.client.post("/params", json={"fire.shoot_enable": True}).status_code, 400)
        self.assertEqual(self.client.post("/params", json={"camera.gain": 99}).status_code, 400)
        self.assertEqual(Path(web.CMD_PATH).read_text(encoding="utf-8"), before)

        self.assertEqual(self.client.post("/params/clear").status_code, 200)
        self.assertEqual(json.loads(Path(web.CMD_PATH).read_text(encoding="utf-8")), {})

    def test_yaml_save_preserves_comments_and_rejects_runtime_only(self):
        response = self.client.post(
            "/params/save",
            json={"plan.send_to_control_ms": 8, "debug.overlay": True},
        )
        self.assertEqual(response.status_code, 200)
        text = Path(web.YAML_PATH).read_text(encoding="utf-8")
        self.assertIn("# keep this comment", text)
        self.assertIn("send_to_control_ms: 8.0", text)
        self.assertIn("overlay: true", text)
        self.assertEqual(
            self.client.post("/params/save", json={"camera.gain": 12}).status_code,
            400,
        )

    def test_replay_series_is_sampled(self):
        session = Path(web.RECORD_ROOT) / "run_01"
        session.mkdir(parents=True)
        with (session / "series.jsonl").open("w", encoding="utf-8") as handle:
            for index in range(250):
                handle.write(json.dumps({"t": index * 0.01, "aim": {"yaw": index}}) + "\n")
        data = self.client.get("/replays/run_01/series?max_points=100").get_json()
        self.assertEqual(data["raw_count"], 250)
        self.assertEqual(data["returned_count"], 100)
        self.assertTrue(data["sampled"])
        self.assertEqual(len(data["series"]["time"]), 100)

    def test_replay_frame_times_keep_capture_gaps(self):
        frames = Path(web.RECORD_ROOT) / "run_02" / "frames"
        frames.mkdir(parents=True)
        with (frames / "index.jsonl").open("w", encoding="utf-8") as handle:
            handle.write(json.dumps({"index": 0, "source_frame": 0, "t": 10.0}) + "\n")
            handle.write(json.dumps({"index": 1, "source_frame": 3, "t": 10.12}) + "\n")
        data = self.client.get("/replays/run_02/frame-times").get_json()
        self.assertEqual([row["t"] for row in data["frames"]], [10.0, 10.12])
        self.assertFalse(data["legacy"])


class CalibrationWorkbenchTest(unittest.TestCase):
    CAMERA_YAML_FIXTURE = """# keep camera header comment
camera_name: "hikrobot"
exposure_ms: 0.8
gain: 16.0

calibration:
  image_width: 1440
  image_height: 1080
  camera_matrix:
    - [1800.0, 0, 720.0]
    - [0, 1800.0, 540.0]
    - [0, 0, 1]
  distortion_coefficients: [-0.05, 0.1, 0, 0, 0]
  # keep extrinsics comment
  T_barrel_camera:
    rotation:
      - [0.0, 0.0, 1.0]
      - [-1.0, 0.0, 0.0]
      - [0.0, -1.0, 0.0]
    translation: [0.06971, 0.0655, 0.04]
"""

    def setUp(self):
        from modules.vision_tools.web_debug import calibration_api

        self.cal_api = calibration_api
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.orig_camera_yaml = calibration_api.CAMERA_YAML_PATH
        self.orig_images_root = calibration_api.CALIB_IMAGES_ROOT
        self.orig_results_root = calibration_api.CALIB_RESULTS_ROOT
        self.orig_ipc_prefix = calibration_api.CALIB_IPC_PREFIX

        calibration_api.CAMERA_YAML_PATH = str(root / "camera_config.yaml")
        calibration_api.CALIB_IMAGES_ROOT = str(root / "calibration_images")
        calibration_api.CALIB_RESULTS_ROOT = str(root / "calibration_results")
        calibration_api.CALIB_IPC_PREFIX = str(root / "calib_ipc")
        Path(calibration_api.CAMERA_YAML_PATH).write_text(
            self.CAMERA_YAML_FIXTURE, encoding="utf-8"
        )
        Path(calibration_api.CALIB_IMAGES_ROOT).mkdir(parents=True)
        Path(calibration_api.CALIB_RESULTS_ROOT).mkdir(parents=True)
        web.app.config.update(TESTING=True)
        self.client = web.app.test_client()

    def tearDown(self):
        self.cal_api.CAMERA_YAML_PATH = self.orig_camera_yaml
        self.cal_api.CALIB_IMAGES_ROOT = self.orig_images_root
        self.cal_api.CALIB_RESULTS_ROOT = self.orig_results_root
        self.cal_api.CALIB_IPC_PREFIX = self.orig_ipc_prefix
        self.temp.cleanup()

    def test_calibration_page_is_offline_safe(self):
        resp = self.client.get("/calibration")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertNotIn("cdn.jsdelivr.net", html)
        self.assertIn("scanHeatmapCanvas", html)
        self.assertIn("splitCompareCanvas", html)
        self.assertIn("saveExtrinsicsBtn", html)
        self.assertIn("modeManualBtn", html)
        self.assertIn("modeAutoBtn", html)
        self.assertIn("snapPhotoBtn", html)
        self.assertIn("captureExposureRange", html)
        self.assertIn("captureGainRange", html)
        self.assertIn("captureStreamImg", html)
        self.assertIn("lastShotStrip", html)

    def test_upload_list_and_delete_session_image(self):
        import io

        resp = self.client.post(
            "/api/calibration/sessions/upload",
            data={
                "session": "test_sess",
                "files": (io.BytesIO(b"\x89PNG\r\n\x1a\nfake"), "000001.png"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["saved_count"], 1)

        sessions = self.client.get("/api/calibration/sessions").get_json()["sessions"]
        self.assertEqual(len(sessions), 1)
        self.assertEqual(sessions[0]["name"], "test_sess")

        del_resp = self.client.delete(
            "/api/calibration/sessions/test_sess/image/000001.png"
        )
        self.assertEqual(del_resp.status_code, 200)
        imgs = self.client.get("/api/calibration/sessions/test_sess/images").get_json()["images"]
        self.assertEqual(imgs, [])

    def test_apply_intrinsics_preserves_comments_and_extrinsics(self):
        res_dir = Path(self.cal_api.CALIB_RESULTS_ROOT) / "2026-12-25_17-00-00"
        res_dir.mkdir(parents=True)
        (res_dir / "calibration.yaml").write_text(
            """calibration:
  image_width: 1280
  image_height: 1024
  camera_matrix:
    - [1500.25, 0, 640.5]
    - [0, 1501.75, 512.5]
    - [0, 0, 1]
  distortion_coefficients: [-0.08, 0.12, 0.001, -0.001, 0]
""",
            encoding="utf-8",
        )
        (res_dir / "report.yaml").write_text("quality_passed: true\n", encoding="utf-8")

        resp = self.client.post(
            "/api/calibration/apply",
            json={"result": "2026-12-25_17-00-00"},
        )
        self.assertEqual(resp.status_code, 200)
        updated = Path(self.cal_api.CAMERA_YAML_PATH).read_text(encoding="utf-8")
        self.assertIn("# keep camera header comment", updated)
        self.assertIn("# keep extrinsics comment", updated)
        self.assertIn("image_width: 1280", updated)
        self.assertIn("1500.25", updated)
        self.assertIn("translation: [0.06971, 0.0655, 0.04]", updated)
        self.assertTrue(Path(self.cal_api.CAMERA_YAML_PATH + ".bak").is_file())

    def test_extrinsics_compose_and_save_validates_so3(self):
        comp = self.client.post(
            "/api/calibration/extrinsics/compose",
            json={"roll_deg": 0.5, "pitch_deg": -1.0, "yaw_deg": 0.25, "translation": [0.07, 0.06, 0.04]},
        )
        self.assertEqual(comp.status_code, 200)
        self.assertTrue(comp.get_json()["ok"])

        bad = self.client.post(
            "/api/calibration/extrinsics/save",
            json={"rotation": [[2, 0, 0], [0, 1, 0], [0, 0, 1]], "translation": [0, 0, 0]},
        )
        self.assertEqual(bad.status_code, 400)

        good = self.client.post(
            "/api/calibration/extrinsics/save",
            json={"roll_deg": 0.5, "pitch_deg": -1.0, "yaw_deg": 0.25, "translation": [0.071, 0.062, 0.041]},
        )
        self.assertEqual(good.status_code, 200)
        updated = Path(self.cal_api.CAMERA_YAML_PATH).read_text(encoding="utf-8")
        self.assertIn("# keep camera header comment", updated)
        self.assertIn("# keep extrinsics comment", updated)
        self.assertIn("1800.0", updated)
        self.assertIn("0.071, 0.062, 0.041", updated)

    def test_capture_control_frame_and_save_camera_params(self):
        import struct

        # Control mode, fps, exposure, gain via Web IPC command file.
        resp = self.client.post(
            "/api/calibration/capture/control",
            json={"mode": "manual", "fps": 2.5, "exposure_ms": 3.2, "gain": 12.0, "auto_paused": True},
        )
        self.assertEqual(resp.status_code, 200)
        cmd_doc = json.loads(
            Path(self.cal_api.CALIB_IPC_PREFIX + "_cmd.json").read_text(encoding="utf-8")
        )
        self.assertEqual(cmd_doc["mode"], "manual")
        self.assertAlmostEqual(cmd_doc["exposure_ms"], 3.2)
        self.assertAlmostEqual(cmd_doc["gain"], 12.0)
        self.assertTrue(cmd_doc["auto_paused"])

        # Reject invalid exposure/mode.
        self.assertEqual(
            self.client.post("/api/calibration/capture/control", json={"mode": "burst"}).status_code,
            400,
        )
        self.assertEqual(
            self.client.post("/api/calibration/capture/control", json={"exposure_ms": -1}).status_code,
            400,
        )

        # Simulate WebSink shared-memory JPEG frame buffer.
        fake_jpeg = b"\xff\xd8\xff\xe0FAKEJPEG\xff\xd9"
        Path(self.cal_api.CALIB_IPC_PREFIX + "_frame").write_bytes(
            struct.pack("<I", len(fake_jpeg)) + fake_jpeg
        )
        frame_resp = self.client.get("/api/calibration/capture/frame")
        self.assertEqual(frame_resp.status_code, 200)
        self.assertEqual(frame_resp.data, fake_jpeg)

        # Save exposure & gain to camera_config.yaml preserving comments & calibration.
        save_resp = self.client.post(
            "/api/calibration/capture/save-camera-params",
            json={"exposure_ms": 4.5, "gain": 10.5},
        )
        self.assertEqual(save_resp.status_code, 200)
        updated = Path(self.cal_api.CAMERA_YAML_PATH).read_text(encoding="utf-8")
        self.assertIn("# keep camera header comment", updated)
        self.assertIn("# keep extrinsics comment", updated)
        self.assertIn("exposure_ms: 4.5", updated)
        self.assertIn("gain: 10.5", updated)
        self.assertIn("1800.0", updated)
        self.assertIn("translation: [0.06971, 0.0655, 0.04]", updated)


if __name__ == "__main__":
    unittest.main()
