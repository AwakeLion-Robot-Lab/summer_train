"""Camera calibration workbench API blueprint for FSVISION Web debugger.

100% offline-safe and depends only on Python stdlib + Flask + PyYAML.
Heavy computer-vision work delegates to the compiled C++ `camera_calibrator`,
`hand_eye_calibrator`, and `camera_capture` binaries.
"""

from __future__ import annotations

import datetime
import json
import math
import mmap
import os
import re
import shutil
import struct
import subprocess
import threading
import time
import uuid
from pathlib import Path

import yaml
from flask import Blueprint, Response, jsonify, render_template, request, send_file

calibration_bp = Blueprint("calibration_workbench", __name__)

# Configurable paths (tests may override these module attributes directly).
CAMERA_YAML_PATH = os.environ.get(
    "VISION_TOOLS_CAMERA_YAML", "config/camera_config.yaml"
)
CALIB_IMAGES_ROOT = os.environ.get(
    "VISION_TOOLS_CALIB_IMAGES", "calibration_images"
)
CALIB_RESULTS_ROOT = os.environ.get(
    "VISION_TOOLS_CALIB_RESULTS", "calibration_results"
)
CALIB_IPC_PREFIX = os.environ.get(
    "VISION_TOOLS_CALIB_IPC_PREFIX", "/dev/shm/newvision_calib"
)
CALIB_FRAME_MAP_SIZE = 2 * 1024 * 1024

_IMAGE_EXTS = {".png", ".jpg", ".jpeg"}

_jobs_lock = threading.Lock()
_jobs: dict[str, dict] = {}
_active_job_id: str | None = None

_capture_lock = threading.Lock()
_capture_proc: subprocess.Popen | None = None
_capture_session: str | None = None
_capture_started_at: float | None = None
_capture_logs: list[str] = []
_capture_cmd_state: dict = {
    "mode": "manual",
    "auto_paused": False,
    "fps": 1.0,
    "exposure_ms": 0.8,
    "gain": 16.0,
    "snap_seq": 0,
    "stop": False,
}


def _no_store_json(payload, status: int = 200) -> Response:
    response = jsonify(payload)
    response.status_code = status
    response.headers["Cache-Control"] = "no-store, max-age=0"
    return response


def _natural_key(name: str):
    return [
        int(tok) if tok.isdigit() else tok.lower()
        for tok in re.split(r"(\d+)", name)
    ]


def _safe_child(root: str | Path, name: str) -> Path | None:
    if not name or "/" in name or "\\" in name or name in {".", ".."}:
        return None
    root_path = Path(root).resolve()
    candidate = (root_path / name).resolve()
    try:
        candidate.relative_to(root_path)
    except ValueError:
        return None
    return candidate


def _clean_cv_env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("OPENCV_OPENCL_DEVICE", "disabled")
    return env


def _find_binary(name: str) -> str | None:
    project_root = Path.cwd()
    candidates = [
        project_root / "build" / "linux" / "x86_64" / "release" / name,
        project_root / "build" / "linux" / "x86_64" / "debug" / name,
        project_root / "build" / "linux" / "arm64" / "release" / name,
        project_root / "build" / name,
    ]
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    found = shutil.which(name)
    if found:
        return found
    return None


# ---------------------------------------------------------------------------
# Pure-Python SO(3) & mounting angle utilities (matches C++ hand_eye_calibrator)
# ---------------------------------------------------------------------------

_NOMINAL_R_BC = (
    (0.0, 0.0, 1.0),
    (-1.0, 0.0, 0.0),
    (0.0, -1.0, 0.0),
)


def _mat3_mul(a, b):
    return [
        [
            sum(a[r][k] * b[k][c] for k in range(3))
            for c in range(3)
        ]
        for r in range(3)
    ]


def _mat3_transpose(m):
    return [[m[c][r] for c in range(3)] for r in range(3)]


def _mat3_det(m) -> float:
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def _check_so3(matrix) -> tuple[bool, float, float]:
    if (
        not isinstance(matrix, list)
        or len(matrix) != 3
        or any(not isinstance(row, list) or len(row) != 3 for row in matrix)
    ):
        return False, float("inf"), 0.0
    try:
        m = [[float(v) for v in row] for row in matrix]
    except (TypeError, ValueError):
        return False, float("inf"), 0.0
    if any(not math.isfinite(v) for row in m for v in row):
        return False, float("inf"), 0.0
    mtm = _mat3_mul(_mat3_transpose(m), m)
    err_sq = 0.0
    for r in range(3):
        for c in range(3):
            target = 1.0 if r == c else 0.0
            diff = mtm[r][c] - target
            err_sq += diff * diff
    ortho_err = math.sqrt(err_sq)
    det = _mat3_det(m)
    ok = ortho_err <= 1e-3 and abs(det - 1.0) <= 1e-3
    return ok, ortho_err, det


def compose_barrel_camera_rotation(
    roll_deg: float, pitch_deg: float, yaw_deg: float
) -> list[list[float]]:
    rx = math.radians(roll_deg)
    ry = math.radians(pitch_deg)
    rz = math.radians(yaw_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]]
    Ry = [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]]
    Rz = [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]]
    R_off = _mat3_mul(_mat3_mul(Rz, Ry), Rx)
    return _mat3_mul(R_off, _NOMINAL_R_BC)


def decompose_barrel_camera_offset_deg(rotation: list[list[float]]) -> list[float]:
    R_off = _mat3_mul(rotation, _mat3_transpose(_NOMINAL_R_BC))
    sin_pitch = max(-1.0, min(1.0, -R_off[2][0]))
    pitch = math.asin(sin_pitch)
    roll = math.atan2(R_off[2][1], R_off[2][2])
    yaw = math.atan2(R_off[1][0], R_off[0][0])
    return [math.degrees(roll), math.degrees(pitch), math.degrees(yaw)]


# ---------------------------------------------------------------------------
# Comment-preserving surgical YAML updates for config/camera_config.yaml
# ---------------------------------------------------------------------------


def _atomic_write_with_backup(path: Path, text: str) -> None:
    if path.is_file():
        backup = path.with_suffix(path.suffix + ".bak")
        shutil.copy2(path, backup)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _format_num(value: float) -> str:
    if abs(value) == 0.0:
        return "0"
    return repr(float(value))


def _replace_yaml_block(
    text: str, key: str, replacement_lines: list[str], indent: str = "  "
) -> tuple[str, bool]:
    """Replace an indented YAML key and its nested block while keeping surrounding comments."""
    lines = text.splitlines(keepends=True)
    header_re = re.compile(rf"^{re.escape(indent)}{re.escape(key)}:\s*(?:#.*)?$|^{re.escape(indent)}{re.escape(key)}:\s+.*$")
    start_idx = None
    for idx, line in enumerate(lines):
        if header_re.match(line.rstrip("\r\n")):
            start_idx = idx
            break
    if start_idx is None:
        return text, False

    end_idx = start_idx + 1
    base_len = len(indent)
    while end_idx < len(lines):
        raw = lines[end_idx]
        stripped = raw.strip()
        if not stripped:
            break
        # Stop at comments aligned with base indent or less, or next sibling key.
        lead = len(raw) - len(raw.lstrip(" "))
        if lead <= base_len:
            break
        end_idx += 1

    new_chunk = [line + "\n" for line in replacement_lines]
    updated = lines[:start_idx] + new_chunk + lines[end_idx:]
    return "".join(updated), True


def _apply_intrinsics_to_camera_yaml(camera_yaml: Path, calib: dict) -> None:
    width = int(calib["image_width"])
    height = int(calib["image_height"])
    km = calib["camera_matrix"]
    dc = calib["distortion_coefficients"]
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    if not isinstance(km, list) or len(km) != 3 or any(len(r) != 3 for r in km):
        raise ValueError("camera_matrix must be 3x3")
    if not isinstance(dc, list) or len(dc) not in {4, 5, 8, 12, 14}:
        raise ValueError("distortion_coefficients length must be 4/5/8/12/14")

    if camera_yaml.is_file():
        text = camera_yaml.read_text(encoding="utf-8")
    else:
        text = "calibration:\n"

    if not re.search(r"^calibration:\s*$", text, re.M):
        if text and not text.endswith("\n"):
            text += "\n"
        text += "\ncalibration:\n"

    w_lines = [f"  image_width: {width}"]
    h_lines = [f"  image_height: {height}"]
    km_lines = ["  camera_matrix:"] + [
        f"    - [{', '.join(_format_num(float(v)) for v in row)}]" for row in km
    ]
    dc_lines = [
        f"  distortion_coefficients: [{', '.join(_format_num(float(v)) for v in dc)}]"
    ]

    for key, repl in [
        ("image_width", w_lines),
        ("image_height", h_lines),
        ("camera_matrix", km_lines),
        ("distortion_coefficients", dc_lines),
    ]:
        text, replaced = _replace_yaml_block(text, key, repl, indent="  ")
        if not replaced:
            # Insert immediately after `calibration:` header.
            text = re.sub(
                r"^(calibration:\s*\r?\n)",
                lambda m: m.group(1) + "\n".join(repl) + "\n",
                text,
                count=1,
                flags=re.M,
            )

    # Sanity parse with PyYAML before committing.
    parsed = yaml.safe_load(text)
    if not isinstance(parsed, dict) or "calibration" not in parsed:
        raise ValueError("resulting YAML is invalid")
    _atomic_write_with_backup(camera_yaml, text)


def _apply_extrinsics_to_camera_yaml(
    camera_yaml: Path, rotation: list[list[float]], translation: list[float]
) -> None:
    ok, ortho_err, det = _check_so3(rotation)
    if not ok:
        raise ValueError(
            f"rotation is not valid SO(3) (ortho_err={ortho_err:.4g}, det={det:.4g})"
        )
    if (
        not isinstance(translation, list)
        or len(translation) != 3
        or any(not math.isfinite(float(v)) for v in translation)
    ):
        raise ValueError("translation must be 3 finite numbers (meters)")

    if camera_yaml.is_file():
        text = camera_yaml.read_text(encoding="utf-8")
    else:
        text = "calibration:\n"

    if not re.search(r"^calibration:\s*$", text, re.M):
        if text and not text.endswith("\n"):
            text += "\n"
        text += "\ncalibration:\n"

    ext_lines = [
        "  T_barrel_camera:",
        "    rotation:",
    ] + [
        f"      - [{', '.join(f'{float(v):.10g}' for v in row)}]" for row in rotation
    ] + [
        f"    translation: [{', '.join(f'{float(v):.8g}' for v in translation)}]"
    ]

    text, replaced = _replace_yaml_block(text, "T_barrel_camera", ext_lines, indent="  ")
    if not replaced:
        if text and not text.endswith("\n"):
            text += "\n"
        text += "\n".join(ext_lines) + "\n"

    parsed = yaml.safe_load(text)
    if not isinstance(parsed, dict) or "calibration" not in parsed:
        raise ValueError("resulting YAML is invalid")
    _atomic_write_with_backup(camera_yaml, text)


def _apply_camera_params_to_yaml(
    camera_yaml: Path, exposure_ms: float | None, gain: float | None
) -> None:
    if exposure_ms is not None and (not math.isfinite(exposure_ms) or exposure_ms <= 0.0 or exposure_ms > 500.0):
        raise ValueError("exposure_ms 必须在 (0, 500] 之间")
    if gain is not None and (not math.isfinite(gain) or gain < 0.0 or gain > 48.0):
        raise ValueError("gain 必须在 [0, 48] 之间")
    if not camera_yaml.is_file():
        raise ValueError(f"配置文件不存在: {camera_yaml}")

    text = camera_yaml.read_text(encoding="utf-8")
    if exposure_ms is not None:
        text, replaced = _replace_yaml_block(
            text, "exposure_ms", [f"exposure_ms: {round(exposure_ms, 4):g}"], indent=""
        )
        if not replaced:
            text = f"exposure_ms: {round(exposure_ms, 4):g}\n" + text
    if gain is not None:
        text, replaced = _replace_yaml_block(
            text, "gain", [f"gain: {round(gain, 4):g}"], indent=""
        )
        if not replaced:
            text = f"gain: {round(gain, 4):g}\n" + text

    parsed = yaml.safe_load(text)
    if not isinstance(parsed, dict):
        raise ValueError("生成的 camera_config.yaml 无效")
    _atomic_write_with_backup(camera_yaml, text)


def _calib_ipc_paths() -> tuple[str, str, str]:
    return (
        CALIB_IPC_PREFIX + "_frame",
        CALIB_IPC_PREFIX + "_log.json",
        CALIB_IPC_PREFIX + "_cmd.json",
    )


def _write_calib_cmd_atomic(cmd: dict) -> None:
    _, _, cmd_path = _calib_ipc_paths()
    tmp = cmd_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(cmd, handle, ensure_ascii=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, cmd_path)


def _read_calib_log_capture() -> dict:
    _, log_path, _ = _calib_ipc_paths()
    try:
        with open(log_path, "r", encoding="utf-8") as handle:
            doc = json.load(handle)
        if isinstance(doc, dict) and isinstance(doc.get("capture"), dict):
            return doc["capture"]
    except (OSError, ValueError, TypeError):
        pass
    return {}


def _read_calib_shm_jpeg() -> bytes | None:
    frame_path, _, _ = _calib_ipc_paths()
    try:
        fd = os.open(frame_path, os.O_RDONLY)
    except OSError:
        return None
    try:
        size = os.fstat(fd).st_size
        if size < 8:
            return None
        map_len = min(size, CALIB_FRAME_MAP_SIZE)
        with mmap.mmap(fd, map_len, access=mmap.ACCESS_READ) as mm:
            mm.seek(0)
            length = struct.unpack("<I", mm.read(4))[0]
            if length == 0 or length > map_len - 4:
                return None
            return mm.read(length)
    except (OSError, ValueError, struct.error):
        return None
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _read_camera_config_state() -> dict:
    path = Path(CAMERA_YAML_PATH)
    state: dict = {
        "path": str(path),
        "exists": path.is_file(),
        "camera_name": None,
        "exposure_ms": None,
        "gain": None,
        "calibration": None,
        "extrinsics_health": None,
    }
    if not path.is_file():
        return state
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception as error:  # noqa: BLE001
        state["error"] = str(error)
        return state

    state["camera_name"] = doc.get("camera_name")
    state["exposure_ms"] = doc.get("exposure_ms")
    state["gain"] = doc.get("gain")
    calib = doc.get("calibration")
    if isinstance(calib, dict):
        state["calibration"] = calib
        tbc = calib.get("T_barrel_camera")
        if isinstance(tbc, dict) and "rotation" in tbc:
            rot = tbc.get("rotation")
            ok, ortho_err, det = _check_so3(rot)
            rpy_deg = decompose_barrel_camera_offset_deg(rot) if ok else [0.0, 0.0, 0.0]
            state["extrinsics_health"] = {
                "valid": ok,
                "orthogonality_error": ortho_err,
                "determinant": det,
                "install_rpy_deg": [round(v, 4) for v in rpy_deg],
            }
    return state


def _list_session_images(directory: Path) -> list[str]:
    if not directory.is_dir():
        return []
    names = [
        item.name
        for item in directory.iterdir()
        if item.is_file() and item.suffix.lower() in _IMAGE_EXTS
    ]
    names.sort(key=_natural_key)
    return names


def _capture_status_payload() -> dict:
    global _capture_proc, _capture_session
    with _capture_lock:
        running = _capture_proc is not None and _capture_proc.poll() is None
        if _capture_proc is not None and not running:
            _capture_proc = None
        cmd_copy = dict(_capture_cmd_state)
        session = _capture_session
        started_at = _capture_started_at
        logs = list(_capture_logs[-30:])

    live = _read_calib_log_capture() if running else {}
    if live.get("session"):
        session = str(live["session"])
        with _capture_lock:
            _capture_session = session

    saved = int(live.get("saved_count", 0)) if "saved_count" in live else 0
    last_saved = str(live.get("last_saved", "")) if "last_saved" in live else ""
    if session:
        session_dir = _safe_child(CALIB_IMAGES_ROOT, session)
        if session_dir and session_dir.is_dir():
            imgs = _list_session_images(session_dir)
            if not running or len(imgs) > saved:
                saved = len(imgs)
            if not last_saved and imgs:
                last_saved = imgs[-1]

    return {
        "running": running,
        "session": session,
        "mode": str(live.get("mode", cmd_copy["mode"])),
        "auto_paused": bool(live.get("auto_paused", cmd_copy["auto_paused"])),
        "fps": float(live.get("fps", cmd_copy["fps"])),
        "exposure_ms": float(live.get("exposure_ms", cmd_copy["exposure_ms"])),
        "gain": float(live.get("gain", cmd_copy["gain"])),
        "exposure_supported": bool(live.get("exposure_supported", True)),
        "saved_count": saved,
        "last_saved": last_saved,
        "snap_seq": int(cmd_copy.get("snap_seq", 0)),
        "snap_seq_ack": int(live.get("snap_seq_ack", 0)),
        "frame_width": int(live.get("frame_width", 0)),
        "frame_height": int(live.get("frame_height", 0)),
        "camera_fps": float(live.get("camera_fps", 0.0)),
        "captured_frames": int(live.get("captured_frames", 0)),
        "started_at": started_at,
        "logs": logs,
    }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@calibration_bp.route("/calibration")
def calibration_page():
    return render_template("calibration.html")


@calibration_bp.route("/api/calibration/state")
def api_calibration_state():
    with _jobs_lock:
        active_job = dict(_jobs[_active_job_id]) if _active_job_id and _active_job_id in _jobs else None
    return _no_store_json({
        "camera_config": _read_camera_config_state(),
        "binaries": {
            "camera_calibrator": _find_binary("camera_calibrator"),
            "hand_eye_calibrator": _find_binary("hand_eye_calibrator"),
            "camera_capture": _find_binary("camera_capture"),
        },
        "capture": _capture_status_payload(),
        "active_job": active_job,
        "images_root": CALIB_IMAGES_ROOT,
        "results_root": CALIB_RESULTS_ROOT,
    })


@calibration_bp.route("/api/calibration/sessions")
def api_list_sessions():
    root = Path(CALIB_IMAGES_ROOT)
    sessions = []
    if root.is_dir():
        for entry in sorted(root.iterdir(), key=lambda p: p.name, reverse=True):
            if not entry.is_dir():
                continue
            images = _list_session_images(entry)
            sessions.append({
                "name": entry.name,
                "image_count": len(images),
                "preview": images[0] if images else None,
                "has_poses": (entry / "poses.txt").is_file(),
                "mtime": entry.stat().st_mtime,
            })
    return _no_store_json({"sessions": sessions})


@calibration_bp.route("/api/calibration/sessions/upload", methods=["POST"])
def api_upload_session():
    session_name = (request.form.get("session") or "").strip()
    if not session_name:
        session_name = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + "_upload"
    if not re.match(r"^[A-Za-z0-9._-]+$", session_name):
        return _no_store_json({"error": "会话名称仅允许字母、数字、点、下划线和短横线"}, 400)

    root = Path(CALIB_IMAGES_ROOT)
    root.mkdir(parents=True, exist_ok=True)
    target_dir = _safe_child(root, session_name)
    if target_dir is None:
        return _no_store_json({"error": "非法会话名称"}, 400)
    target_dir.mkdir(parents=True, exist_ok=True)

    files = request.files.getlist("files")
    if not files:
        return _no_store_json({"error": "未收到任何文件"}, 400)

    saved = []
    skipped = []
    for storage in files:
        raw_name = os.path.basename(storage.filename or "").strip()
        if not raw_name:
            continue
        ext = Path(raw_name).suffix.lower()
        if ext not in _IMAGE_EXTS and raw_name != "poses.txt":
            skipped.append(raw_name)
            continue
        dest = _safe_child(target_dir, raw_name)
        if dest is None:
            skipped.append(raw_name)
            continue
        storage.save(str(dest))
        saved.append(raw_name)

    if not saved:
        return _no_store_json(
            {"error": "没有保存任何有效 PNG/JPG 或 poses.txt 文件", "skipped": skipped},
            400,
        )
    return _no_store_json({
        "ok": True,
        "session": session_name,
        "saved_count": len(saved),
        "saved": saved[:20],
        "skipped": skipped,
    })


@calibration_bp.route("/api/calibration/sessions/<session>/images")
def api_session_images(session: str):
    session_dir = _safe_child(CALIB_IMAGES_ROOT, session)
    if session_dir is None or not session_dir.is_dir():
        return _no_store_json({"error": "会话不存在"}, 404)
    images = _list_session_images(session_dir)
    return _no_store_json({
        "session": session,
        "images": images,
        "has_poses": (session_dir / "poses.txt").is_file(),
    })


@calibration_bp.route("/api/calibration/sessions/<session>/image/<filename>")
def api_session_image(session: str, filename: str):
    session_dir = _safe_child(CALIB_IMAGES_ROOT, session)
    if session_dir is None:
        return _no_store_json({"error": "非法会话"}, 400)
    image_path = _safe_child(session_dir, filename)
    if image_path is None or not image_path.is_file():
        return _no_store_json({"error": "图像不存在"}, 404)
    response = send_file(str(image_path))
    response.headers["Cache-Control"] = "no-store, max-age=0"
    return response


@calibration_bp.route("/api/calibration/sessions/<session>/image/<filename>", methods=["DELETE"])
def api_delete_session_image(session: str, filename: str):
    session_dir = _safe_child(CALIB_IMAGES_ROOT, session)
    if session_dir is None:
        return _no_store_json({"error": "非法会话"}, 400)
    image_path = _safe_child(session_dir, filename)
    if image_path is None or not image_path.is_file():
        return _no_store_json({"error": "图像不存在"}, 404)
    if image_path.suffix.lower() not in _IMAGE_EXTS:
        return _no_store_json({"error": "仅允许删除图像文件"}, 400)
    image_path.unlink()
    return _no_store_json({"ok": True, "deleted": filename})


@calibration_bp.route("/api/calibration/sessions/<session>/scan", methods=["POST"])
def api_scan_session(session: str):
    session_dir = _safe_child(CALIB_IMAGES_ROOT, session)
    if session_dir is None or not session_dir.is_dir():
        return _no_store_json({"error": "会话不存在"}, 404)
    binary = _find_binary("camera_calibrator")
    if not binary:
        return _no_store_json(
            {"error": "未找到 camera_calibrator 可执行文件，请先运行 xmake build camera_calibrator"},
            500,
        )

    payload = request.get_json(silent=True) or {}
    pattern = str(payload.get("pattern", "checkerboard"))
    cols = int(payload.get("cols", 11))
    rows = int(payload.get("rows", 8))
    square_size = float(payload.get("square_size", 15.0))
    max_sharpness = float(payload.get("max_sharpness", 5.0))
    min_contrast = float(payload.get("min_contrast", 30.0))
    min_area = float(payload.get("min_area", 0.005))

    cmd = [
        binary,
        str(session_dir),
        f"--pattern={pattern}",
        f"--cols={cols}",
        f"--rows={rows}",
        f"--square-size={square_size}",
        f"--max-sharpness={max_sharpness}",
        f"--min-contrast={min_contrast}",
        f"--min-area={min_area}",
        "--scan-only=true",
    ]
    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
            env=_clean_cv_env(),
        )
    except subprocess.TimeoutExpired:
        return _no_store_json({"error": "扫描超时"}, 504)
    except OSError as error:
        return _no_store_json({"error": str(error)}, 500)

    if completed.returncode != 0:
        return _no_store_json(
            {"error": completed.stderr.strip() or completed.stdout.strip() or "扫描失败"},
            400,
        )
    try:
        parsed = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        return _no_store_json({"error": f"解析扫描输出失败: {error}"}, 500)
    return _no_store_json({"ok": True, "session": session, "scan": parsed})


@calibration_bp.route("/api/calibration/capture/status")
def api_capture_status():
    return _no_store_json({"capture": _capture_status_payload()})


@calibration_bp.route("/api/calibration/capture/frame")
def api_capture_frame():
    jpeg = _read_calib_shm_jpeg()
    if not jpeg:
        return _no_store_json({"error": "当前无可用相机预览帧"}, 404)
    response = Response(jpeg, mimetype="image/jpeg")
    response.headers["Cache-Control"] = "no-store, max-age=0"
    return response


@calibration_bp.route("/api/calibration/capture/stream")
def api_capture_stream():
    def generate():
        last_bytes = None
        while True:
            with _capture_lock:
                running = _capture_proc is not None and _capture_proc.poll() is None
            jpeg = _read_calib_shm_jpeg()
            if jpeg and jpeg != last_bytes:
                last_bytes = jpeg
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(jpeg)).encode("ascii") + b"\r\n\r\n"
                    + jpeg + b"\r\n"
                )
            elif not running:
                break
            time.sleep(0.04)

    response = Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )
    response.headers["Cache-Control"] = "no-store, max-age=0"
    response.headers["X-Accel-Buffering"] = "no"
    return response


@calibration_bp.route("/api/calibration/capture/start", methods=["POST"])
def api_capture_start():
    global _capture_proc, _capture_session, _capture_started_at
    binary = _find_binary("camera_capture")
    if not binary:
        return _no_store_json(
            {"error": "未找到 camera_capture 可执行文件，请先运行 xmake build camera_capture"},
            500,
        )
    payload = request.get_json(silent=True) or {}
    cfg_state = _read_camera_config_state()
    default_exp = float(cfg_state.get("exposure_ms") or 1.0)
    default_gain = float(cfg_state.get("gain") if cfg_state.get("gain") is not None else 10.0)

    mode = str(payload.get("mode", "manual")).strip().lower()
    if mode not in {"manual", "auto"}:
        return _no_store_json({"error": "mode 必须为 manual 或 auto"}, 400)
    try:
        fps = float(payload.get("fps", 1.0))
        exposure_ms = float(payload.get("exposure_ms", default_exp))
        gain = float(payload.get("gain", default_gain))
    except (TypeError, ValueError):
        return _no_store_json({"error": "无效的采图参数"}, 400)
    if not math.isfinite(fps) or fps <= 0.0 or fps > 30.0:
        return _no_store_json({"error": "fps 必须在 (0, 30] 之间"}, 400)
    if not math.isfinite(exposure_ms) or exposure_ms <= 0.0 or exposure_ms > 500.0:
        return _no_store_json({"error": "曝光时间 exposure_ms 必须在 (0, 500] ms 之间"}, 400)
    if not math.isfinite(gain) or gain < 0.0 or gain > 48.0:
        return _no_store_json({"error": "增益 gain 必须在 [0, 48] dB 之间"}, 400)

    with _capture_lock:
        if _capture_proc is not None and _capture_proc.poll() is None:
            return _no_store_json({"error": "相机预览/采图进程已在运行中"}, 409)
        root = Path(CALIB_IMAGES_ROOT)
        root.mkdir(parents=True, exist_ok=True)
        before = {p.name for p in root.iterdir() if p.is_dir()}
        _capture_logs.clear()

        # Reset IPC command file before spawning.
        _capture_cmd_state.update({
            "mode": mode,
            "auto_paused": False,
            "fps": fps,
            "exposure_ms": exposure_ms,
            "gain": gain,
            "snap_seq": 0,
            "stop": False,
        })
        try:
            _write_calib_cmd_atomic(_capture_cmd_state)
        except OSError as error:
            return _no_store_json({"error": f"初始化控制通道失败: {error}"}, 500)

        cmd = [
            binary,
            CAMERA_YAML_PATH,
            f"--output-dir={CALIB_IMAGES_ROOT}",
            f"--mode={mode}",
            f"--fps={fps}",
            "--headless=true",
            f"--web-ipc={CALIB_IPC_PREFIX}",
            f"--exposure-ms={exposure_ms}",
            f"--gain={gain}",
        ]
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=_clean_cv_env(),
            )
        except OSError as error:
            return _no_store_json({"error": str(error)}, 500)
        _capture_proc = proc
        _capture_started_at = time.time()
        _capture_session = None

    def _watch_capture(proc_ref: subprocess.Popen, before_dirs: set[str]):
        global _capture_session
        assert proc_ref.stdout is not None
        for line in proc_ref.stdout:
            text = line.rstrip("\r\n")
            match = re.search(r"session=([^\s]+)", text)
            with _capture_lock:
                _capture_logs.append(text)
                if len(_capture_logs) > 100:
                    del _capture_logs[:-100]
                if match:
                    _capture_session = match.group(1)
                elif _capture_session is None and Path(CALIB_IMAGES_ROOT).is_dir():
                    after = {p.name for p in Path(CALIB_IMAGES_ROOT).iterdir() if p.is_dir()}
                    diff = sorted(after - before_dirs)
                    if diff:
                        _capture_session = diff[-1]
        proc_ref.wait()

    threading.Thread(target=_watch_capture, args=(proc, before), daemon=True).start()
    time.sleep(0.45)
    with _capture_lock:
        exited = proc.poll() is not None
        if exited:
            _capture_proc = None
            raw_err = _capture_logs[-1] if _capture_logs else f"camera_capture 异常退出 (code={proc.returncode})"
            clean_err = re.sub(r"\x1b\[[0-9;]*m", "", raw_err).strip()
            return _no_store_json(
                {"error": f"打开相机失败：{clean_err}", "capture": _capture_status_payload()},
                500,
            )
        if _capture_session is None and Path(CALIB_IMAGES_ROOT).is_dir():
            after = {p.name for p in Path(CALIB_IMAGES_ROOT).iterdir() if p.is_dir()}
            diff = sorted(after - before)
            if diff:
                _capture_session = diff[-1]
    return _no_store_json({"ok": True, "capture": _capture_status_payload()})


@calibration_bp.route("/api/calibration/capture/control", methods=["POST"])
def api_capture_control():
    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        return _no_store_json({"error": "expected JSON object"}, 400)

    updates: dict = {}
    if "mode" in payload:
        mode = str(payload["mode"]).strip().lower()
        if mode not in {"manual", "auto"}:
            return _no_store_json({"error": "mode 必须为 manual 或 auto"}, 400)
        updates["mode"] = mode
    if "auto_paused" in payload:
        updates["auto_paused"] = bool(payload["auto_paused"])
    if "fps" in payload:
        try:
            fps = float(payload["fps"])
        except (TypeError, ValueError):
            return _no_store_json({"error": "无效的 fps"}, 400)
        if not math.isfinite(fps) or fps <= 0.0 or fps > 30.0:
            return _no_store_json({"error": "fps 必须在 (0, 30] 之间"}, 400)
        updates["fps"] = fps
    if "exposure_ms" in payload:
        try:
            exp = float(payload["exposure_ms"])
        except (TypeError, ValueError):
            return _no_store_json({"error": "无效的 exposure_ms"}, 400)
        if not math.isfinite(exp) or exp <= 0.0 or exp > 500.0:
            return _no_store_json({"error": "曝光时间 exposure_ms 必须在 (0, 500] ms 之间"}, 400)
        updates["exposure_ms"] = exp
    if "gain" in payload:
        try:
            gain = float(payload["gain"])
        except (TypeError, ValueError):
            return _no_store_json({"error": "无效的 gain"}, 400)
        if not math.isfinite(gain) or gain < 0.0 or gain > 48.0:
            return _no_store_json({"error": "增益 gain 必须在 [0, 48] dB 之间"}, 400)
        updates["gain"] = gain

    if not updates:
        return _no_store_json({"error": "没有提供可更新的控制参数"}, 400)

    with _capture_lock:
        _capture_cmd_state.update(updates)
        cmd_snapshot = dict(_capture_cmd_state)
    try:
        _write_calib_cmd_atomic(cmd_snapshot)
    except OSError as error:
        return _no_store_json({"error": str(error)}, 500)
    return _no_store_json({"ok": True, "capture": _capture_status_payload()})


@calibration_bp.route("/api/calibration/capture/snap", methods=["POST"])
def api_capture_snap():
    with _capture_lock:
        running = _capture_proc is not None and _capture_proc.poll() is None
        if not running:
            return _no_store_json({"error": "请先打开相机预览再手动拍照"}, 400)
        _capture_cmd_state["snap_seq"] = int(_capture_cmd_state.get("snap_seq", 0)) + 1
        target_seq = _capture_cmd_state["snap_seq"]
        cmd_snapshot = dict(_capture_cmd_state)

    try:
        _write_calib_cmd_atomic(cmd_snapshot)
    except OSError as error:
        return _no_store_json({"error": str(error)}, 500)

    deadline = time.monotonic() + 1.5
    while time.monotonic() < deadline:
        live = _read_calib_log_capture()
        if int(live.get("snap_seq_ack", 0)) >= target_seq:
            break
        time.sleep(0.03)
    return _no_store_json({"ok": True, "capture": _capture_status_payload()})


@calibration_bp.route("/api/calibration/capture/stop", methods=["POST"])
def api_capture_stop():
    global _capture_proc
    with _capture_lock:
        proc = _capture_proc
        _capture_cmd_state["stop"] = True
        cmd_snapshot = dict(_capture_cmd_state)
    try:
        _write_calib_cmd_atomic(cmd_snapshot)
    except OSError:
        pass

    if proc is not None and proc.poll() is None:
        try:
            proc.wait(timeout=1.5)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
    with _capture_lock:
        _capture_proc = None
        _capture_cmd_state["stop"] = False
    return _no_store_json({"ok": True, "capture": _capture_status_payload()})


@calibration_bp.route("/api/calibration/capture/save-camera-params", methods=["POST"])
def api_save_camera_params():
    payload = request.get_json(silent=True) or {}
    try:
        exp = float(payload["exposure_ms"]) if "exposure_ms" in payload else None
        gain = float(payload["gain"]) if "gain" in payload else None
        _apply_camera_params_to_yaml(Path(CAMERA_YAML_PATH), exp, gain)
    except Exception as error:  # noqa: BLE001
        return _no_store_json({"error": str(error)}, 400)
    return _no_store_json({"ok": True, "camera_config": _read_camera_config_state()})


@calibration_bp.route("/api/calibration/run", methods=["POST"])
def api_run_calibration():
    global _active_job_id
    binary = _find_binary("camera_calibrator")
    if not binary:
        return _no_store_json(
            {"error": "未找到 camera_calibrator 可执行文件，请先运行 xmake build camera_calibrator"},
            500,
        )

    payload = request.get_json(silent=True) or {}
    session = str(payload.get("session", "")).strip()
    session_dir = _safe_child(CALIB_IMAGES_ROOT, session)
    if session_dir is None or not session_dir.is_dir():
        return _no_store_json({"error": f"采图会话不存在: {session}"}, 400)

    try:
        pattern = str(payload.get("pattern", "checkerboard"))
        cols = int(payload.get("cols", 11))
        rows = int(payload.get("rows", 8))
        square_size = float(payload.get("square_size", 15.0))
        max_views = int(payload.get("max_views", 80))
        min_views = int(payload.get("min_views", 20))
        max_sharpness = float(payload.get("max_sharpness", 5.0))
        min_contrast = float(payload.get("min_contrast", 30.0))
        min_area = float(payload.get("min_area", 0.005))
        bootstrap = int(payload.get("bootstrap", 0))
        releasing_object = bool(payload.get("releasing_object", False))
    except (TypeError, ValueError) as error:
        return _no_store_json({"error": f"参数格式错误: {error}"}, 400)

    with _jobs_lock:
        if _active_job_id and _active_job_id in _jobs and _jobs[_active_job_id]["status"] == "running":
            return _no_store_json({"error": "已有标定任务正在运行"}, 409)
        job_id = uuid.uuid4().hex[:12]
        job = {
            "id": job_id,
            "session": session,
            "status": "running",
            "started_at": time.time(),
            "finished_at": None,
            "returncode": None,
            "result_name": None,
            "logs": [],
            "error": None,
        }
        _jobs[job_id] = job
        _active_job_id = job_id

    Path(CALIB_RESULTS_ROOT).mkdir(parents=True, exist_ok=True)
    cmd = [
        binary,
        str(session_dir),
        f"--output-dir={CALIB_RESULTS_ROOT}",
        f"--pattern={pattern}",
        f"--cols={cols}",
        f"--rows={rows}",
        f"--square-size={square_size}",
        f"--max-views={max_views}",
        f"--min-views={min_views}",
        f"--max-sharpness={max_sharpness}",
        f"--min-contrast={min_contrast}",
        f"--min-area={min_area}",
        f"--bootstrap={bootstrap}",
        f"--releasing-object={'true' if releasing_object else 'false'}",
    ]

    def _worker():
        output_name = None
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=_clean_cv_env(),
            )
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.rstrip("\r\n")
                match = re.search(r"output:\s*\"?([^\"]+)\"?$", line)
                if match:
                    output_name = Path(match.group(1).strip()).name
                with _jobs_lock:
                    _jobs[job_id]["logs"].append(line)
                    if output_name:
                        _jobs[job_id]["result_name"] = output_name
            rc = proc.wait()
            with _jobs_lock:
                _jobs[job_id]["returncode"] = rc
                _jobs[job_id]["finished_at"] = time.time()
                # Return code 0 = PASS, 3 = calibration completed with quality FAIL.
                if rc in {0, 3} and output_name:
                    _jobs[job_id]["status"] = "completed"
                else:
                    _jobs[job_id]["status"] = "failed"
                    tail = _jobs[job_id]["logs"][-1] if _jobs[job_id]["logs"] else f"exit code {rc}"
                    _jobs[job_id]["error"] = tail
        except Exception as error:  # noqa: BLE001
            with _jobs_lock:
                _jobs[job_id]["status"] = "failed"
                _jobs[job_id]["finished_at"] = time.time()
                _jobs[job_id]["error"] = str(error)

    threading.Thread(target=_worker, daemon=True).start()
    return _no_store_json({"ok": True, "job_id": job_id, "job": job})


@calibration_bp.route("/api/calibration/jobs/<job_id>")
def api_get_job(job_id: str):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            return _no_store_json({"error": "任务不存在"}, 404)
        snapshot = dict(job)
        snapshot["logs"] = list(job["logs"])
    return _no_store_json({"job": snapshot})


def _load_result_summary(result_dir: Path) -> dict | None:
    report_path = result_dir / "report.yaml"
    calib_path = result_dir / "calibration.yaml"
    if not report_path.is_file() or not calib_path.is_file():
        return None
    try:
        report = yaml.safe_load(report_path.read_text(encoding="utf-8")) or {}
        calib_doc = yaml.safe_load(calib_path.read_text(encoding="utf-8")) or {}
    except Exception:  # noqa: BLE001
        return None
    calib = calib_doc.get("calibration") or {}
    errors = report.get("errors_px") or {}
    counts = report.get("counts") or {}
    km = calib.get("camera_matrix") or [[0, 0, 0], [0, 0, 0], [0, 0, 1]]
    return {
        "name": result_dir.name,
        "input_directory": report.get("input_directory"),
        "model": report.get("model"),
        "quality_passed": bool(report.get("quality_passed")),
        "rms": errors.get("rms"),
        "cv_rms": errors.get("cross_validation_selected"),
        "p95": errors.get("p95_per_view"),
        "max_error": errors.get("max_per_view"),
        "used": counts.get("used"),
        "discovered": counts.get("discovered"),
        "fx": km[0][0] if len(km) > 0 and len(km[0]) > 0 else None,
        "fy": km[1][1] if len(km) > 1 and len(km[1]) > 1 else None,
        "cx": km[0][2] if len(km) > 0 and len(km[0]) > 2 else None,
        "cy": km[1][2] if len(km) > 1 and len(km[1]) > 2 else None,
        "image_width": calib.get("image_width"),
        "image_height": calib.get("image_height"),
        "releasing_object": bool((report.get("releasing_object") or {}).get("enabled", False)),
    }


@calibration_bp.route("/api/calibration/results")
def api_list_results():
    root = Path(CALIB_RESULTS_ROOT)
    results = []
    if root.is_dir():
        for entry in sorted(root.iterdir(), key=lambda p: p.name, reverse=True):
            if not entry.is_dir():
                continue
            summary = _load_result_summary(entry)
            if summary:
                results.append(summary)
    return _no_store_json({"results": results})


@calibration_bp.route("/api/calibration/results/<name>")
def api_get_result(name: str):
    result_dir = _safe_child(CALIB_RESULTS_ROOT, name)
    if result_dir is None or not result_dir.is_dir():
        return _no_store_json({"error": "标定结果不存在"}, 404)
    report_path = result_dir / "report.yaml"
    calib_path = result_dir / "calibration.yaml"
    if not report_path.is_file() or not calib_path.is_file():
        return _no_store_json({"error": "缺少 report.yaml 或 calibration.yaml"}, 404)
    try:
        report = yaml.safe_load(report_path.read_text(encoding="utf-8")) or {}
        calib_doc = yaml.safe_load(calib_path.read_text(encoding="utf-8")) or {}
    except Exception as error:  # noqa: BLE001
        return _no_store_json({"error": str(error)}, 500)

    preview_dir = result_dir / "undistorted_preview"
    previews = _list_session_images(preview_dir) if preview_dir.is_dir() else []
    diagnostics = {
        "coverage": (result_dir / "coverage.png").is_file(),
        "residual_field": (result_dir / "residual_field.png").is_file(),
        "reprojection_errors": (result_dir / "reprojection_errors.png").is_file(),
    }
    input_dir = str(report.get("input_directory") or "")
    input_session = Path(input_dir).name if input_dir else ""
    return _no_store_json({
        "name": name,
        "input_session": input_session,
        "calibration": calib_doc.get("calibration"),
        "report": report,
        "previews": previews,
        "diagnostics": diagnostics,
    })


@calibration_bp.route("/api/calibration/results/<name>/asset/<path:subpath>")
def api_result_asset(name: str, subpath: str):
    result_dir = _safe_child(CALIB_RESULTS_ROOT, name)
    if result_dir is None or not result_dir.is_dir():
        return _no_store_json({"error": "标定结果不存在"}, 404)
    target = (result_dir / subpath).resolve()
    try:
        target.relative_to(result_dir.resolve())
    except ValueError:
        return _no_store_json({"error": "非法路径"}, 400)
    if not target.is_file():
        return _no_store_json({"error": "文件不存在"}, 404)
    response = send_file(str(target))
    response.headers["Cache-Control"] = "no-store, max-age=0"
    return response


@calibration_bp.route("/api/calibration/apply", methods=["POST"])
def api_apply_calibration():
    payload = request.get_json(silent=True) or {}
    result_name = str(payload.get("result", "")).strip()
    result_dir = _safe_child(CALIB_RESULTS_ROOT, result_name)
    if result_dir is None or not result_dir.is_dir():
        return _no_store_json({"error": "指定的标定结果不存在"}, 404)
    calib_path = result_dir / "calibration.yaml"
    if not calib_path.is_file():
        return _no_store_json({"error": "缺少 calibration.yaml"}, 404)

    try:
        calib_doc = yaml.safe_load(calib_path.read_text(encoding="utf-8")) or {}
        calib = calib_doc.get("calibration")
        if not isinstance(calib, dict):
            raise ValueError("calibration.yaml 缺少 calibration 节点")
        _apply_intrinsics_to_camera_yaml(Path(CAMERA_YAML_PATH), calib)
    except Exception as error:  # noqa: BLE001
        return _no_store_json({"error": str(error)}, 400)

    return _no_store_json({
        "ok": True,
        "applied": result_name,
        "camera_config": _read_camera_config_state(),
    })


@calibration_bp.route("/api/calibration/extrinsics/compose", methods=["POST"])
def api_extrinsics_compose():
    payload = request.get_json(silent=True) or {}
    try:
        roll = float(payload.get("roll_deg", 0.0))
        pitch = float(payload.get("pitch_deg", 0.0))
        yaw = float(payload.get("yaw_deg", 0.0))
        translation = [float(v) for v in payload.get("translation", [0.0, 0.0, 0.0])]
    except (TypeError, ValueError) as error:
        return _no_store_json({"error": str(error)}, 400)
    if len(translation) != 3 or any(not math.isfinite(v) for v in [roll, pitch, yaw] + translation):
        return _no_store_json({"error": "角度与平移必须是有限数值"}, 400)
    rotation = compose_barrel_camera_rotation(roll, pitch, yaw)
    ok, ortho_err, det = _check_so3(rotation)
    return _no_store_json({
        "ok": ok,
        "rotation": rotation,
        "translation": translation,
        "orthogonality_error": ortho_err,
        "determinant": det,
    })


@calibration_bp.route("/api/calibration/extrinsics/handeye", methods=["POST"])
def api_run_hand_eye():
    binary = _find_binary("hand_eye_calibrator")
    if not binary:
        return _no_store_json(
            {"error": "未找到 hand_eye_calibrator 可执行文件，请先运行 xmake build hand_eye_calibrator"},
            500,
        )
    payload = request.get_json(silent=True) or {}
    session = str(payload.get("session", "")).strip()
    session_dir = _safe_child(CALIB_IMAGES_ROOT, session)
    if session_dir is None or not session_dir.is_dir():
        return _no_store_json({"error": f"会话不存在: {session}"}, 400)
    if not (session_dir / "poses.txt").is_file():
        return _no_store_json(
            {"error": "该会话缺少 poses.txt（每行格式: filename qw qx qy qz [tx ty tz]）"},
            400,
        )

    pattern = str(payload.get("pattern", "checkerboard"))
    cols = int(payload.get("cols", 11))
    rows = int(payload.get("rows", 8))
    square_size = float(payload.get("square_size", 15.0))
    min_views = int(payload.get("min_views", 8))
    method = str(payload.get("method", "auto"))

    cmd = [
        binary,
        str(session_dir),
        f"--camera-yaml={CAMERA_YAML_PATH}",
        f"--pattern={pattern}",
        f"--cols={cols}",
        f"--rows={rows}",
        f"--square-size={square_size}",
        f"--min-views={min_views}",
        f"--method={method}",
        "--json=true",
    ]
    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
            env=_clean_cv_env(),
        )
    except subprocess.TimeoutExpired:
        return _no_store_json({"error": "手眼标定超时"}, 504)
    except OSError as error:
        return _no_store_json({"error": str(error)}, 500)

    if completed.returncode != 0:
        return _no_store_json(
            {"error": completed.stderr.strip() or completed.stdout.strip() or "手眼标定失败"},
            400,
        )
    try:
        parsed = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        return _no_store_json({"error": f"解析手眼标定结果失败: {error}"}, 500)
    return _no_store_json({"ok": True, "result": parsed})


@calibration_bp.route("/api/calibration/extrinsics/save", methods=["POST"])
def api_save_extrinsics():
    payload = request.get_json(silent=True) or {}
    try:
        if "rotation" in payload and payload["rotation"] is not None:
            rotation = [[float(v) for v in row] for row in payload["rotation"]]
        else:
            rotation = compose_barrel_camera_rotation(
                float(payload.get("roll_deg", 0.0)),
                float(payload.get("pitch_deg", 0.0)),
                float(payload.get("yaw_deg", 0.0)),
            )
        translation = [float(v) for v in payload["translation"]]
        _apply_extrinsics_to_camera_yaml(Path(CAMERA_YAML_PATH), rotation, translation)
    except Exception as error:  # noqa: BLE001
        return _no_store_json({"error": str(error)}, 400)

    return _no_store_json({
        "ok": True,
        "camera_config": _read_camera_config_state(),
    })
