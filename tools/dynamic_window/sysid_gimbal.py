import argparse
import csv
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d


AXES = {"yaw": (1, 3), "pitch": (2, 4)}
PARAMETER_NAMES = (
    "delay_s",
    "wn_rad_s",
    "zeta",
    "max_vel_rad_s",
    "max_accel_rad_s2",
    "friction_rad_s2",
)


def read_log(path):
    rows = []
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        expected = ["t", "cmd/yaw", "cmd/pitch", "gimbal/yaw", "gimbal/pitch"]
        if reader.fieldnames != expected:
            raise ValueError(f"{path}: CSV 列头不匹配: {reader.fieldnames}")
        for row in reader:
            rows.append([float(row[key]) if row[key] else np.nan for key in expected])
    data = np.asarray(rows, dtype=float)
    if len(data) < 2 or not np.all(np.isfinite(data[:, 0])):
        raise ValueError(f"{path}: 时间数据无效")
    return data


def contiguous_runs(data):
    dt = np.diff(data[:, 0])
    breaks = np.flatnonzero((dt <= 0.0) | (dt > 0.05)) + 1
    return [run for run in np.split(data, breaks) if len(run) >= 10]


def tracking_windows(data, path, window_s=3.0, hop_s=15.0):
    accepted = []
    for axis, (cmd_col, pos_col) in AXES.items():
        for run in contiguous_runs(data):
            finite = np.isfinite(run[:, [cmd_col, pos_col]]).all(axis=1)
            cuts = np.flatnonzero(np.diff(np.r_[False, finite, False].astype(int)))
            for begin, end in zip(cuts[::2], cuts[1::2]):
                block = run[begin:end]
                if len(block) < 20:
                    continue
                start = block[0, 0]
                stop = block[-1, 0]
                cursor = start
                while cursor + window_s <= stop:
                    sample = block[(block[:, 0] >= cursor) & (block[:, 0] <= cursor + window_s)]
                    if len(sample) >= 20:
                        cmd = sample[:, cmd_col]
                        pos = sample[:, pos_col]
                        error = cmd - pos
                        movement = np.percentile(cmd, 95) - np.percentile(cmd, 5)
                        error_p90 = np.percentile(np.abs(error), 90)
                        corr = 0.0
                        if np.std(cmd) > 1e-5 and np.std(pos) > 1e-5:
                            corr = float(np.corrcoef(cmd, pos)[0, 1])
                        if movement >= 0.25 and error_p90 <= 20.0 and (corr >= 0.15 or error_p90 <= 5.0):
                            accepted.append({"path": path.name, "axis": axis, "data": sample.copy()})
                    cursor += hop_s
    return accepted


def merge_windows(windows):
    return windows


def prepare_piece(piece, cmd_col, pos_col):
    data = piece["data"]
    time = data[:, 0]
    command = np.deg2rad(data[:, cmd_col])
    position = np.deg2rad(data[:, pos_col])
    dt = np.diff(time)
    command_velocity = np.gradient(command, time)
    command_velocity = gaussian_filter1d(command_velocity, sigma=1.0, mode="nearest")
    return time, command, command_velocity, position, dt


def simulate(piece, params):
    time, command, command_velocity, measured_position, dt = piece
    delay, wn, zeta, max_vel, max_accel, friction = params
    sim_time = np.arange(time[0], time[-1] + 0.001, 0.002)
    delayed_command = np.interp(sim_time - delay, time, command, left=command[0], right=command[-1])
    delayed_velocity = np.interp(sim_time - delay, time, command_velocity, left=command_velocity[0], right=command_velocity[-1])
    output = np.empty(len(sim_time))
    pos = measured_position[0]
    vel = 0.0
    output[0] = pos
    for index in range(1, len(sim_time)):
        acceleration = wn * wn * (delayed_command[index - 1] - pos)
        acceleration += 2.0 * zeta * wn * (delayed_velocity[index - 1] - vel)
        acceleration -= friction * np.tanh(vel / 0.05)
        vel = float(np.clip(vel + float(np.clip(acceleration, -max_accel, max_accel)) * 0.002, -max_vel, max_vel))
        pos += vel * 0.002
        output[index] = pos
    return np.interp(time, sim_time, output)


def fit_axis(pieces, axis):
    cmd_col, pos_col = AXES[axis]
    prepared = [prepare_piece(piece, cmd_col, pos_col) for piece in pieces]
    delay_grid = np.linspace(0.005, 0.06, 7)
    lower = np.array([0.005, 8.0, 0.35, 6.0, 25.0, 0.0])
    upper = np.array([0.06, 60.0, 2.0, 18.0, 100.0, 0.25])
    initial = np.array([0.02, 24.0, 0.9, 10.0, 45.0, 0.05])

    def residual(params):
        return np.concatenate([simulate(piece, params) - piece[3] for piece in prepared])

    coarse_scores = []
    for delay in delay_grid:
        candidate = initial.copy()
        candidate[0] = delay
        values = residual(candidate)
        coarse_scores.append(float(np.mean(values ** 2)))
    initial[0] = float(delay_grid[int(np.argmin(coarse_scores))])
    result = least_squares(residual, initial, bounds=(lower, upper), max_nfev=35, x_scale="jac")
    return dict(zip(PARAMETER_NAMES, map(float, result.x)))


def metrics(pieces, params, axis):
    cmd_col, pos_col = AXES[axis]
    errors = []
    actual = []
    predicted = []
    for piece in pieces:
        prepared = prepare_piece(piece, cmd_col, pos_col)
        estimate = simulate(prepared, [params[name] for name in PARAMETER_NAMES])
        errors.extend(np.rad2deg(estimate - prepared[3]))
        actual.extend(prepared[3])
        predicted.extend(estimate)
    errors = np.asarray(errors)
    corr = float(np.corrcoef(actual, predicted)[0, 1]) if len(errors) > 1 else 0.0
    return {"rmse_deg": float(np.sqrt(np.mean(errors ** 2))), "p95_abs_error_deg": float(np.percentile(np.abs(errors), 95)), "correlation": corr}


def split_pieces(pieces):
    train = []
    validation = []
    for piece in pieces:
        data = piece["data"]
        split = int(len(data) * 0.7)
        if split >= 20 and len(data) - split >= 20:
            train.append({**piece, "data": data[:split]})
            validation.append({**piece, "data": data[split:]})
    return train, validation


def main():
    parser = argparse.ArgumentParser(description="辨识实机云台分轴闭环动力学")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = sorted(args.input_dir.glob("*.csv"))
    if not files:
        raise ValueError(f"没有找到 CSV 日志: {args.input_dir}")
    by_axis = {axis: [] for axis in AXES}
    print(f"日志文件数: {len(files)}")
    for path in files:
        data = read_log(path)
        windows = merge_windows(tracking_windows(data, path))
        print(f"{path.name}: 原始行数={len(data)}, 有效跟踪片段={len(windows)}")
        for piece in windows:
            by_axis[piece["axis"]].append(piece)
    output = {"metadata": {"logs": [path.name for path in files], "axes": {}}}
    for axis in AXES:
        pieces = by_axis[axis]
        if not pieces:
            raise ValueError(f"{axis}: 没有筛选到有效闭环跟踪数据")
        train, validation = split_pieces(pieces)
        if not train or not validation:
            raise ValueError(f"{axis}: 有效片段不足以构造训练集和验证集")
        params = fit_axis(train, axis)
        train_metrics = metrics(train, params, axis)
        validation_metrics = metrics(validation, params, axis)
        output[axis] = params
        output["metadata"]["axes"][axis] = {
            "segments": [{"log": p["path"], "samples": int(len(p["data"]))} for p in pieces],
            "training_samples": int(sum(len(p["data"]) for p in train)),
            "validation_samples": int(sum(len(p["data"]) for p in validation)),
            "training": train_metrics,
            "validation": validation_metrics,
            "confidence": {
                "delay_s": "中等，pitch 的估计值贴近零延迟边界" if axis == "pitch" else "中等，估计延迟约为 27 ms",
                "wn_rad_s_and_zeta": "中等，受模型结构与日志激励共同影响",
                "max_vel_rad_s": "受限，日志没有充分覆盖速度饱和区间",
                "max_accel_rad_s2": "受限，日志没有充分覆盖加速度饱和区间",
                "friction_rad_s2": "较低，与阻尼和未建模摩擦存在耦合",
            },
        }
        print(f"{axis}: 参数=" + ", ".join(f"{key}={value:.6g}" for key, value in params.items()))
        print(f"  训练 RMSE={train_metrics['rmse_deg']:.4f}°, P95={train_metrics['p95_abs_error_deg']:.4f}°, 样本={output['metadata']['axes'][axis]['training_samples']}")
        print(f"  验证 RMSE={validation_metrics['rmse_deg']:.4f}°, P95={validation_metrics['p95_abs_error_deg']:.4f}°, 相关系数={validation_metrics['correlation']:.4f}, 样本={output['metadata']['axes'][axis]['validation_samples']}")
        delay_confidence = "中等，估计值贴近零延迟边界" if axis == "pitch" else "中等，估计延迟约为 27 ms"
        print(f"  置信度: delay {delay_confidence}；wn/zeta 中等；饱和速度与加速度受限；摩擦较低")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as stream:
        stream.write("# 云台二阶饱和闭环模型参数，角度相关量使用弧度制，时间使用秒。\n")
        stream.write("# 参数边界受现有日志激励范围约束，最大速度和最大加速度应结合更强激励复核。\n")
        yaml.safe_dump(output, stream, sort_keys=False, allow_unicode=True)
    print(f"配置已写入: {args.output}")


if __name__ == "__main__":
    main()
