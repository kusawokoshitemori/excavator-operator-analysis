"""行ごとの量，バケットの動作の区切り，経路ごとの特徴量，熟練者の基準"""
from dataclasses import dataclass

import numpy as np

from .config import BIG_RATIO, DELTA, V_TH


@dataclass
class PathData:
    theta: np.ndarray    # バケット角度
    dh: np.ndarray       # バケット高さの前の行との差
    dtheta: np.ndarray   # バケット角度の前の行との差
    V: np.ndarray        # 接地圧の割合の前の行からの変化量の合計（車体の揺れ）
    dBLR: np.ndarray     # 左右の偏りの，前の行との差


def row_quantities(theta, h, pressures):
    """特徴量を計算するための行ごとの量を求める"""
    theta = np.asarray(theta, dtype=float)
    h = np.asarray(h, dtype=float)
    pressures = np.asarray(pressures, dtype=float)
    n_rows = len(theta)

    def undefined():
        return np.full(n_rows, np.nan)

    dh, dtheta, V, dBLR = undefined(), undefined(), undefined(), undefined()
    dh[1:] = np.diff(h)
    dtheta[1:] = np.diff(theta)

    # V(接地圧割合の変動指標) と dBLR(左右の偏りの変化量) を求める
    pressure_sum = pressures.sum(axis=1)
    pressure_ratios = pressures / pressure_sum[:, None]
    V[1:] = np.abs(np.diff(pressure_ratios, axis=0)).sum(axis=1)
    front_left, front_right, rear_left, rear_right = pressures.T
    BLR = (front_left + rear_left - front_right - rear_right) / pressure_sum
    dBLR[1:] = np.diff(BLR)
    return {"theta": theta, "dh": dh, "dtheta": dtheta, "V": V, "dBLR": dBLR}


def make_path(row_values, start_row, end_row):
    """行ごとの量から経路のデータを作る"""
    return PathData(*(row_values[name][start_row:end_row]
                      for name in ("theta", "dh", "dtheta", "V", "dBLR")))


def direction(dh):
    """dh の向きを定義する"""
    dh = np.asarray(dh, dtype=float)
    return np.where(dh >= DELTA, 1, np.where(dh <= -DELTA, -1, 0))


def segment(dh):
    """dh の向きが変わるごとに動作を区切り，動作ごとの量を返す"""
    row_directions = direction(dh)
    H, sigma, peak = [0.0], [0], [0.0]
    last_direction = 0
    for row_dh, row_direction in zip(dh, row_directions):
        if row_direction != 0 and row_direction * last_direction == -1:
            H.append(0.0)
            sigma.append(0)
            peak.append(0.0)
        H[-1] += row_dh
        peak[-1] = max(peak[-1], abs(row_dh))
        if row_direction != 0:
            if sigma[-1] == 0:
                sigma[-1] = int(row_direction)
            last_direction = int(row_direction)
    return np.array(H), np.array(sigma), np.array(peak)


def movements(path):
    """NaN を除き segment を呼ぶ"""
    dh = path.dh[~np.isnan(path.dh)]
    return segment(dh)


def count_v_rises(V):
    """接地圧の割合が跳ねている回数を数える"""
    V = np.asarray(V, dtype=float)
    V_now, V_before = V[1:], V[:-1]
    return int(np.sum((V_now >= V_TH) & (V_before < V_TH)))


def median_peak(path, D):
    """大きい動作の中央値を求める"""
    H, _, peak = movements(path)
    is_big = np.abs(H) >= BIG_RATIO * D
    return float(np.median(peak[is_big])) if is_big.any() else np.nan


def expert_path_stats(path):
    """熟練者1人・1経路について，基準の材料を求める"""
    H, _, _ = movements(path)
    return {
        "theta_range": float(np.nanmax(path.theta) - np.nanmin(path.theta)),
        "max_abs_H": float(np.max(np.abs(H))),
        "max_abs_dtheta": float(np.nanmax(np.abs(path.dtheta))),
        "sum_abs_dBLR": float(np.nansum(np.abs(path.dBLR))),
        "path": path,
    }


def baselines(expert_paths, route_number):
    """熟練者の集合から得られる基準をまとめる"""
    stats = [expert_path_stats(path) for path in expert_paths]
    B1 = float(np.median([s["theta_range"] for s in stats]))
    D = float(np.median([s["max_abs_H"] for s in stats]))
    B4 = float(np.max([s["max_abs_dtheta"] for s in stats]))
    B6 = float(np.median([s["sum_abs_dBLR"] for s in stats]))
    peak_medians = [median_peak(s["path"], D) for s in stats]
    peak_medians = [value for value in peak_medians if not np.isnan(value)]
    B7 = float(np.median(peak_medians)) if peak_medians else 0.0
    baseline = {"B1": B1, "D": D, "B4": B4, "B6": B6, "B7": B7}
    for baseline_name, value in baseline.items():
        if not np.isfinite(value) or value == 0:
            raise ValueError(f"経路{route_number}: 基準 {baseline_name} が 0 です")
    return baseline


def path_features(path, baseline):
    """操作者の特徴量を求める"""
    D = baseline["D"]
    H, sigma, _ = movements(path)
    abs_H = np.abs(H)
    is_big = abs_H >= BIG_RATIO * D

    big_sigma = sigma[is_big]
    x2 = int(np.sum(big_sigma[1:] * big_sigma[:-1] == -1)) if len(big_sigma) >= 2 else 0
    x3 = int(np.sum((abs_H >= DELTA) & (abs_H < BIG_RATIO * D)))

    x1 = (np.nanmax(path.theta) - np.nanmin(path.theta)) / baseline["B1"]
    x4 = np.nanmax(np.abs(path.dtheta)) / baseline["B4"]
    x5 = count_v_rises(path.V)
    x6 = np.nansum(np.abs(path.dBLR)) / baseline["B6"]
    peak_median = median_peak(path, D)
    x7 = peak_median / baseline["B7"] if not np.isnan(peak_median) else np.nan
    return {"f1": float(x1), "f2": x2, "f3": x3, "f4": float(x4),
            "f5": x5, "f6": float(x6), "f7": float(x7)}
