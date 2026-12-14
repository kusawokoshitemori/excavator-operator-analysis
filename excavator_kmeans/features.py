"""行ごとの量，バケットの動作の区切り，経路ごとの特徴量，熟練者の基準．

記号はレポートに合わせている:
  theta = バケット角度，h = バケット高さ，dh = 高さの差，dtheta = 角度の差，
  V = 接地圧割合の変動指標，BLR = 左右の偏り，dBLR = 左右の偏りの差，
  H = 動作の高さの変化，sigma = 動作の向き，peak = 動作の勢い（p_j），
  D = 熟練者の最大の動作の大きさ，B1/B4/B6/B7 = 特徴量 x1/x4/x6/x7 の基準．
"""
from dataclasses import dataclass

import numpy as np

from .config import BIG_RATIO, DELTA, V_TH


# ---------------------------------------------------------------- 行ごとの量
@dataclass
class PathData:
    """1つの経路の行ごとの量．求まらない行は NaN（長さはすべて T）．"""
    theta: np.ndarray
    dh: np.ndarray
    dtheta: np.ndarray
    V: np.ndarray
    dBLR: np.ndarray


def row_quantities(theta, h, pressures):
    """操作者の記録全体について，前の行との差などを求める．

    先頭の行は差が無いので NaN．時間間隔では割らない．
    pressures は (行数, 4) の接地圧（FL, FR, RL, RR）．
    """
    theta = np.asarray(theta, dtype=float)
    h = np.asarray(h, dtype=float)
    pressures = np.asarray(pressures, dtype=float)
    n_rows = len(theta)

    def undefined():
        return np.full(n_rows, np.nan)

    dh, dtheta, V, dBLR = undefined(), undefined(), undefined(), undefined()
    dh[1:] = np.diff(h)
    dtheta[1:] = np.diff(theta)

    pressure_sum = pressures.sum(axis=1)
    pressure_ratios = pressures / pressure_sum[:, None]    # 各履帯の割合 r_i
    V[1:] = np.abs(np.diff(pressure_ratios, axis=0)).sum(axis=1)
    front_left, front_right, rear_left, rear_right = pressures.T
    BLR = (front_left + rear_left - front_right - rear_right) / pressure_sum
    dBLR[1:] = np.diff(BLR)
    return {"theta": theta, "dh": dh, "dtheta": dtheta, "V": V, "dBLR": dBLR}


def make_path(row_values, start_row, end_row):
    """row_quantities の結果から，行 start_row..end_row-1 を経路として切り出す．"""
    return PathData(*(row_values[name][start_row:end_row]
                      for name in ("theta", "dh", "dtheta", "V", "dBLR")))


# ---------------------------------------------------------------- 動作の区切り
def direction(dh):
    """上げ +1，下げ -1，止まり 0．"""
    dh = np.asarray(dh, dtype=float)
    return np.where(dh >= DELTA, 1, np.where(dh <= -DELTA, -1, 0))


def segment(dh):
    """dh（求まる行だけ）を動作に区切る．(H, sigma, peak) を返す．

    止まり（d=0）では区切らない．止まりを挟んで向きが変わっても反転とみなす．
    """
    row_directions = direction(dh)
    H, sigma, peak = [0.0], [0], [0.0]      # 動作ごとの値（最後の要素が今の動作）
    last_direction = 0                      # 直前の0でない向き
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
    """経路の動作（dh が求まる行だけを使う）．"""
    dh = path.dh[~np.isnan(path.dh)]
    return segment(dh)


# ---------------------------------------------------------------- 経路の量
def count_v_rises(V):
    """2 <= t <= T で V(t) >= V_TH かつ V(t-1) < V_TH となる t の数．

    V(t-1) が求まらない（NaN）ときは数えない．
    """
    V = np.asarray(V, dtype=float)
    V_now, V_before = V[1:], V[:-1]
    return int(np.sum((V_now >= V_TH) & (V_before < V_TH)))


def median_peak(path, D):
    """大きい動作（|H_j| >= BIG_RATIO*D）の peak（p_j）の中央値．無ければ NaN．"""
    H, _, peak = movements(path)
    is_big = np.abs(H) >= BIG_RATIO * D
    return float(np.median(peak[is_big])) if is_big.any() else np.nan


def expert_path_stats(path):
    """熟練者1人・1経路について，基準の材料を求める．"""
    H, _, _ = movements(path)
    return {
        "theta_range": float(np.nanmax(path.theta) - np.nanmin(path.theta)),
        "max_abs_H": float(np.max(np.abs(H))),
        "max_abs_dtheta": float(np.nanmax(np.abs(path.dtheta))),
        "sum_abs_dBLR": float(np.nansum(np.abs(path.dBLR))),
        "path": path,
    }


def baselines(expert_paths, route_number):
    """熟練者の経路の集まりから基準 B1, D, B4, B6, B7 を求める．

    0 になった基準があれば，経路番号と基準名を表示してエラーにする．
    """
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
    """操作者1人・1経路の特徴量 x1..x7（f1..f7）．x7 は大きい動作が無ければ NaN．"""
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
