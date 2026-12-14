"""行ごとの量，バケットの動作の区切り，経路ごとの特徴量，熟練者の基準．"""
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


def row_quantities(theta, h, P):
    """操作者の記録全体について，前の行との差などを求める．

    先頭の行は差が無いので NaN．時間間隔では割らない．
    P は (行数, 4) の接地圧（FL, FR, RL, RR）．
    """
    theta = np.asarray(theta, dtype=float)
    h = np.asarray(h, dtype=float)
    P = np.asarray(P, dtype=float)
    n = len(theta)
    nan = np.full(n, np.nan)

    dh, dtheta, V, dBLR = nan.copy(), nan.copy(), nan.copy(), nan.copy()
    dh[1:] = np.diff(h)
    dtheta[1:] = np.diff(theta)

    S = P.sum(axis=1)
    r = P / S[:, None]
    V[1:] = np.abs(np.diff(r, axis=0)).sum(axis=1)
    blr = (P[:, 0] + P[:, 2] - P[:, 1] - P[:, 3]) / S
    dBLR[1:] = np.diff(blr)
    return {"theta": theta, "dh": dh, "dtheta": dtheta, "V": V, "dBLR": dBLR}


def make_path(rq, start, end):
    """row_quantities の結果から，行 start..end-1 を経路として切り出す．"""
    return PathData(*(rq[k][start:end] for k in ("theta", "dh", "dtheta", "V", "dBLR")))


# ---------------------------------------------------------------- 動作の区切り
def direction(dh):
    """上げ +1，下げ -1，止まり 0．"""
    dh = np.asarray(dh, dtype=float)
    return np.where(dh >= DELTA, 1, np.where(dh <= -DELTA, -1, 0))


def segment(dh):
    """dh（求まる行だけ）を動作に区切る．(H, sigma, peak) を返す．

    止まり（d=0）では区切らない．止まりを挟んで向きが変わっても反転とみなす．
    """
    d = direction(dh)
    H, sig, peak = [0.0], [0], [0.0]
    last = 0
    for x, s in zip(dh, d):
        if s != 0 and s * last == -1:
            H.append(0.0)
            sig.append(0)
            peak.append(0.0)
        H[-1] += x
        peak[-1] = max(peak[-1], abs(x))
        if s != 0:
            if sig[-1] == 0:
                sig[-1] = int(s)
            last = int(s)
    return np.array(H), np.array(sig), np.array(peak)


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
    cur, prev = V[1:], V[:-1]
    return int(np.sum((cur >= V_TH) & (prev < V_TH)))


def median_peak(path, D):
    """大きい動作（|H_j| >= BIG_RATIO*D）の p_j の中央値．無ければ NaN．"""
    H, _, peak = movements(path)
    big = np.abs(H) >= BIG_RATIO * D
    return float(np.median(peak[big])) if big.any() else np.nan


def expert_stats(path):
    """熟練者1人・1経路について基準の材料を求める．"""
    H, _, _ = movements(path)
    return {
        "range": float(np.nanmax(path.theta) - np.nanmin(path.theta)),
        "maxH": float(np.max(np.abs(H))),
        "max_dtheta": float(np.nanmax(np.abs(path.dtheta))),
        "sum_dblr": float(np.nansum(np.abs(path.dBLR))),
        "path": path,
    }


def baselines(expert_paths, route):
    """熟練者の経路の集まりから基準 B1, D, B4, B6, B7 を求める．

    0 になった基準があれば，経路番号と基準名を表示してエラーにする．
    """
    st = [expert_stats(p) for p in expert_paths]
    B1 = float(np.median([s["range"] for s in st]))
    D = float(np.median([s["maxH"] for s in st]))
    B4 = float(np.max([s["max_dtheta"] for s in st]))
    B6 = float(np.median([s["sum_dblr"] for s in st]))
    ps = [median_peak(s["path"], D) for s in st]
    ps = [v for v in ps if not np.isnan(v)]
    B7 = float(np.median(ps)) if ps else 0.0
    base = {"B1": B1, "D": D, "B4": B4, "B6": B6, "B7": B7}
    for name, v in base.items():
        if not np.isfinite(v) or v == 0:
            raise ValueError(f"経路{route}: 基準 {name} が 0 です")
    return base


def path_features(path, base):
    """操作者1人・1経路の特徴量 x1..x7．x7 は大きい動作が無ければ NaN．"""
    D = base["D"]
    H, sig, _ = movements(path)
    absH = np.abs(H)
    big = absH >= BIG_RATIO * D

    big_sig = sig[big]
    x2 = int(np.sum(big_sig[1:] * big_sig[:-1] == -1)) if len(big_sig) >= 2 else 0
    x3 = int(np.sum((absH >= DELTA) & (absH < BIG_RATIO * D)))

    x1 = (np.nanmax(path.theta) - np.nanmin(path.theta)) / base["B1"]
    x4 = np.nanmax(np.abs(path.dtheta)) / base["B4"]
    x5 = count_v_rises(path.V)
    x6 = np.nansum(np.abs(path.dBLR)) / base["B6"]
    pt = median_peak(path, D)
    x7 = pt / base["B7"] if not np.isnan(pt) else np.nan
    return {"f1": float(x1), "f2": x2, "f3": x3, "f4": float(x4),
            "f5": x5, "f6": float(x6), "f7": float(x7)}
