"""特徴量の計算（設計書 2〜6節）．

純粋関数は numpy 配列だけを受け取るので，設計書 11-1 の手計算の例でそのままテストできる．
"""
import numpy as np
import pandas as pd

from src import config as C


# ---------------------------------------------------------------- 3. 行ごとの量
def row_quantities(theta, h, P):
    """1人分の全行の配列から，行ごとの量を返す．差が無い先頭行は NaN．"""
    theta = np.asarray(theta, float)
    h = np.asarray(h, float)
    P = np.asarray(P, float)                      # (n, 4) FL, FR, RL, RR の順は入力列順
    n = len(theta)
    dh = np.full(n, np.nan)
    dtheta = np.full(n, np.nan)
    dh[1:] = h[1:] - h[:-1]
    dtheta[1:] = theta[1:] - theta[:-1]

    S = P.sum(axis=1)
    if np.any(S == 0):
        raise ValueError("接地圧の合計が 0 の行があります")
    r = P / S[:, None]
    V = np.full(n, np.nan)
    V[1:] = np.abs(r[1:] - r[:-1]).sum(axis=1)

    # 列順: Front Left, Front Right, Rear Left, Rear Right
    FL, FR, RL, RR = P[:, 0], P[:, 1], P[:, 2], P[:, 3]
    BLR = (FL + RL - FR - RR) / S
    dBLR = np.full(n, np.nan)
    dBLR[1:] = BLR[1:] - BLR[:-1]
    return dict(dh=dh, dtheta=dtheta, V=V, BLR=BLR, dBLR=dBLR)


def direction(dh):
    """d(t): +1 / -1 / 0（dh が NaN の行は 0 を返すが，呼び出し側で使わない）"""
    dh = np.asarray(dh, float)
    d = np.zeros(len(dh), dtype=int)
    d[dh >= C.DELTA] = 1
    d[dh <= -C.DELTA] = -1
    return d


# ---------------------------------------------------------------- 4. 動作の区切り
def segment_motions(dh, d):
    """設計書 4節の擬似コードそのまま．H（動作ごとの dh の和）と sigma を返す．"""
    H = [0.0]
    sig = [0]
    last = 0
    for x, s in zip(dh, d):
        if s != 0 and s * last == -1:
            H.append(0.0)
            sig.append(0)
        H[-1] += x
        if s != 0:
            if sig[-1] == 0:
                sig[-1] = int(s)
            last = int(s)
    return np.array(H), np.array(sig, dtype=int)


# ---------------------------------------------------------------- 6. 特徴量
def count_x2(H, sig, D):
    """大きい動作だけを時間順に並べ，隣どうしで sigma の積が -1 の回数"""
    big = np.abs(H) >= C.BIG_RATIO * D
    s = sig[big]
    if len(s) < 2:
        return 0
    return int(np.sum(s[1:] * s[:-1] == -1))


def count_x3(H, D):
    a = np.abs(H)
    return int(np.sum((a >= C.DELTA) & (a < C.BIG_RATIO * D)))


def count_x5(V):
    """2 <= t <= T で V(t) >= V_TH かつ V(t-1) < V_TH となる t の数．NaN は条件を満たさない"""
    V = np.asarray(V, float)
    if len(V) < 2:
        return 0
    with np.errstate(invalid="ignore"):
        cur = V[1:] >= C.V_TH
        prev = V[:-1] < C.V_TH
    return int(np.sum(cur & prev))


# ---------------------------------------------------------------- 2. 利用者と経路
def load_log(path):
    return pd.read_csv(path)


def split_users(df):
    """ログに現れる順の利用者ごとに，必要な列を配列にして返す（番号は 1 から）"""
    users = []
    for num, uid in enumerate(dict.fromkeys(df[C.COL_USER]), start=1):
        g = df[df[C.COL_USER] == uid]
        users.append(dict(
            num=num,
            session_id=uid,
            score_series=g[C.COL_SCORE].to_numpy(float),
            path_time=g[C.COL_PATH_TIME].to_numpy(float),
            theta=g[C.COL_THETA].to_numpy(float),
            h=g[C.COL_H].to_numpy(float),
            P=g[C.COL_P].to_numpy(float),
        ))
    return users


def route_slices(path_time):
    """Current path time が前の行より小さくなった行から次の経路．[(start, end), ...]（end は含まない）"""
    starts = [0] + [i for i in range(1, len(path_time)) if path_time[i] < path_time[i - 1]]
    ends = starts[1:] + [len(path_time)]
    return list(zip(starts, ends))


def prepare_user(u):
    """最終の点数，経路の区切り，行ごとの量，途中で切れた経路の除外まで行う"""
    u["final_score"] = float(u["score_series"][-1])
    u["is_expert"] = u["final_score"] >= C.EXPERT_TH
    u["slices"] = route_slices(u["path_time"])
    u.update(row_quantities(u["theta"], u["h"], u["P"]))
    u["d"] = direction(np.nan_to_num(u["dh"], nan=0.0))
    # 2-4 途中で切れた経路を除く
    u["truncated_last"] = False
    pt = u["path_time"]
    if len(u["slices"]) < C.N_ROUTES and len(pt) >= 2 \
            and abs((pt[-1] - pt[-2]) - C.TRUNC_INC) < C.TRUNC_TOL:
        u["truncated_last"] = True
        u["slices"] = u["slices"][:-1]
    return u


def route_stats(u, r):
    """利用者 u の経路 r（1 から）の，基準と特徴量に必要な量"""
    a, b = u["slices"][r - 1]
    theta = u["theta"][a:b]
    dh = u["dh"][a:b]
    d = u["d"][a:b]
    dtheta = u["dtheta"][a:b]
    dblr = u["dBLR"][a:b]
    V = u["V"][a:b]

    ok = ~np.isnan(dh)                      # dh が求まる行（経路1は t=2 から）
    H, sig = segment_motions(dh[ok], d[ok])
    return dict(
        theta_range=float(theta.max() - theta.min()),
        H=H, sig=sig,
        max_abs_H=float(np.abs(H).max()),
        max_abs_dtheta=float(np.abs(dtheta[~np.isnan(dtheta)]).max()),
        sum_abs_dblr=float(np.abs(dblr[~np.isnan(dblr)]).sum()),
        V=V,
    )


# ---------------------------------------------------------------- 5. 熟練者の基準
def baselines(expert_stats):
    """expert_stats: 経路 r についての E の5人分の route_stats のリスト"""
    B = dict(
        B1=float(np.median([s["theta_range"] for s in expert_stats])),
        D=float(np.median([s["max_abs_H"] for s in expert_stats])),
        B4=float(np.max([s["max_abs_dtheta"] for s in expert_stats])),
        B6=float(np.median([s["sum_abs_dblr"] for s in expert_stats])),
    )
    return B


def features_of(stats, B):
    x1 = stats["theta_range"] - B["B1"]
    x2 = count_x2(stats["H"], stats["sig"], B["D"])
    x3 = count_x3(stats["H"], B["D"])
    x4 = stats["max_abs_dtheta"] / B["B4"]
    x5 = count_x5(stats["V"])
    x6 = stats["sum_abs_dblr"] / B["B6"]
    return [x1, x2, x3, x4, x5, x6]
