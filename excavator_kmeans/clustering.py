"""前処理（対数・標準化）と k-means（全組み合わせの初期値）．"""
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from .config import COUNT_FEATURES, FEATURES, K, RATIO_FEATURES


def transform(df, route):
    """比は log，回数は log1p をとり，全操作者で列ごとに標準化する．(Z, scaler) を返す．"""
    X = df[FEATURES].to_numpy(dtype=float).copy()
    for j, f in enumerate(FEATURES):
        if f in RATIO_FEATURES:
            X[:, j] = np.log(X[:, j])
        else:
            X[:, j] = np.log1p(X[:, j])
    scaler = StandardScaler().fit(X)
    for j, f in enumerate(FEATURES):
        # StandardScaler は分散 0 の列の scale_ を 1 に置き換えるので，var_ で判定する
        if scaler.var_[j] == 0:
            raise ValueError(f"経路{route}: 特徴量 {f} の標準偏差が 0 です")
    return scaler.transform(X), scaler


def fit_all_inits(Z):
    """N 人から 3 人を選ぶ全ての組み合わせを初期中心として k-means を行い，J が最小の結果を返す．

    同じ値なら先に試した結果を採用する（厳密に小さいときだけ更新する）．
    """
    best = None
    for c in combinations(range(len(Z)), K):
        km = KMeans(n_clusters=K, init=Z[list(c)], n_init=1, max_iter=300,
                    tol=1e-4, algorithm="lloyd").fit(Z)
        if best is None or km.inertia_ < best.inertia_:
            best = km
    return best


def number_clusters(labels):
    """人数の多い順に 1, 2, 3．同数なら，属する操作者の最も前の行が前にあるほうを先．

    k-means のラベル -> ファイルに書く番号．
    """
    ks = list(range(K))
    size = {k: int(np.sum(labels == k)) for k in ks}
    first = {k: int(np.flatnonzero(labels == k)[0]) if size[k] else len(labels) for k in ks}
    order = sorted(ks, key=lambda k: (-size[k], first[k]))
    return {k: i + 1 for i, k in enumerate(order)}


def cluster_route(df, route):
    """1経路を分類する．(result, centers, J) を返す．"""
    Z, scaler = transform(df, route)
    km = fit_all_inits(Z)
    labels = km.labels_
    num = number_clusters(labels)

    result = df.copy()
    result.insert(2, "cluster", [num[k] for k in labels])

    # 中心を元の単位に戻す: x~ = z * s + m，比は exp，回数は exp - 1
    raw = km.cluster_centers_ * scaler.scale_ + scaler.mean_
    for j, f in enumerate(FEATURES):
        raw[:, j] = np.exp(raw[:, j]) if f in RATIO_FEATURES else np.exp(raw[:, j]) - 1
    rows = [{"cluster": num[k], "size": int(np.sum(labels == k)),
             **dict(zip(FEATURES, raw[k]))} for k in range(K)]
    centers = pd.DataFrame(rows).sort_values("cluster").reset_index(drop=True)
    return result, centers, float(km.inertia_)
