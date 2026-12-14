"""前処理と k-means（設計書 8〜10節）"""
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from src import config as C

FEATURE_COLS = ["f1", "f2", "f3", "f4", "f5", "f6"]


def preprocess(X, route):
    """f1 はそのまま，f2〜f6 は log1p．標準化（N で割る）．(Z, mean, std) を返す"""
    X = np.asarray(X, float).copy()
    X[:, 1:] = np.log1p(X[:, 1:])
    m = X.mean(axis=0)
    s = X.std(axis=0)                          # ddof=0 = StandardScaler と同じ
    for k in np.flatnonzero(s == 0):
        raise ValueError(f"経路{route}: 特徴量 {FEATURE_COLS[k]} の標準偏差が 0 です")
    return (X - m) / s, m, s


def best_kmeans(Z):
    """全ての初期中心の組み合わせを試し，inertia が厳密に小さいときだけ更新"""
    best = None
    for c in combinations(range(len(Z)), C.K):
        km = KMeans(n_clusters=C.K, init=Z[list(c)], n_init=1,
                    max_iter=300, tol=1e-4, algorithm="lloyd").fit(Z)
        if best is None or km.inertia_ < best.inertia_:
            best = km
    return best


def relabel(labels):
    """サンプル数の多い順に 1,2,3．同数なら，最も前の行が前にあるほうを先．"""
    info = []
    for k in range(C.K):
        idx = np.flatnonzero(labels == k)
        info.append((-len(idx), idx.min() if len(idx) else 10**9, k))
    info.sort()
    mapping = {old: new for new, (_, _, old) in enumerate(info, start=1)}
    return np.array([mapping[l] for l in labels]), mapping


def run_route(r, feat_dir, out_dir):
    df = pd.read_csv(Path(feat_dir) / f"features_route{r:02d}.csv")
    X = df[FEATURE_COLS].to_numpy(float)
    Z, m, s = preprocess(X, r)
    km = best_kmeans(Z)
    cl, mapping = relabel(km.labels_)

    res = df[["session_id", "score"]].copy()
    res["cluster"] = cl
    for k, c in enumerate(FEATURE_COLS):
        res[c] = df[c]
    res.to_csv(Path(out_dir) / f"result_route{r:02d}.csv", index=False)

    rows = []
    for old, new in sorted(mapping.items(), key=lambda t: t[1]):
        x = km.cluster_centers_[old] * s + m          # 元の単位に戻す
        x[1:] = np.expm1(x[1:])
        rows.append([new, int((km.labels_ == old).sum())] + list(x))
    pd.DataFrame(rows, columns=["cluster", "size"] + FEATURE_COLS) \
        .to_csv(Path(out_dir) / f"centers_route{r:02d}.csv", index=False)
    return float(km.inertia_)


def main(feat_dir="outputs", out_dir="outputs"):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    summary = []
    for r in range(1, C.N_ROUTES + 1):
        t0 = time.time()
        J = run_route(r, feat_dir, out_dir)
        summary.append([r, J])
        print(f"経路{r:2d}: J={J:.6f}  ({time.time() - t0:.1f}s)", flush=True)
    pd.DataFrame(summary, columns=["route", "J"]).to_csv(Path(out_dir) / "summary.csv", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:3])
