"""前処理（対数・標準化）と k-means（全組み合わせの初期値）．"""
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from .config import FEATURES, K, RATIO_FEATURES


def transform(route_feature_table, route_number):
    """比は log，回数は log1p をとり，全操作者で列ごとに標準化する．(Z, scaler) を返す．

    Z は標準化した N×7 の行列（行は表の順）．
    """
    log_values = route_feature_table[FEATURES].to_numpy(dtype=float).copy()
    for column_index, feature_name in enumerate(FEATURES):
        if feature_name in RATIO_FEATURES:
            log_values[:, column_index] = np.log(log_values[:, column_index])
        else:
            log_values[:, column_index] = np.log1p(log_values[:, column_index])
    scaler = StandardScaler().fit(log_values)
    for column_index, feature_name in enumerate(FEATURES):
        # StandardScaler は分散 0 の列の scale_ を 1 に置き換えるので，var_ で判定する
        if scaler.var_[column_index] == 0:
            raise ValueError(f"経路{route_number}: 特徴量 {feature_name} の標準偏差が 0 です")
    return scaler.transform(log_values), scaler


def fit_all_inits(Z):
    """N 人から 3 人を選ぶ全ての組み合わせを初期中心として k-means を行い，J が最小の結果を返す．

    同じ値なら先に試した結果を採用する（厳密に小さいときだけ更新する）．
    """
    best_kmeans = None
    for initial_rows in combinations(range(len(Z)), K):
        kmeans = KMeans(n_clusters=K, init=Z[list(initial_rows)], n_init=1, max_iter=300,
                        tol=1e-4, algorithm="lloyd").fit(Z)
        if best_kmeans is None or kmeans.inertia_ < best_kmeans.inertia_:
            best_kmeans = kmeans
    return best_kmeans


def number_clusters(kmeans_labels):
    """人数の多い順に 1, 2, 3．同数なら，属する操作者の最も前の行が前にあるほうを先．

    k-means が付けたラベル（0, 1, 2）-> ファイルに書くクラスタ番号，の辞書を返す．
    """
    labels = list(range(K))
    cluster_size = {label: int(np.sum(kmeans_labels == label)) for label in labels}
    first_row = {label: int(np.flatnonzero(kmeans_labels == label)[0]) if cluster_size[label]
                 else len(kmeans_labels) for label in labels}
    ordered_labels = sorted(labels, key=lambda label: (-cluster_size[label], first_row[label]))
    return {label: position + 1 for position, label in enumerate(ordered_labels)}


def cluster_route(route_feature_table, route_number):
    """1経路を分類する．(cluster_result, cluster_centers, J) を返す．"""
    Z, scaler = transform(route_feature_table, route_number)
    kmeans = fit_all_inits(Z)
    kmeans_labels = kmeans.labels_
    cluster_number = number_clusters(kmeans_labels)

    cluster_result = route_feature_table.copy()
    cluster_result.insert(2, "cluster", [cluster_number[label] for label in kmeans_labels])

    # 中心を元の単位に戻す: x~ = z * s + m，比は exp，回数は exp - 1
    centers_in_original_units = kmeans.cluster_centers_ * scaler.scale_ + scaler.mean_
    for column_index, feature_name in enumerate(FEATURES):
        column = centers_in_original_units[:, column_index]
        centers_in_original_units[:, column_index] = (np.exp(column) if feature_name in RATIO_FEATURES
                                                      else np.exp(column) - 1)
    center_rows = [{"cluster": cluster_number[label], "size": int(np.sum(kmeans_labels == label)),
                    **dict(zip(FEATURES, centers_in_original_units[label]))} for label in range(K)]
    cluster_centers = pd.DataFrame(center_rows).sort_values("cluster").reset_index(drop=True)
    return cluster_result, cluster_centers, float(kmeans.inertia_)
