"""前処理と k-means によるクラスタリング"""
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from .config import FEATURES, K, RATIO_FEATURES


def transform(route_feature_table, route_number):
    """前処理"""
    # 特徴量の対数を取る
    log_values = route_feature_table[FEATURES].to_numpy(dtype=float).copy()
    for column_index, feature_name in enumerate(FEATURES):
        if feature_name in RATIO_FEATURES:
            log_values[:, column_index] = np.log(log_values[:, column_index])
        else:
            log_values[:, column_index] = np.log1p(log_values[:, column_index])
    scaler = StandardScaler().fit(log_values)
    # 全て同じ値の特徴量があればエラーにする(実データでは発生しない)
    for column_index, feature_name in enumerate(FEATURES):
        if scaler.var_[column_index] == 0:
            raise ValueError(f"経路{route_number}: 特徴量 {feature_name} の標準偏差が 0 です")
    return scaler.transform(log_values), scaler


def fit_all_inits(Z):
    """k-means を全ての初期値で試す"""
    best_kmeans = None
    for initial_rows in combinations(range(len(Z)), K):
        kmeans = KMeans(n_clusters=K, init=Z[list(initial_rows)], n_init=1, max_iter=300,
                        tol=1e-4, algorithm="lloyd").fit(Z)
        if best_kmeans is None or kmeans.inertia_ < best_kmeans.inertia_:
            best_kmeans = kmeans
    return best_kmeans


def number_clusters(kmeans_labels):
    """人数が多い順にラベルを付け直す"""
    labels = list(range(K))
    cluster_size = {label: int(np.sum(kmeans_labels == label)) for label in labels}
    first_row = {label: int(np.flatnonzero(kmeans_labels == label)[0]) if cluster_size[label]
                 else len(kmeans_labels) for label in labels}
    ordered_labels = sorted(labels, key=lambda label: (-cluster_size[label], first_row[label]))
    return {label: position + 1 for position, label in enumerate(ordered_labels)}


def cluster_route(route_feature_table, route_number):
    """1つの経路を3つのクラスタに分け，結果の表・クラスタの中心の表・J を返す"""
    # 前処理+ラベル付け
    Z, scaler = transform(route_feature_table, route_number)
    kmeans = fit_all_inits(Z)
    kmeans_labels = kmeans.labels_
    cluster_number = number_clusters(kmeans_labels)

    # クラスタリング結果の表を作る
    cluster_result = route_feature_table.copy()
    cluster_result.insert(2, "cluster", [cluster_number[label] for label in kmeans_labels])

    # 前処理で出た値を元の値に戻す
    centers_in_original_units = kmeans.cluster_centers_ * scaler.scale_ + scaler.mean_
    for column_index, feature_name in enumerate(FEATURES):
        column = centers_in_original_units[:, column_index]
        centers_in_original_units[:, column_index] = (np.exp(column) if feature_name in RATIO_FEATURES
                                                      else np.exp(column) - 1)
    # クラスタ中心の表を作る
    center_rows = [{"cluster": cluster_number[label], "size": int(np.sum(kmeans_labels == label)),
                    **dict(zip(FEATURES, centers_in_original_units[label]))} for label in range(K)]
    cluster_centers = pd.DataFrame(center_rows).sort_values("cluster").reset_index(drop=True)
    return cluster_result, cluster_centers, float(kmeans.inertia_)
