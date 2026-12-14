"""全経路の特徴量計算と分類を行い，CSV に書き出す．

使い方: python -m excavator_kmeans.run [ログのCSV] [出力先]
"""
import sys
from pathlib import Path

import pandas as pd

from .clustering import cluster_route
from .config import N_ROUTES
from .data import build_operators, load_log, reference_experts
from .dataset import route_features


def main(log_csv_path="data/ExtractedFeatures.csv", output_dir="outputs"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    operators = build_operators(load_log(log_csv_path))
    expert_set = reference_experts(operators)   # 熟練者の集合 E（経路11まで記録がある5人．基準に使う）
    print(f"操作者 {len(operators)} 人，基準の熟練者 {len(expert_set)} 人")

    inertia_per_route = []
    for route_number in range(1, N_ROUTES + 1):
        # この経路の特徴量の表（1行 = 1人，列 = session_id, score, f1〜f7）
        route_feature_table = route_features(operators, expert_set, route_number)

        # k-means で3つに分類する．J は各人と所属クラスタの中心との距離の2乗の和
        cluster_result, cluster_centers, J = cluster_route(route_feature_table, route_number)

        cluster_result.to_csv(output_dir / f"result_route{route_number:02d}.csv", index=False)
        cluster_centers.to_csv(output_dir / f"centers_route{route_number:02d}.csv", index=False)
        inertia_per_route.append({"route": route_number, "J": J})
        print(f"経路{route_number:2d}: {len(route_feature_table)}人  J = {J:.4f}")

    pd.DataFrame(inertia_per_route).to_csv(output_dir / "summary.csv", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:3])
