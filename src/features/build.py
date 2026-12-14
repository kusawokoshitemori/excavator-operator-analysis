"""features_route01.csv 〜 features_route11.csv を作る（設計書 7節）"""
import sys
from pathlib import Path

import pandas as pd

from src import config as C
from src.features.core import load_log, split_users, prepare_user, route_stats, baselines, features_of

FEATURE_COLS = ["f1", "f2", "f3", "f4", "f5", "f6"]


def build(csv_path, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    users = [prepare_user(u) for u in split_users(load_log(csv_path))]

    # 2-2 熟練者と集合 E（経路11まで記録がある熟練者）
    E = [u for u in users if u["is_expert"] and len(u["slices"]) >= C.N_ROUTES]
    print("熟練者:", [u["num"] for u in users if u["is_expert"]])
    print("E     :", [u["num"] for u in E])

    for r in range(1, C.N_ROUTES + 1):
        B = baselines([route_stats(u, r) for u in E])
        for name, val in B.items():                    # 5節: 0 ならエラー
            if val == 0:
                raise ValueError(f"経路{r}: 基準 {name} が 0 です")
        rows = []
        for u in users:
            if u["is_expert"] and u not in E:          # 熟練者20, 36 は使わない
                continue
            if len(u["slices"]) < r:                   # その経路の記録が無い（除外を含む）
                continue
            rows.append([u["session_id"], u["final_score"]] + features_of(route_stats(u, r), B))
        df = pd.DataFrame(rows, columns=["session_id", "score"] + FEATURE_COLS)
        df.to_csv(out_dir / f"features_route{r:02d}.csv", index=False)
        print(f"経路{r:2d}: N={len(df)} (熟練者 {(df.score >= C.EXPERT_TH).sum()})  "
              f"B1={B['B1']:.4f} D={B['D']:.4f} B4={B['B4']:.4f} B6={B['B6']:.4f}")


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "data/ExtractedFeatures.csv",
          sys.argv[2] if len(sys.argv) > 2 else "outputs")
