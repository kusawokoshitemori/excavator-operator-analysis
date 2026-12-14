"""経路ごとの特徴量データセットを作る．"""
import numpy as np
import pandas as pd

from .config import FEATURES
from .features import baselines, path_features


def route_features(ops, experts, route):
    """経路 route の特徴量データセット（1行 = 1人，行はログの順）．

    初心者の特徴量は E の全員から，熟練者 e の特徴量は e を除いた E から基準を求める．
    """
    members = [o for o in ops if route in o.paths and (not o.is_expert or o in experts)]
    base_novice = baselines([e.paths[route] for e in experts], route)

    rows = []
    for o in members:
        if o.is_expert:
            base = baselines([e.paths[route] for e in experts if e is not o], route)
        else:
            base = base_novice
        rows.append({"session_id": o.session_id, "score": o.score,
                     **path_features(o.paths[route], base)})
    df = pd.DataFrame(rows, columns=["session_id", "score", *FEATURES])

    # 大きい動作が1つも無い場合は，その経路で x7 が求まった全員の中央値で埋める
    if df["f7"].isna().any():
        df["f7"] = df["f7"].fillna(df["f7"].median())
    return df
