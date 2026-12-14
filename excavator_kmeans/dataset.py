"""経路ごとの特徴量データセットを作る．"""
import pandas as pd

from .config import FEATURES
from .features import baselines, path_features


def route_features(operators, expert_set, route_number):
    """経路 route_number の特徴量の表（1行 = 1人，行はログの順）を返す．

    初心者の特徴量は E の全員から，熟練者 e の特徴量は e を除いた E から基準を求める．
    """
    route_members = [operator for operator in operators
                     if route_number in operator.paths
                     and (not operator.is_expert or operator in expert_set)]
    novice_baseline = baselines([expert.paths[route_number] for expert in expert_set], route_number)

    feature_rows = []
    for operator in route_members:
        if operator.is_expert:
            others = [expert for expert in expert_set if expert is not operator]
            baseline = baselines([expert.paths[route_number] for expert in others], route_number)
        else:
            baseline = novice_baseline
        feature_rows.append({"session_id": operator.session_id, "score": operator.score,
                             **path_features(operator.paths[route_number], baseline)})
    route_feature_table = pd.DataFrame(feature_rows, columns=["session_id", "score", *FEATURES])

    # 大きい動作が1つも無い場合は，その経路で x7 が求まった全員の中央値で埋める
    if route_feature_table["f7"].isna().any():
        route_feature_table["f7"] = route_feature_table["f7"].fillna(route_feature_table["f7"].median())
    return route_feature_table
