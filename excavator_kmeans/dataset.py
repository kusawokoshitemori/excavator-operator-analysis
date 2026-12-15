"""経路ごとの特徴量データセットを作る．"""
import pandas as pd

from .config import FEATURES
from .features import baselines, path_features


def route_features(operators, expert_set, route_number):
    """経路の特徴量の表を作る(クラスタリングに使用)"""
    # 基準を熟練者の集合 E から求める
    operators_to_classify = [operator for operator in operators
                             if route_number in operator.paths
                             and (not operator.is_expert or operator in expert_set)]
    novice_baseline = baselines([expert.paths[route_number] for expert in expert_set], route_number)

    # 特徴量の計算
    feature_rows = []
    for operator in operators_to_classify:
        if operator.is_expert:
            others = [expert for expert in expert_set if expert is not operator]
            baseline = baselines([expert.paths[route_number] for expert in others], route_number)
        else:
            baseline = novice_baseline
        feature_rows.append({"session_id": operator.session_id, "score": operator.score,
                             **path_features(operator.paths[route_number], baseline)})
    # 一つの経路に対して，1行 = 1人，列 = session_id, score, f1〜f7 の表を作る
    route_feature_table = pd.DataFrame(feature_rows, columns=["session_id", "score", *FEATURES])

    # 大きい動作がない場合の欠けを修正する(実データでは発生しない)
    if route_feature_table["f7"].isna().any():
        route_feature_table["f7"] = route_feature_table["f7"].fillna(route_feature_table["f7"].median())
    return route_feature_table
