"""ログの読み込み，操作者・経路の整理，熟練者の判定．"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import (COL_GOAL, COL_HEIGHT, COL_PATH_TIME, COL_PRESSURE, COL_SCORE,
                     COL_SESSION, COL_THETA, EXPERT_TH, N_ROUTES)
from .features import make_path, row_quantities


@dataclass
class Operator:
    number: int                 # ログに現れる順の番号（1 から）
    session_id: str
    score: float                # 最終的な点数（最後の行の点数）
    n_recorded_paths: int       # 記録されている経路数（= 最後の行の経路番号）
    paths: dict = field(default_factory=dict)   # 経路番号 -> PathData（除いた経路は含まない）

    @property
    def is_expert(self):
        return self.score >= EXPERT_TH


def load_log(log_csv_path):
    """ExtractedFeatures.csv を読み込み，分析に使う列が揃っているか確認する．"""
    log_table = pd.read_csv(log_csv_path, index_col=0)
    required_columns = [COL_SESSION, COL_SCORE, COL_GOAL, COL_PATH_TIME, COL_THETA, COL_HEIGHT,
                        *COL_PRESSURE]
    missing_columns = [column for column in required_columns if column not in log_table.columns]
    if missing_columns:
        raise ValueError(f"必要な列がありません: {missing_columns}")
    return log_table


def split_paths(goal_numbers):
    """列「Exercise Number of goals met」の値を経路番号とする（1〜11）．

    Current path time のリセットと切り替わりがずれている行（5か所）も，この列に従う．
    """
    return np.asarray(goal_numbers, dtype=float).astype(int)


def is_truncated_last_path(path_numbers, path_times):
    """記録の途切れ（最後の経路が途中で終わっている）を確認する．

    判定: 最後の経路番号が N_ROUTES 未満，かつ最後の行の Current path time の増分が 1.0 s ちょうど．
    """
    if path_numbers[-1] >= N_ROUTES or len(path_times) < 2:
        return False
    return bool(np.isclose(path_times[-1] - path_times[-2], 1.0, atol=1e-9))


def build_operators(log_table):
    """ログを操作者ごとに分け，操作者ごとの経路データ（Operator）の一覧を作る．"""
    operators = []
    grouped_by_operator = log_table.groupby(COL_SESSION, sort=False)
    for operator_number, (session_id, operator_log) in enumerate(grouped_by_operator, start=1):
        path_times = operator_log[COL_PATH_TIME].to_numpy(dtype=float)
        path_numbers = split_paths(operator_log[COL_GOAL])
        # 差などの行ごとの量は，操作者の記録全体で続けて求める（経路の境目でも区切らない）
        row_values = row_quantities(operator_log[COL_THETA], operator_log[COL_HEIGHT],
                                    operator_log[COL_PRESSURE])
        last_path_number = int(path_numbers[-1])

        operator = Operator(operator_number, session_id, float(operator_log[COL_SCORE].iloc[-1]),
                            last_path_number)
        dropped_path_number = (last_path_number
                               if is_truncated_last_path(path_numbers, path_times) else None)
        for path_number in range(1, last_path_number + 1):
            if path_number == dropped_path_number:
                continue
            row_indices = np.flatnonzero(path_numbers == path_number)
            operator.paths[path_number] = make_path(row_values, row_indices[0], row_indices[-1] + 1)
        operators.append(operator)
    return operators


def reference_experts(operators):
    """基準・分類に使う熟練者の集合 E（最終的な点数が閾値以上で，経路11まで記録がある）．"""
    return [operator for operator in operators
            if operator.is_expert and operator.n_recorded_paths >= N_ROUTES]
