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
    n_paths: int                # 記録されている経路数
    paths: dict = field(default_factory=dict)   # 経路番号 -> PathData（除いた経路は含まない）

    @property
    def is_expert(self):
        return self.score >= EXPERT_TH


def load_log(csv_path):
    """ExtractedFeatures.csv をそのまま読む（先頭の無名のインデックス列は捨てる）．"""
    df = pd.read_csv(csv_path, index_col=0)
    need = [COL_SESSION, COL_SCORE, COL_GOAL, COL_PATH_TIME, COL_THETA, COL_HEIGHT, *COL_PRESSURE]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"必要な列がありません: {missing}")
    return df


def split_paths(goal):
    """目標の番号（1〜11）の値をそのまま経路番号とする．

    Current path time のリセットと目標の番号の切り替わりがずれている行（5か所）も，目標の番号に従う．
    """
    return np.asarray(goal, dtype=float).astype(int)


def is_truncated_last_path(path_no, path_time):
    """最後の経路が途中で記録が途切れているか．

    最後の経路番号が N_ROUTES 未満，かつ最後の行の Current path time の増分が 1.0 s ちょうど．
    """
    if path_no[-1] >= N_ROUTES or len(path_time) < 2:
        return False
    return bool(np.isclose(path_time[-1] - path_time[-2], 1.0, atol=1e-9))


def build_operators(df):
    """ログに現れる順に Operator を作る．"""
    ops = []
    for i, (sid, g) in enumerate(df.groupby(COL_SESSION, sort=False), start=1):
        time = g[COL_PATH_TIME].to_numpy(dtype=float)
        path_no = split_paths(g[COL_GOAL])
        rq = row_quantities(g[COL_THETA], g[COL_HEIGHT], g[COL_PRESSURE])
        last = int(path_no[-1])

        op = Operator(i, sid, float(g[COL_SCORE].iloc[-1]), last)
        drop = last if is_truncated_last_path(path_no, time) else None
        for r in range(1, last + 1):
            if r == drop:
                continue
            idx = np.flatnonzero(path_no == r)
            op.paths[r] = make_path(rq, idx[0], idx[-1] + 1)
        ops.append(op)
    return ops


def reference_experts(ops):
    """基準・分類に使う熟練者 E（最終的な点数が閾値以上で，経路11まで記録がある）．"""
    return [o for o in ops if o.is_expert and o.n_paths >= N_ROUTES]
