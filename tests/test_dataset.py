"""設計書 11-2, 11-3（実データが data/ と outputs/ にあるときだけ実行）"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.features.core import load_log, split_users, prepare_user

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "ExtractedFeatures.csv"
OUT = ROOT / "outputs"
pytestmark = pytest.mark.skipif(not CSV.exists(), reason="data/ExtractedFeatures.csv がありません")

EXPECTED_N = {1: 37, 2: 36, 3: 36, 4: 35}
EXPECTED_N.update({r: 35 for r in range(5, 12)})


@pytest.fixture(scope="module")
def users():
    return [prepare_user(u) for u in split_users(load_log(CSV))]


def test_users_and_exclusions(users):
    by = {u["num"]: u for u in users}
    assert [n for n, u in by.items() if u["is_expert"]] == [6, 14, 19, 20, 28, 31, 36]
    assert {n: len(u["slices"]) for n, u in by.items() if u["truncated_last"] and not u["is_expert"]} == {13: 3, 34: 1, 35: 0}
    # 初心者7, 30 の経路11は除かない
    assert len(by[7]["slices"]) == 11 and len(by[30]["slices"]) == 11


@pytest.mark.parametrize("r", range(1, 12))
def test_feature_files(r):
    f = OUT / f"features_route{r:02d}.csv"
    if not f.exists():
        pytest.skip("features を先に作ってください")
    df = pd.read_csv(f)
    assert len(df) == EXPECTED_N[r]
    assert (df.score >= C.EXPERT_TH).sum() == 5
    assert np.isfinite(df[["f1", "f2", "f3", "f4", "f5", "f6"]].to_numpy()).all()


def test_kmeans_deterministic(tmp_path):
    from src.clustering.run import run_route
    if not (OUT / "features_route08.csv").exists():
        pytest.skip("features を先に作ってください")
    run_route(8, OUT, tmp_path)
    a = pd.read_csv(tmp_path / "result_route08.csv")
    run_route(8, OUT, tmp_path)
    b = pd.read_csv(tmp_path / "result_route08.csv")
    assert (a.cluster.to_numpy() == b.cluster.to_numpy()).all()
