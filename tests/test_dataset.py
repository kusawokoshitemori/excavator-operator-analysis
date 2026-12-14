"""データ全体の確認と k-means の再現性．データが無いときは飛ばす．"""
import os
from pathlib import Path

import pytest

from excavator_kmeans.clustering import cluster_route
from excavator_kmeans.config import EXPERT_TH, N_ROUTES
from excavator_kmeans.data import build_operators, load_log, reference_experts
from excavator_kmeans.dataset import route_features

LOG_CSV = Path(os.environ.get("EXCAVATOR_CSV", "data/ExtractedFeatures.csv"))
pytestmark = pytest.mark.skipif(not LOG_CSV.exists(), reason="データが置かれていない")


@pytest.fixture(scope="module")
def operators():
    return build_operators(load_log(LOG_CSV))


@pytest.fixture(scope="module")
def expert_set(operators):
    return reference_experts(operators)


@pytest.fixture(scope="module")
def feature_tables(operators, expert_set):
    """経路番号 -> その経路の特徴量の表．"""
    return {route_number: route_features(operators, expert_set, route_number)
            for route_number in range(1, N_ROUTES + 1)}


def test_reference_experts(expert_set):
    assert [expert.number for expert in expert_set] == [6, 14, 19, 28, 31]


def test_row_counts(feature_tables):
    expected = {1: 37, 2: 36, 3: 36}
    expected.update({route_number: 35 for route_number in range(4, N_ROUTES + 1)})
    assert {route_number: len(table) for route_number, table in feature_tables.items()} == expected


def test_excluded_paths_and_experts(operators, feature_tables):
    dropped_paths = {(operator.number, path_number)
                     for operator in operators
                     for path_number in range(1, operator.n_recorded_paths + 1)
                     if path_number not in operator.paths}
    assert {(13, 4), (34, 2), (35, 1)} <= dropped_paths
    session_id_of = {operator.number: operator.session_id for operator in operators}
    for route_number, table in feature_tables.items():
        session_ids = set(table["session_id"])
        assert not {session_id_of[20], session_id_of[36]} & session_ids
        for operator_number, dropped_route in [(13, 4), (34, 2), (35, 1)]:
            if route_number == dropped_route:
                assert session_id_of[operator_number] not in session_ids


def test_five_experts_each_route(feature_tables):
    for table in feature_tables.values():
        assert (table["score"] >= EXPERT_TH).sum() == 5


def test_positive_ratios(feature_tables):
    for table in feature_tables.values():
        assert (table[["f1", "f4", "f6", "f7"]] > 0).all().all()


def test_kmeans_is_reproducible(feature_tables):
    table = feature_tables[10]
    result_1, _, J_1 = cluster_route(table, 10)
    result_2, _, J_2 = cluster_route(table, 10)
    assert J_1 == J_2
    assert (result_1["cluster"].to_numpy() == result_2["cluster"].to_numpy()).all()
    assert set(result_1["cluster"]) == {1, 2, 3}
