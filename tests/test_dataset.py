"""データ全体の確認と k-means の再現性．データが無いときは飛ばす．"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from excavator_kmeans.clustering import cluster_route
from excavator_kmeans.config import EXPERT_TH, N_ROUTES
from excavator_kmeans.data import build_operators, load_log, reference_experts
from excavator_kmeans.dataset import route_features

CSV = Path(os.environ.get("EXCAVATOR_CSV", "data/ExtractedFeatures.csv"))
pytestmark = pytest.mark.skipif(not CSV.exists(), reason="データが置かれていない")


@pytest.fixture(scope="module")
def ops():
    return build_operators(load_log(CSV))


@pytest.fixture(scope="module")
def experts(ops):
    return reference_experts(ops)


@pytest.fixture(scope="module")
def features(ops, experts):
    return {r: route_features(ops, experts, r) for r in range(1, N_ROUTES + 1)}


def test_reference_experts(experts):
    assert [e.number for e in experts] == [6, 14, 19, 28, 31]


def test_row_counts(features):
    expected = {1: 37, 2: 36, 3: 36}
    expected.update({r: 35 for r in range(4, N_ROUTES + 1)})
    assert {r: len(f) for r, f in features.items()} == expected


def test_excluded_paths_and_experts(ops, features):
    dropped = {(o.number, r) for o in ops for r in range(1, o.n_paths + 1) if r not in o.paths}
    assert {(13, 4), (34, 2), (35, 1)} <= dropped
    by_number = {o.number: o.session_id for o in ops}
    for r, f in features.items():
        assert not {by_number[20], by_number[36]} & set(f["session_id"])
        for n, rr in [(13, 4), (34, 2), (35, 1)]:
            if r == rr:
                assert by_number[n] not in set(f["session_id"])


def test_five_experts_each_route(features):
    for f in features.values():
        assert (f["score"] >= EXPERT_TH).sum() == 5


def test_positive_ratios(features):
    for f in features.values():
        assert (f[["f1", "f4", "f6", "f7"]] > 0).all().all()


def test_kmeans_is_reproducible(features):
    f = features[10]
    a, _, Ja = cluster_route(f, 10)
    b, _, Jb = cluster_route(f, 10)
    assert Ja == Jb
    assert (a["cluster"].to_numpy() == b["cluster"].to_numpy()).all()
    assert set(a["cluster"]) == {1, 2, 3}
