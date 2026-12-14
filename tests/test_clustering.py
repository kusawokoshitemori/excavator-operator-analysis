"""前処理（標準化）の確認．"""
import numpy as np
import pandas as pd
import pytest

from excavator_kmeans.clustering import transform
from excavator_kmeans.config import FEATURES


def make_df(n=6):
    rng = np.random.default_rng(0)
    return pd.DataFrame({f: rng.uniform(0.5, 3.0, n) for f in FEATURES})


def test_transform_standardizes_each_column():
    Z, _ = transform(make_df(), route=1)
    assert np.allclose(Z.mean(axis=0), 0)
    assert np.allclose(Z.std(axis=0, ddof=0), 1)


def test_transform_stops_when_std_is_zero():
    df = make_df()
    df["f2"] = 3.0
    with pytest.raises(ValueError, match="f2"):
        transform(df, route=7)
