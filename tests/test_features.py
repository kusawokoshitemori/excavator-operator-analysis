"""特徴量の計算（手で答えがわかる例）．基準は与えた値を使う．"""
import numpy as np
import pytest

from excavator_kmeans.data import split_paths
from excavator_kmeans.features import (count_v_rises, make_path, path_features,
                                       row_quantities, segment)


def pressures_from_blr(blr):
    """S = 1 で BLR が与えた値になる接地圧（FL, FR, RL, RR）．"""
    b = np.asarray(blr, dtype=float)
    return np.stack([(1 + b) / 4, (1 - b) / 4, (1 + b) / 4, (1 - b) / 4], axis=1)


def path_after(prev, theta=None, h=None, blr=None):
    """直前の経路の最後の行（prev）を付けて差を求め，その後の行だけを経路として返す．"""
    n = len(next(v for v in (theta, h, blr) if v is not None))
    th = np.r_[prev.get("theta", 0.0), theta if theta is not None else np.zeros(n)]
    hh = np.r_[prev.get("h", 0.0), h if h is not None else np.zeros(n)]
    bb = np.r_[prev.get("blr", 0.0), blr if blr is not None else np.zeros(n)]
    rq = row_quantities(th, hh, pressures_from_blr(bb))
    return make_path(rq, 1, n + 1)


def base(**kw):
    b = {"B1": 1.0, "D": 1.0, "B4": 1.0, "B6": 1.0, "B7": 1.0}
    b.update(kw)
    return b


def test_segment_x2_x3():
    dh = np.array([0.05, 0.03, 0, -0.04, -0.02, 0.06])
    H, sig, _ = segment(dh)
    assert np.allclose(H, [0.08, -0.06, 0.06])
    assert list(sig) == [1, -1, 1]
    big = np.abs(H) >= 0.2 * 0.35
    assert list(big) == [True, False, False]


def test_segment_reversal_across_stop():
    H, _, _ = segment(np.array([0.05, 0, -0.05]))
    assert np.allclose(H, [0.05, -0.05])


def test_small_movements_skipped_between_big_ones():
    dh = np.array([0.30, -0.02, 0.30, -0.30])
    p = path_after({}, h=np.cumsum(dh))
    f = path_features(p, base(D=1.0))
    assert f["f2"] == 1 and f["f3"] == 1


def test_x2_x3_from_first_example():
    dh = np.array([0.05, 0.03, 0, -0.04, -0.02, 0.06])
    p = path_after({}, h=np.cumsum(dh))
    f = path_features(p, base(D=0.35))
    assert f["f2"] == 0 and f["f3"] == 2


def test_x5():
    V = [0.20, 0.15, 0.05, 0.12, 0.13, 0.02, 0.11, 0.05]
    assert count_v_rises(V) == 2


def test_x5_first_row_unknown_not_counted():
    assert count_v_rises([np.nan, 0.2, 0.05, 0.12]) == 1


def test_x6():
    p = path_after({"blr": -0.10}, blr=[-0.08, -0.05, -0.07, -0.02])
    f = path_features(p, base(B6=0.06))
    assert f["f6"] == pytest.approx(2.0)


def test_x4():
    p = path_after({"theta": 0.30}, theta=[0.35, 0.20, 0.25])
    f = path_features(p, base(B4=0.30))
    assert f["f4"] == pytest.approx(0.5)


def test_x1():
    p = path_after({"theta": 0.30}, theta=[0.35, 0.20, 0.25])
    f = path_features(p, base(B1=0.10))
    assert f["f1"] == pytest.approx(1.5)


def test_x7():
    p = path_after({"h": 0.0}, h=[0, 0.1, 0.3, 0.35, 0.35, 0.25, 0.0])
    assert np.allclose(p.dh, [0, 0.1, 0.2, 0.05, 0, -0.1, -0.25])
    H, _, peak = segment(p.dh)
    assert np.allclose(H, [0.35, -0.35]) and np.allclose(peak, [0.2, 0.25])
    f = path_features(p, base(D=1.0, B7=0.1))
    assert f["f7"] == pytest.approx(2.25)


def test_first_row_of_log_has_no_difference():
    """操作者の最初の行（経路1の最初の行）は差が無い．"""
    rq = row_quantities([0.1, 0.2], [0.0, 0.5], pressures_from_blr([0.0, 0.0]))
    for k in ("dh", "dtheta", "V", "dBLR"):
        assert np.isnan(rq[k][0]) and not np.isnan(rq[k][1])


def test_path_number_follows_goal_number():
    """経路番号は目標の番号そのもの（Current path time のリセットとずれていても目標の番号に従う）．"""
    assert list(split_paths([1.0, 1.0, 2.0, 2.0, 3.0])) == [1, 1, 2, 2, 3]
