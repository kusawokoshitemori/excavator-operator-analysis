"""設計書 11-1（手で答えがわかる例）"""
import numpy as np
import pytest

from src.features.core import direction, segment_motions, count_x2, count_x3, count_x5


def motions(dh):
    dh = np.array(dh, float)
    return segment_motions(dh, direction(dh))


def test_1_motion_split_x2_x3():
    dh = [0.05, 0.03, 0, -0.04, -0.02, 0.06]
    assert list(direction(dh)) == [1, 1, 0, -1, -1, 1]
    H, sig = motions(dh)
    assert H == pytest.approx([0.08, -0.06, 0.06])
    assert list(sig) == [1, -1, 1]
    D = 0.35
    assert count_x2(H, sig, D) == 0
    assert count_x3(H, D) == 2


def test_2_reversal_across_stop():
    H, _ = motions([0.05, 0, -0.05])
    assert H == pytest.approx([0.05, -0.05])


def test_3_small_motion_between_big_ones_skipped():
    H, sig = motions([0.30, -0.02, 0.30, -0.30])
    assert H == pytest.approx([0.30, -0.02, 0.30, -0.30])
    D = 1.0
    assert count_x2(H, sig, D) == 1
    assert count_x3(H, D) == 1


def test_4_x5():
    V = [0.20, 0.15, 0.05, 0.12, 0.13, 0.02, 0.11, 0.05]
    assert count_x5(V) == 2


def test_4b_x5_first_row_of_log_is_nan():
    # 利用者の最初の行は V が無い → t=2 は数えない
    assert count_x5([np.nan, 0.20, 0.05, 0.12]) == 1


def test_5_x6():
    prev, blr, B6 = -0.10, [-0.08, -0.05, -0.07, -0.02], 0.06
    dblr = np.diff([prev] + blr)
    assert np.abs(dblr).sum() == pytest.approx(0.12)
    assert np.abs(dblr).sum() / B6 == pytest.approx(2.0)


def test_6_x4():
    prev, theta, B4 = 0.30, [0.35, 0.20, 0.25], 0.30
    dtheta = np.diff([prev] + theta)
    assert dtheta == pytest.approx([0.05, -0.15, 0.05])
    assert np.abs(dtheta).max() / B4 == pytest.approx(0.5)


def test_7_x1():
    theta, B1 = [0.35, 0.20, 0.25], 0.10
    assert (max(theta) - min(theta)) - B1 == pytest.approx(0.05)
