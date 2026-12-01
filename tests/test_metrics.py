import numpy as np
import pytest

from gradeai.evaluation import metrics


def test_perfect_agreement():
    y = [0, 1, 2, 3, 4, 2]
    assert metrics.qwk(y, y) == pytest.approx(1.0)
    assert metrics.macro_f1(y, y) == pytest.approx(1.0)
    assert metrics.mae(y, y) == 0.0


def test_mae_rmse():
    assert metrics.mae([0, 0], [1, 3]) == pytest.approx(2.0)
    assert metrics.rmse([0, 0], [1, 3]) == pytest.approx(np.sqrt(5))


def test_ece_perfectly_calibrated_is_zero():
    probs = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert metrics.ece(probs, [0, 1]) == pytest.approx(0.0)


def test_ece_overconfident():
    # Always 90% confident, right half the time -> ECE = 0.4
    probs = np.array([[0.9, 0.1]] * 4)
    assert metrics.ece(probs, [0, 0, 1, 1]) == pytest.approx(0.4)


def test_risk_coverage():
    cov, risk = metrics.risk_coverage([0.9, 0.8, 0.1], [1, 1, 0])
    assert cov.tolist() == pytest.approx([1 / 3, 2 / 3, 1.0])
    assert risk.tolist() == pytest.approx([0.0, 0.0, 1 / 3])
