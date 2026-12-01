import numpy as np
import pytest

pytest.importorskip("torch")
from training.eval_nutrition5k import cv_mae, fit_calibration, metrics  # noqa: E402


def test_fit_calibration_kinds():
    pred = np.array([100.0, 200.0, 300.0, 400.0])
    truth = pred * 0.5 + 10
    assert fit_calibration("none", pred, truth) == (0.0, 1.0)
    a, b = fit_calibration("linear", pred, truth)
    assert a == pytest.approx(10) and b == pytest.approx(0.5)
    a, b = fit_calibration("shift", pred, pred - 30)
    assert a == pytest.approx(-30) and b == 1.0


def test_cv_prefers_linear_when_relation_is_linear():
    rng = np.random.default_rng(0)
    pred = rng.uniform(50, 400, 200)
    truth = 0.4 * pred + 30 + rng.normal(0, 5, 200)
    assert cv_mae("linear", pred, truth) < cv_mae("shift", pred, truth) < cv_mae("none", pred, truth)


def test_metrics_bias_and_spearman():
    truth = np.array([100.0, 200.0, 300.0])
    m = metrics(truth + 20, truth)
    assert m["MAE"] == 20 and m["bias"] == 20 and m["spearman"] == pytest.approx(1.0)
