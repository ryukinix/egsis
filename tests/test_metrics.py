import pytest
import numpy as np


from egsis import metrics


@pytest.fixture
def x():
    return np.array(
        [[0, 0, 1],
         [0, 1, 0],
         [1, 0, 0]]
    )


@pytest.fixture
def y():
    return np.array(
        [[1, 0, 0],
         [0, 1, 0],
         [0, 0, 1]]
    )


def test_pixel_accuracy(x, y):
    assert metrics.pixel_accuracy(x, y) == pytest.approx(0.5555, 0.001)


def test_iou(x, y):
    assert metrics.iou(x, y) == 0.20


def test_f1(x, y):
    assert metrics.f1(x, y) == pytest.approx(0.33333, 0.001)


def test_iou_raise_error_on_non_binarized_labels(x, y):
    with pytest.raises(ValueError):
        metrics.iou(x + 1, y + 1)


def test_f1_raise_error_on_non_binarized_labels(x, y):
    with pytest.raises(ValueError):
        metrics.iou(x + 1, y + 1)


def test_boundary_metrics_perfect_prediction():
    y_true = np.zeros((32, 32), dtype=np.uint8)
    y_true[8:24, 8:24] = 1
    assert metrics.boundary_iou(y_true, y_true, band_px=3) == pytest.approx(1.0)
    assert metrics.boundary_f1(y_true, y_true, band_px=3) == pytest.approx(1.0)
    assert metrics.boundary_error_rate(y_true, y_true, band_px=3) == pytest.approx(0.0)


def test_boundary_error_rate_detects_contour_shift():
    y_true = np.zeros((32, 32), dtype=np.uint8)
    y_true[8:24, 8:24] = 1
    y_pred = np.zeros((32, 32), dtype=np.uint8)
    y_pred[10:24, 8:24] = 1
    b_err = metrics.boundary_error_rate(y_true, y_pred, band_px=3)
    g_err = metrics.err(y_true, y_pred)
    assert b_err > g_err > 0.0
