import numpy as np
import pytest

from src.analysis import analyze, compute_metrics, confusion


def block(h, w, size=(20, 20)):
    m = np.zeros(size, np.uint8)
    m[:h, :w] = 1
    return m


def test_zero_one_and_zero_255_give_same_results():
    gt, pred = block(10, 10), block(10, 8)
    assert analyze(gt, pred) == analyze(gt * 255, pred * 255)
    assert analyze(gt, pred) == analyze(gt, pred * 255)


def test_both_empty_returns_perfect_scores():
    z = np.zeros((5, 5), np.uint8)
    assert compute_metrics(z, z) == {"dice": 1.0, "iou": 1.0, "precision": 1.0, "recall": 1.0}
    assert confusion(z, z) == {"tp": 0, "fp": 0, "fn": 0, "tn": 25}


def test_confusion_counts():
    gt, pred = block(10, 10), block(10, 12)
    assert confusion(gt, pred) == {"tp": 100, "fp": 20, "fn": 0, "tn": 280}


def test_metric_values():
    m = compute_metrics(block(10, 10), block(10, 5))
    assert m["dice"] == pytest.approx(2 * 50 / 150)
    assert m["iou"] == pytest.approx(0.5)
    assert m["precision"] == 1.0
    assert m["recall"] == 0.5


def test_shape_mismatch_raises():
    with pytest.raises(ValueError, match="shape mismatch"):
        analyze(np.zeros((4, 4)), np.zeros((5, 5)))


def test_rgb_array_raises():
    with pytest.raises(ValueError, match="2D"):
        analyze(np.zeros((4, 4, 3)), np.zeros((4, 4, 3)))


@pytest.mark.parametrize("bad", [2, 128, 254])
def test_intermediate_values_raise(bad):
    m = np.zeros((4, 4), np.uint8)
    m[0, 0] = bad
    with pytest.raises(ValueError, match="0/1 or 0/255"):
        analyze(m, np.zeros((4, 4)))
    with pytest.raises(ValueError, match="0/1 or 0/255"):
        analyze(np.zeros((4, 4)), m)


def test_missed_foreground_empty_prediction():
    assert analyze(block(10, 10), np.zeros((20, 20)))["diagnosis"] == "missed_foreground"


def test_missed_foreground_low_recall():
    assert analyze(block(10, 10), block(10, 3))["diagnosis"] == "missed_foreground"


def test_spurious_prediction_empty_ground_truth():
    assert analyze(np.zeros((20, 20)), block(5, 5))["diagnosis"] == "spurious_prediction"


def test_spurious_prediction_low_precision():
    gt = block(5, 5)
    pred = block(15, 15)
    assert analyze(gt, pred)["diagnosis"] == "spurious_prediction"


def test_boundary_overreach():
    assert analyze(block(10, 10), block(10, 12))["diagnosis"] == "boundary_overreach"


def test_boundary_underreach():
    assert analyze(block(10, 10), block(10, 8))["diagnosis"] == "boundary_underreach"


def test_balanced_identical_and_both_empty():
    assert analyze(block(10, 10), block(10, 10))["diagnosis"] == "balanced"
    z = np.zeros((5, 5))
    assert analyze(z, z)["diagnosis"] == "balanced"


def test_balanced_small_boundary_error():
    gt = np.zeros((40, 40), np.uint8)
    gt[:20, :20] = 1
    pred = gt.copy()
    pred[0, 0] = 0
    assert analyze(gt, pred)["diagnosis"] == "balanced"
