"""Unit tests for safetycage.utils.metrics.classifier_metrics.

classifier_metrics scores a classifier's predictions against ground truth
(accuracy/precision/recall/f1/MCC) -- distinct from calculate_metrics in the
same module, which scores a cage's misclassification *flags* against ground
truth. It's the metric function SafetyCage.eval() defaults to.
"""
import numpy as np
import pytest

from safetycage.utils.metrics import classifier_metrics, MCC, calculate_confusion_rates


def test_classifier_metrics_returns_expected_keys():
    y_true = np.array([0, 1, 1, 0])
    y_pred = np.array([0, 1, 0, 0])

    result = classifier_metrics(y_true, y_pred)

    assert set(result.keys()) == {
        "accuracy", "precision (macro)", "recall (macro)", "f1 (macro)", "MCC",
    }


def test_classifier_metrics_perfect_predictions():
    y_true = np.array([0, 1, 1, 0, 1])
    y_pred = np.array([0, 1, 1, 0, 1])

    result = classifier_metrics(y_true, y_pred)

    assert result["accuracy"] == pytest.approx(1.0)
    assert result["MCC"] == pytest.approx(1.0)


def test_classifier_metrics_matches_known_values():
    # 3 correct, 1 wrong (class 1 predicted as 0): accuracy = 3/4.
    y_true = np.array([0, 1, 1, 0])
    y_pred = np.array([0, 1, 0, 0])

    result = classifier_metrics(y_true, y_pred)

    assert result["accuracy"] == pytest.approx(0.75)


def test_classifier_metrics_MCC_matches_binary_formula_for_two_classes():
    # For exactly two classes, generalized multiclass MCC must reduce to the
    # module's own binary-confusion-counts MCC -- cross-check against it
    # rather than depending on sklearn just to verify a formula.
    rng = np.random.RandomState(0)
    y_true = rng.randint(0, 2, size=50)
    y_pred = rng.randint(0, 2, size=50)

    expected = MCC(**calculate_confusion_rates(y=y_true, y_pred=y_pred))
    result = classifier_metrics(y_true, y_pred)

    assert result["MCC"] == pytest.approx(float(expected))
