# naive_bayes/tests/test_metrics.py

import pytest

from naive_bayes.nlu.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


@pytest.fixture
def predictions():
    y_true = [
        "positive",
        "positive",
        "negative",
        "negative",
        "negative",
        "positive",
    ]

    y_pred = [
        "positive",
        "negative",
        "negative",
        "negative",
        "positive",
        "positive",
    ]

    return y_true, y_pred


def test_accuracy(predictions):
    y_true, y_pred = predictions

    assert accuracy_score(y_true, y_pred) == pytest.approx(4 / 6)


def test_precision(predictions):
    y_true, y_pred = predictions

    assert precision_score(y_true, y_pred, "positive") == pytest.approx(2 / 3)


def test_recall(predictions):
    y_true, y_pred = predictions

    assert recall_score(y_true, y_pred, "positive") == pytest.approx(2 / 3)


def test_f1_score(predictions):
    y_true, y_pred = predictions

    assert f1_score(y_true, y_pred, "positive") == pytest.approx(2 / 3)


def test_confusion_matrix(predictions):
    y_true, y_pred = predictions

    assert confusion_matrix(y_true, y_pred) == [
        [2, 1],
        [1, 2],
    ]


def test_accuracy_rejects_empty_input():
    with pytest.raises(ValueError):
        accuracy_score([], [])


def test_accuracy_rejects_mismatched_inputs():
    with pytest.raises(ValueError):
        accuracy_score(["positive"], [])


def test_precision_returns_zero_without_positive_predictions():
    assert (
        precision_score(
            ["positive", "negative"],
            ["negative", "negative"],
            "positive",
        )
        == 0.0
    )
