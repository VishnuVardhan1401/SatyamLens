import pytest

from src.nlp.metrics import calculate_metrics


def test_perfect_predictions():
    labels = [0, 1, 2, 3, 4, 5]

    metrics = calculate_metrics(labels, labels)

    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["macro_f1"] == pytest.approx(1.0)


def test_incorrect_predictions():
    metrics = calculate_metrics(
        [0, 1, 2, 3, 4, 5],
        [1, 2, 3, 4, 5, 0],
    )

    assert metrics["accuracy"] == 0.0
    assert metrics["macro_f1"] == 0.0


def test_confusion_matrix_shape():
    metrics = calculate_metrics(
        [0, 1, 2],
        [0, 1, 1],
    )

    matrix = metrics["confusion_matrix"]

    assert len(matrix) == 6
    assert all(len(row) == 6 for row in matrix)


def test_metric_range():
    metrics = calculate_metrics(
        [0, 1, 2, 3, 4, 5],
        [0, 0, 2, 2, 4, 4],
    )

    assert 0 <= metrics["macro_f1"] <= 1