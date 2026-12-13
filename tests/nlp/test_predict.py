from unittest.mock import Mock

import numpy as np
import pytest

from src.nlp.predict import ClaimPredictor


@pytest.fixture
def predictor():
    instance = ClaimPredictor.__new__(ClaimPredictor)

    instance.kind = "classical"

    instance.selection = {
        "kind": "classical",
        "model": "linear_svm",
    }

    instance.label_map = {
        0: "pants-fire",
        1: "false",
        2: "barely-true",
        3: "half-true",
        4: "mostly-true",
        5: "true",
    }

    instance.model = Mock(
        spec=["predict"]
    )

    instance.model.predict.return_value = np.array([1])

    return instance


def test_prediction_label(predictor):
    result = predictor.predict("Example claim")

    assert result["predicted_label"] == "false"
    assert result["label_id"] == 1


def test_prediction_requires_evidence(predictor):
    result = predictor.predict("Example claim")

    assert result["requires_evidence"] is True
    assert result["verification_status"] == "unverified"


def test_svm_score_unavailable(predictor):
    result = predictor.predict("Example claim")

    assert result["model_score"] is None
    assert result["score_type"] == "unavailable"


def test_model_name(predictor):
    result = predictor.predict("Example claim")

    assert result["model"] == "linear_svm"


@pytest.mark.parametrize("claim", [
    "",
    "   ",
    None,
    123,
])
def test_invalid_input(predictor, claim):
    with pytest.raises(ValueError):
        predictor.predict(claim)

    predictor.model.predict.assert_not_called()


def test_batch_prediction(predictor):
    predictor.model.predict.return_value = np.array([1, 5])

    results = predictor.predict_many([
        "First claim",
        "Second claim",
    ])

    assert len(results) == 2
    assert results[0]["predicted_label"] == "false"
    assert results[1]["predicted_label"] == "true"


def test_input_normalization(predictor):
    predictor.predict("  Example   claim  ")

    predictor.model.predict.assert_called_once_with(
        ["Example claim"]
    )