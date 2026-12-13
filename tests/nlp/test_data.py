import pandas as pd
import pytest

from src.nlp.data import (
    normalize_text,
    load_split,
    assert_no_overlap,
    get_label_map,
    check_label_map,
)


def test_normalize_whitespace():
    assert normalize_text(
        "  This   is a claim.  "
    ) == "This is a claim."


def test_preserve_negation():
    assert normalize_text(
        "This is not true."
    ) == "This is not true."


def test_unicode_normalization():
    assert normalize_text("Cafe\u0301") == "Café"


@pytest.mark.parametrize("value", [
    "",
    "   ",
    None,
    123,
])
def test_invalid_claim(value):
    with pytest.raises(ValueError):
        normalize_text(value)


def test_detect_overlap():
    train = pd.DataFrame({
        "clean_claim": ["Same claim"]
    })

    validation = pd.DataFrame({
        "clean_claim": ["same claim"]
    })

    with pytest.raises(ValueError):
        assert_no_overlap(train, validation)


def test_non_overlapping_claims():
    train = pd.DataFrame({
        "clean_claim": ["First claim"]
    })

    validation = pd.DataFrame({
        "clean_claim": ["Second claim"]
    })

    assert_no_overlap(train, validation)


def test_invalid_split():
    with pytest.raises(ValueError):
        load_split("unknown")


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_split(
            "train",
            tmp_path / "missing.parquet",
        )


def test_missing_columns(tmp_path):
    path = tmp_path / "invalid.parquet"

    pd.DataFrame({
        "clean_claim": ["Example"]
    }).to_parquet(path)

    with pytest.raises(ValueError):
        load_split("train", path)


def test_valid_label_map():
    df = pd.DataFrame({
        "label_id": list(range(6)),
        "original_label": [
            "pants-fire",
            "false",
            "barely-true",
            "half-true",
            "mostly-true",
            "true",
        ],
    })

    label_map = get_label_map(df)

    assert len(label_map) == 6
    assert label_map[5] == "true"


def test_inconsistent_label_map():
    df = pd.DataFrame({
        "label_id": [0],
        "original_label": ["true"],
    })

    with pytest.raises(ValueError):
        check_label_map(df, {0: "pants-fire"})