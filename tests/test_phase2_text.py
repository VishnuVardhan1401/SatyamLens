
import json

import pandas as pd
import pytest

from src.preprocessing.liar_loader import (
    load_liar_split,
)

from src.preprocessing.fever_loader import (
    load_fever_split,
)

from src.preprocessing.text_cleaner import (
    clean_text,
    clean_dataframe,
)

from src.data_validation.text_validator import (
    validate_text_dataframe,
)

from src.preprocessing.label_encoder import (
    encode_labels,
    decode_label,
)


# ==========================================
# LIAR DATASET TESTS
# ==========================================

def make_liar_row(label="true"):

    return [
        "1.json",
        label,
        "Earth orbits the Sun.",
        "science",
        "Test Speaker",
        "Researcher",
        "Texas",
        "none",
        "0",
        "0",
        "0",
        "0",
        "0",
        "Test context",
    ]


def test_liar_valid_file(tmp_path):

    path = tmp_path / "train.tsv"

    path.write_text(
        "\t".join(make_liar_row()) + "\n",
        encoding="utf-8"
    )

    df = load_liar_split(path, "train")

    assert len(df) == 1
    assert df.iloc[0]["label"] == "true"
    assert df.iloc[0]["source_dataset"] == "liar"
    assert df.iloc[0]["split"] == "train"
    assert df.iloc[0]["claim_id"] == "liar:1.json"


def test_liar_invalid_columns(tmp_path):

    path = tmp_path / "invalid.tsv"

    path.write_text(
        "1.json\ttrue\tIncomplete claim\n",
        encoding="utf-8"
    )

    with pytest.raises(ValueError):
        load_liar_split(path, "train")


def test_liar_invalid_label(tmp_path):

    path = tmp_path / "invalid.tsv"

    path.write_text(
        "\t".join(make_liar_row("unknown")) + "\n",
        encoding="utf-8"
    )

    with pytest.raises(ValueError):
        load_liar_split(path, "train")


def test_liar_missing_file(tmp_path):

    with pytest.raises(FileNotFoundError):
        load_liar_split(
            tmp_path / "missing.tsv",
            "train"
        )


# ==========================================
# FEVER DATASET TESTS
# ==========================================

def test_fever_valid_record(tmp_path):

    path = tmp_path / "train.jsonl"

    record = {
        "id": 1,
        "claim": "Earth orbits the Sun.",
        "label": "SUPPORTS",
        "evidence": [
            [[10, 20, "Earth", 0]]
        ],
    }

    path.write_text(
        json.dumps(record) + "\n",
        encoding="utf-8"
    )

    df = load_fever_split(path, "train")

    assert len(df) == 1
    assert df.iloc[0]["label"] == "SUPPORTS"
    assert df.iloc[0]["claim_id"] == "fever:1"
    assert df.iloc[0]["evidence"] == record["evidence"]


def test_fever_malformed_json(tmp_path):

    path = tmp_path / "invalid.jsonl"

    path.write_text(
        "{invalid json}\n",
        encoding="utf-8"
    )

    with pytest.raises(ValueError):
        load_fever_split(path, "train")


def test_fever_missing_training_label(tmp_path):

    path = tmp_path / "train.jsonl"

    record = {
        "id": 1,
        "claim": "Example claim."
    }

    path.write_text(
        json.dumps(record) + "\n",
        encoding="utf-8"
    )

    with pytest.raises(ValueError):
        load_fever_split(path, "train")


def test_fever_unlabelled_test_record(tmp_path):

    path = tmp_path / "test.jsonl"

    record = {
        "id": 1,
        "claim": "Example claim."
    }

    path.write_text(
        json.dumps(record) + "\n",
        encoding="utf-8"
    )

    df = load_fever_split(path, "test")

    assert len(df) == 1
    assert pd.isna(df.iloc[0]["label"])


# ==========================================
# TEXT CLEANING TESTS
# ==========================================

@pytest.mark.parametrize(
    "original, expected",
    [
        ("  Hello   world  ", "Hello world"),
        ("This is NOT true.", "This is NOT true."),
        ("The price is ₹500.", "The price is ₹500."),
        ("India in 2025.", "India in 2025."),
        ("cafe\u0301", "café"),
        ("సత్యం", "సత్యం"),
        ("Hello\nworld", "Hello world"),
    ]
)
def test_text_cleaning(original, expected):

    assert clean_text(original) == expected


@pytest.mark.parametrize(
    "value",
    [None, "", "   ", 123]
)
def test_invalid_text(value):

    with pytest.raises(ValueError):
        clean_text(value)


# ==========================================
# TEXT VALIDATION TESTS
# ==========================================

def make_text_dataframe():

    return pd.DataFrame({
        "claim_id": ["liar:1"],
        "claim": ["  Earth   orbits the Sun.  "],
        "label": ["true"],
        "source_dataset": ["liar"],
        "split": ["train"],
    })


def test_dataframe_cleaning():

    original = make_text_dataframe()

    cleaned = clean_dataframe(original)

    assert len(cleaned) == len(original)

    assert cleaned.iloc[0]["raw_claim"] == (
        original.iloc[0]["claim"]
    )

    assert cleaned.iloc[0]["clean_claim"] == (
        "Earth orbits the Sun."
    )

    assert cleaned.iloc[0]["word_count"] == 4

    assert bool(cleaned.iloc[0]["text_changed"])

    assert "clean_claim" not in original.columns


def test_valid_text_dataframe():

    cleaned = clean_dataframe(
        make_text_dataframe()
    )

    report = validate_text_dataframe(cleaned)

    assert report["validation_passed"] is True
    assert report["total_records"] == 1
    assert report["changed_claims"] == 1


def test_missing_required_column():

    cleaned = clean_dataframe(
        make_text_dataframe()
    )

    cleaned = cleaned.drop(columns=["claim_id"])

    with pytest.raises(ValueError):
        validate_text_dataframe(cleaned)


def test_incorrect_word_count():

    cleaned = clean_dataframe(
        make_text_dataframe()
    )

    cleaned["word_count"] = 999

    with pytest.raises(ValueError):
        validate_text_dataframe(cleaned)


# ==========================================
# LABEL ENCODING TESTS
# ==========================================

@pytest.mark.parametrize(
    "dataset, label, expected",
    [
        ("liar", "pants-fire", 0),
        ("liar", "false", 1),
        ("liar", "barely-true", 2),
        ("liar", "half-true", 3),
        ("liar", "mostly-true", 4),
        ("liar", "true", 5),
        ("fever", "SUPPORTS", 0),
        ("fever", "REFUTES", 1),
        ("fever", "NOT ENOUGH INFO", 2),
    ]
)
def test_label_encoding(dataset, label, expected):

    df = pd.DataFrame({
        "source_dataset": [dataset],
        "label": [label],
        "split": ["train"],
    })

    encoded = encode_labels(df)

    assert encoded.iloc[0]["label_id"] == expected

    assert encoded.iloc[0]["original_label"] == label

    assert decode_label(dataset, expected) == label


def test_invalid_label_encoding():

    df = pd.DataFrame({
        "source_dataset": ["liar"],
        "label": ["invalid"],
        "split": ["train"],
    })

    with pytest.raises(ValueError):
        encode_labels(df)


def test_unlabelled_fever_encoding():

    df = pd.DataFrame({
        "source_dataset": ["fever"],
        "label": [None],
        "split": ["test"],
    })

    encoded = encode_labels(df)

    assert pd.isna(encoded.iloc[0]["label_id"])
