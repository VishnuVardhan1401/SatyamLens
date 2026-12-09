
import json

import pandas as pd
import pytest

from src.preprocessing.deduplicator import (
    generate_claim_hash,
    detect_duplicates,
)

from src.preprocessing.label_encoder import (
    encode_labels,
)

from src.preprocessing.training_preparer import (
    prepare_training_data,
)

from src.preprocessing.split_validator import (
    validate_text_splits,
)

from scripts.run_text_pipeline import (
    serialize_evidence,
)


def make_record(
    claim_id,
    text,
    label="true",
    split="train",
    dataset="liar",
    evidence=None
):

    return {
        "claim_id": f"{dataset}:{claim_id}",
        "raw_claim": text,
        "clean_claim": text,
        "claim_hash": generate_claim_hash(text),
        "label": label,
        "source_dataset": dataset,
        "split": split,
        "evidence_json": serialize_evidence(
            evidence
        ),
    }


def make_dataframe(records):

    return encode_labels(
        pd.DataFrame(records)
    )


# ==========================================
# DUPLICATE DETECTION TESTS
# ==========================================

def test_claim_hash_deterministic():

    assert generate_claim_hash("Hello") == (
        generate_claim_hash("Hello")
    )

    assert generate_claim_hash("Hello") != (
        generate_claim_hash("World")
    )

    assert len(generate_claim_hash("Hello")) == 64


def test_duplicate_detection():

    df = make_dataframe([
        make_record(1, "Claim A"),
        make_record(2, "Claim A"),
        make_record(3, "Claim B"),
    ])

    audited, report = detect_duplicates(df)

    assert len(audited) == 3

    assert report[
        "within_split_duplicate_occurrences"
    ] == 1

    assert report[
        "within_split_duplicate_rows"
    ] == 2

    assert report["records_removed"] == 0


def test_conflicting_labels():

    df = make_dataframe([
        make_record(1, "Claim A", "true"),
        make_record(2, "Claim A", "false"),
    ])

    audited, report = detect_duplicates(df)

    assert report["conflicting_label_rows"] == 2

    assert report["conflicting_claim_groups"] == 1

    assert audited["conflicting_label"].all()


def test_cross_split_duplicates():

    df = make_dataframe([
        make_record(1, "Claim A"),
        make_record(
            2, "Claim A", split="test"
        ),
    ])

    audited, report = detect_duplicates(df)

    assert report[
        "cross_split_duplicate_rows"
    ] == 2

    assert report[
        "cross_split_claim_groups"
    ] == 1


# ==========================================
# TRAINING PREPARATION TESTS
# ==========================================

def test_liar_training_preparation():

    df = make_dataframe([
        make_record(1, "Claim A"),
        make_record(2, "Claim A"),

        make_record(3, "Claim B", "true"),
        make_record(4, "Claim B", "false"),

        make_record(5, "Claim C"),

        make_record(6, "Claim D"),

        make_record(
            7, "Claim C", split="test"
        ),
    ])

    retained, excluded, report = (
        prepare_training_data(df, "liar")
    )

    assert len(retained) == 2
    assert len(excluded) == 4

    assert report[
        "original_training_records"
    ] == 6

    assert report[
        "exclusion_reasons"
    ] == {
        "compatible_duplicate": 1,
        "conflicting_training_labels": 2,
        "evaluation_overlap": 1,
    }

    assert set(retained["clean_claim"]) == {
        "Claim A",
        "Claim D",
    }

    assert len(df) == 7


def test_fever_preserves_distinct_evidence():

    evidence_a = [
        [[10, 20, "Earth", 0]]
    ]

    evidence_b = [
        [[11, 21, "Earth", 1]]
    ]

    df = make_dataframe([
        make_record(
            1, "Claim A", "SUPPORTS",
            dataset="fever",
            evidence=evidence_a
        ),

        make_record(
            2, "Claim A", "SUPPORTS",
            dataset="fever",
            evidence=evidence_b
        ),

        make_record(
            3, "Claim A", "SUPPORTS",
            dataset="fever",
            evidence=evidence_a
        ),

        make_record(
            4, "Claim B", "REFUTES",
            split="test",
            dataset="fever"
        ),
    ])

    retained, excluded, report = (
        prepare_training_data(df, "fever")
    )

    assert len(retained) == 2
    assert len(excluded) == 1

    assert retained["evidence_json"].nunique() == 2

    assert report["exclusion_reasons"] == {
        "compatible_duplicate": 1
    }


def test_evidence_serialization():

    evidence = [
        [[1, 2, "Earth", 3]],
        [[4, 5, None, None]],
    ]

    serialized = serialize_evidence(evidence)

    assert json.loads(serialized) == evidence

    assert serialize_evidence(None) is None


# ==========================================
# TEXT SPLIT VALIDATION TESTS
# ==========================================

@pytest.fixture
def independent_splits():

    train = make_dataframe([
        make_record(1, "Claim A")
    ])

    validation = make_dataframe([
        make_record(
            2, "Claim B", split="validation"
        )
    ])

    test = make_dataframe([
        make_record(
            3, "Claim C", split="test"
        )
    ])

    return train, validation, test


def test_valid_text_splits(independent_splits):

    train, validation, test = independent_splits

    report = validate_text_splits(
        train, validation, test, "liar"
    )

    assert report[
        "exact_split_validation_passed"
    ] is True


def test_text_leakage_rejected(independent_splits):

    train, validation, test = independent_splits

    test = make_dataframe([
        make_record(
            4, "Claim A", split="test"
        )
    ])

    with pytest.raises(
        ValueError,
        match="Text leakage detected"
    ):

        validate_text_splits(
            train, validation, test, "liar"
        )


def test_id_leakage_rejected(independent_splits):

    train, validation, test = independent_splits

    test = make_dataframe([
        make_record(
            1, "Different claim", split="test"
        )
    ])

    with pytest.raises(
        ValueError,
        match="ID leakage detected"
    ):

        validate_text_splits(
            train, validation, test, "liar"
        )


def test_invalid_hash_rejected(independent_splits):

    train, validation, test = independent_splits

    test["claim_hash"] = "incorrect_hash"

    with pytest.raises(
        ValueError,
        match="Incorrect claim hash"
    ):

        validate_text_splits(
            train, validation, test, "liar"
        )


def test_case_insensitive_overlap(independent_splits):

    train, validation, test = independent_splits

    test = make_dataframe([
        make_record(
            4, "CLAIM A", split="test"
        )
    ])

    report = validate_text_splits(
        train, validation, test, "liar"
    )

    overlap = report["pairwise_overlap"][
        "train_vs_test"
    ]

    assert overlap["exact_claim_overlap"] == 0

    assert overlap["case_insensitive_overlap"] == 1
