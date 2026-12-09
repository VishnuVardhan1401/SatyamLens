
import pandas as pd


REQUIRED_COLUMNS = {
    "claim_id",
    "claim",
    "raw_claim",
    "clean_claim",
    "label",
    "source_dataset",
    "split",
    "char_count",
    "word_count",
    "text_changed",
}


VALID_SPLITS = {
    "train",
    "validation",
    "test",
}


VALID_DATASETS = {
    "liar",
    "fever",
}


VALID_LABELS = {
    "liar": {
        "pants-fire",
        "false",
        "barely-true",
        "half-true",
        "mostly-true",
        "true",
    },
    "fever": {
        "SUPPORTS",
        "REFUTES",
        "NOT ENOUGH INFO",
    },
}


def validate_text_dataframe(df: pd.DataFrame) -> dict:
    """
    Validate cleaned text records and return
    a machine-readable quality report.
    """

    missing_columns = REQUIRED_COLUMNS - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("Dataset cannot be empty")

    # Check required text fields
    for column in [
        "claim_id",
        "claim",
        "raw_claim",
        "clean_claim",
    ]:

        invalid = ~df[column].apply(
            lambda value: (
                isinstance(value, str)
                and bool(value.strip())
            )
        )

        if invalid.any():
            raise ValueError(
                f"Invalid values in {column}: "
                f"{int(invalid.sum())}"
            )

    # Validate dataset and split names
    if not df["source_dataset"].isin(
        VALID_DATASETS
    ).all():
        raise ValueError("Invalid source dataset")

    if not df["split"].isin(VALID_SPLITS).all():
        raise ValueError("Invalid dataset split")

    # Validate labels for each dataset
    for dataset_name, group in df.groupby(
        "source_dataset"
    ):

        labelled = group["label"].notna()

        invalid_labels = (
            labelled
            & ~group["label"].isin(
                VALID_LABELS[dataset_name]
            )
        )

        if invalid_labels.any():
            raise ValueError(
                f"Invalid labels in {dataset_name}"
            )

        # Only FEVER test records may be unlabelled
        allowed_unlabelled = (
            (dataset_name == "fever")
            & group["split"].eq("test")
        )

        invalid_missing = (
            ~labelled & ~allowed_unlabelled
        )

        if invalid_missing.any():
            raise ValueError(
                f"Missing required labels in "
                f"{dataset_name}"
            )

    # Verify text counts
    expected_chars = df["clean_claim"].str.len()

    expected_words = (
        df["clean_claim"].str.split().str.len()
    )

    if not df["char_count"].eq(expected_chars).all():
        raise ValueError("Incorrect character counts")

    if not df["word_count"].eq(expected_words).all():
        raise ValueError("Incorrect word counts")

    # Ensure original claim was preserved
    if not df["claim"].eq(df["raw_claim"]).all():
        raise ValueError("Original claims were modified")

    expected_changes = (
        df["raw_claim"] != df["clean_claim"]
    )

    if not df["text_changed"].eq(
        expected_changes
    ).all():
        raise ValueError("Incorrect change flags")

    report = {
        "total_records": int(len(df)),
        "changed_claims": int(
            df["text_changed"].sum()
        ),
        "unchanged_claims": int(
            (~expected_changes).sum()
        ),
        "duplicate_ids": int(
            df["claim_id"].duplicated().sum()
        ),
        "duplicate_clean_claims": int(
            df["clean_claim"].duplicated().sum()
        ),
        "missing_labels": int(
            df["label"].isna().sum()
        ),
        "average_word_count": round(
            float(df["word_count"].mean()), 2
        ),
        "maximum_word_count": int(
            df["word_count"].max()
        ),
        "minimum_word_count": int(
            df["word_count"].min()
        ),
        "validation_passed": True,
    }

    return report
