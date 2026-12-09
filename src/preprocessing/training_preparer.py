
import pandas as pd


def prepare_training_data(
    df: pd.DataFrame,
    dataset_name: str
):
    """
    Prepare a separate training-only dataset.

    Preserve the original benchmark records.
    Never use evaluation labels to resolve
    training label conflicts.
    """

    if dataset_name not in {"liar", "fever"}:
        raise ValueError("Unsupported dataset")

    train = df[df["split"].eq("train")].copy()

    evaluation = df[
        df["split"].isin(["validation", "test"])
    ]

    if train.empty or evaluation.empty:
        raise ValueError("Required splits are missing")

    # Track one primary exclusion reason per row
    reasons = pd.Series(
        "",
        index=train.index,
        dtype="object"
    )

    # Detect training/evaluation overlap
    overlap_text = train["claim_hash"].isin(
        evaluation["claim_hash"]
    )

    overlap_id = train["claim_id"].isin(
        evaluation["claim_id"]
    )

    reasons.loc[
        overlap_text | overlap_id
    ] = "evaluation_overlap"

    # Repeated IDs within training
    duplicate_ids = train["claim_id"].duplicated(
        keep=False
    )

    reasons.loc[
        reasons.eq("") & duplicate_ids
    ] = "duplicate_training_id"

    # Detect conflicting labels using training only
    conflicting = (
        train.groupby("claim_hash")["label_id"]
        .transform("nunique")
        .gt(1)
    )

    reasons.loc[
        reasons.eq("") & conflicting
    ] = "conflicting_training_labels"

    # Do not include unlabelled training records
    reasons.loc[
        reasons.eq("") & train["label_id"].isna()
    ] = "missing_training_label"

    # Deduplicate remaining compatible records
    eligible = train.loc[reasons.eq("")]

    if dataset_name == "liar":

        duplicate_keys = [
            "claim_hash",
            "label_id"
        ]

    else:

        if "evidence_json" not in train.columns:
            raise ValueError(
                "FEVER evidence_json is missing"
            )

        duplicate_keys = [
            "claim_hash",
            "label_id",
            "evidence_json",
        ]

    repeated = eligible.duplicated(
        subset=duplicate_keys,
        keep="first"
    )

    duplicate_indices = eligible.index[repeated]

    reasons.loc[
        duplicate_indices
    ] = "compatible_duplicate"

    # Separate retained and excluded records
    retained = train.loc[
        reasons.eq("")
    ].copy()

    excluded = train.loc[
        reasons.ne(""),
        [
            "claim_id",
            "claim_hash",
            "source_dataset",
            "split",
        ]
    ].copy()

    excluded["exclusion_reason"] = reasons.loc[
        excluded.index
    ]

    # Integrity checks
    if len(train) != len(retained) + len(excluded):
        raise ValueError("Record accounting failed")

    if retained.empty:
        raise ValueError("No training records retained")

    if retained["claim_hash"].isin(
        evaluation["claim_hash"]
    ).any():
        raise ValueError("Text leakage detected")

    if retained["claim_id"].isin(
        evaluation["claim_id"]
    ).any():
        raise ValueError("ID leakage detected")

    if retained["claim_id"].duplicated().any():
        raise ValueError("Duplicate training IDs")

    if retained.groupby(
        "claim_hash"
    )["label_id"].nunique().gt(1).any():
        raise ValueError("Conflicting training labels")

    if retained.duplicated(
        subset=duplicate_keys
    ).any():
        raise ValueError("Compatible duplicates remain")

    report = {
        "source_dataset": dataset_name,

        "original_training_records": int(len(train)),

        "retained_training_records": int(
            len(retained)
        ),

        "excluded_training_records": int(
            len(excluded)
        ),

        "exclusion_reasons": {
            str(reason): int(count)
            for reason, count in
            excluded["exclusion_reason"]
            .value_counts().items()
        },

        "retention_percentage": round(
            len(retained) / len(train) * 100,
            4
        ),

        "retained_label_distribution": {
            str(label): int(count)
            for label, count in
            retained["original_label"]
            .value_counts().items()
        },

        "exact_training_evaluation_text_overlap": 0,

        "exact_training_evaluation_id_overlap": 0,

        "validation_and_test_modified": False,
    }

    return retained, excluded, report
