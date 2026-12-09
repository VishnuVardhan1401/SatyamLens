
import hashlib

import pandas as pd


def generate_claim_hash(text: str) -> str:
    """
    Generate a deterministic SHA-256 hash of
    normalized claim text.
    """

    if not isinstance(text, str):
        raise ValueError("Claim must be a string")

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def detect_duplicates(df: pd.DataFrame):
    """
    Detect repeated claims, conflicting labels,
    duplicate IDs and cross-split overlap.

    Does not delete any records.
    """

    required = {
        "claim_id",
        "clean_claim",
        "label",
        "source_dataset",
        "split",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if df.empty:
        raise ValueError("Dataset cannot be empty")

    audited = df.copy()

    # Generate text fingerprints
    audited["claim_hash"] = (
        audited["clean_claim"].apply(
            generate_claim_hash
        )
    )

    # Detect duplicate IDs across all splits
    audited["duplicate_id"] = audited.duplicated(
        subset=["source_dataset", "claim_id"],
        keep=False
    )

    # Detect repeated text within a split
    within_split_keys = [
        "source_dataset",
        "split",
        "claim_hash",
    ]

    audited["duplicate_within_split"] = (
        audited.duplicated(
            subset=within_split_keys,
            keep=False
        )
    )

    # Group identical claims within each dataset
    grouped = audited.groupby(
        ["source_dataset", "claim_hash"],
        sort=False
    )

    # Detect conflicting truthfulness labels
    audited["conflicting_label"] = (
        grouped["label"]
        .transform("nunique")
        .gt(1)
    )

    # Detect text appearing in multiple splits
    audited["cross_split_duplicate"] = (
        grouped["split"]
        .transform("nunique")
        .gt(1)
    )

    # Flag repeated IDs appearing across splits
    id_groups = audited.groupby(
        ["source_dataset", "claim_id"],
        sort=False
    )

    audited["cross_split_id"] = (
        id_groups["split"]
        .transform("nunique")
        .gt(1)
    )

    # Identify distinct repeated occurrences
    repeated_occurrences = audited.duplicated(
        subset=within_split_keys,
        keep="first"
    )

    # Mark records that need further investigation
    audited["requires_review"] = (
        audited["duplicate_id"]
        | audited["duplicate_within_split"]
        | audited["conflicting_label"]
        | audited["cross_split_duplicate"]
        | audited["cross_split_id"]
    )

    report = {
        "total_records": int(len(audited)),

        "duplicate_id_rows": int(
            audited["duplicate_id"].sum()
        ),

        "within_split_duplicate_occurrences": int(
            repeated_occurrences.sum()
        ),

        "within_split_duplicate_rows": int(
            audited["duplicate_within_split"].sum()
        ),

        "conflicting_label_rows": int(
            audited["conflicting_label"].sum()
        ),

        "conflicting_claim_groups": int(
            audited.loc[
                audited["conflicting_label"],
                ["source_dataset", "claim_hash"]
            ].drop_duplicates().shape[0]
        ),

        "cross_split_duplicate_rows": int(
            audited["cross_split_duplicate"].sum()
        ),

        "cross_split_claim_groups": int(
            audited.loc[
                audited["cross_split_duplicate"],
                ["source_dataset", "claim_hash"]
            ].drop_duplicates().shape[0]
        ),

        "cross_split_id_rows": int(
            audited["cross_split_id"].sum()
        ),

        "records_requiring_review": int(
            audited["requires_review"].sum()
        ),

        "records_removed": 0,

        "audit_completed": True,
    }

    return audited, report
