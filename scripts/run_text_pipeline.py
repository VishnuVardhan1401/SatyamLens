
from pathlib import Path
import json

import pandas as pd

from src.preprocessing.liar_loader import (
    load_liar_dataset,
)

from src.preprocessing.fever_loader import (
    load_fever_dataset,
)

from src.preprocessing.text_cleaner import (
    clean_dataframe,
)

from src.data_validation.text_validator import (
    validate_text_dataframe,
)

from src.preprocessing.label_encoder import (
    encode_labels,
)

from src.preprocessing.deduplicator import (
    detect_duplicates,
)

from src.preprocessing.training_preparer import (
    prepare_training_data,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "processed" / "text"
)

REPORT_DIR = (
    PROJECT_ROOT / "artifacts" / "reports"
)


CORE_COLUMNS = [
    "id",
    "claim_id",
    "source_dataset",
    "split",
    "raw_claim",
    "clean_claim",
    "original_label",
    "label_id",
    "char_count",
    "word_count",
    "text_changed",
    "claim_hash",
    "duplicate_id",
    "duplicate_within_split",
    "conflicting_label",
    "cross_split_duplicate",
    "cross_split_id",
    "requires_review",
]


def serialize_evidence(evidence):
    """
    Preserve nested FEVER evidence as JSON.

    JSON strings avoid Parquet conversion problems
    caused by mixed integers, strings and nulls
    inside nested evidence lists.
    """

    if isinstance(evidence, list):
        return json.dumps(
            evidence,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":")
        )

    if evidence is None or pd.isna(evidence):
        return None

    raise ValueError("Unsupported evidence format")


def build_export_dataframe(df):
    """
    Create a stable, Parquet-compatible schema.
    Preserve additional source metadata as JSON.
    """

    exported = df[CORE_COLUMNS].copy()

    if "evidence" in df.columns:

        exported["evidence_json"] = (
            df["evidence"]
            .apply(serialize_evidence)
        )

    else:

        exported["evidence_json"] = pd.Series(
            None,
            index=df.index,
            dtype="string"
        )

    excluded_columns = set(CORE_COLUMNS) | {
        "claim",
        "label",
        "evidence",
    }

    metadata_columns = [
        column for column in df.columns
        if column not in excluded_columns
    ]

    if metadata_columns:

        metadata = df[metadata_columns].to_json(
            orient="records",
            lines=True,
            force_ascii=False,
            double_precision=15
        )

        metadata_records = (
            metadata.rstrip("\n").split("\n")
        )

        if len(metadata_records) != len(df):
            raise ValueError(
                "Metadata serialization failed"
            )

        exported["metadata_json"] = metadata_records

    else:

        exported["metadata_json"] = "{}"

    exported["evidence_json"] = (
        exported["evidence_json"].astype("string")
    )

    exported["label_id"] = (
        exported["label_id"].astype("Int64")
    )

    return exported


def save_parquet(df, path):
    """
    Export a compressed Parquet file and verify
    that the resulting file can be read back.
    """

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = path.with_suffix(
        ".parquet.tmp"
    )

    df.to_parquet(
        temporary_path,
        engine="pyarrow",
        compression="snappy",
        index=False
    )

    restored = pd.read_parquet(
        temporary_path,
        engine="pyarrow"
    )

    if len(restored) != len(df):
        raise ValueError(
            f"Export record mismatch: {path}"
        )

    if list(restored.columns) != list(df.columns):
        raise ValueError(
            f"Export schema mismatch: {path}"
        )

    if restored["claim_id"].tolist() != (
        df["claim_id"].tolist()
    ):
        raise ValueError(
            f"Claim ID mismatch: {path}"
        )

    if "evidence_json" in df.columns:

        if restored["evidence_json"].fillna("").tolist() != (
            df["evidence_json"].fillna("").tolist()
        ):
            raise ValueError(
                f"Evidence mismatch: {path}"
            )

    if "label_id" in df.columns:

        if restored["label_id"].fillna(-1).tolist() != (
            df["label_id"].fillna(-1).tolist()
        ):
            raise ValueError(
                f"Label mismatch: {path}"
            )

    temporary_path.replace(path)

    print(
        f"Exported: {path.relative_to(PROJECT_ROOT)}"
        f" | Records: {len(df):,}"
    )


def prepare_dataset(loader):

    raw_splits = loader()

    processed = []

    for split_name, raw_df in raw_splits.items():

        cleaned = clean_dataframe(raw_df)

        validate_text_dataframe(cleaned)

        encoded = encode_labels(cleaned)

        if len(raw_df) != len(encoded):
            raise ValueError(
                "Unexpected loss during preprocessing"
            )

        processed.append(encoded)

    combined = pd.concat(
        processed,
        ignore_index=True
    )

    audited, audit_report = detect_duplicates(
        combined
    )

    return audited, audit_report


def evaluation_overlap_report(df):

    validation = df[
        df["split"].eq("validation")
    ]

    test = df[
        df["split"].eq("test")
    ]

    shared_hashes = set(
        validation["claim_hash"]
    ) & set(test["claim_hash"])

    shared_ids = set(
        validation["claim_id"]
    ) & set(test["claim_id"])

    return {
        "shared_validation_test_claim_groups": (
            len(shared_hashes)
        ),

        "shared_validation_test_ids": (
            len(shared_ids)
        ),
    }


def process_dataset(dataset_name, loader):

    print("\n" + "=" * 60)
    print(f"PROCESSING {dataset_name.upper()}")
    print("=" * 60)

    audited, audit_report = prepare_dataset(
        loader
    )

    exported = build_export_dataframe(audited)

    dataset_dir = OUTPUT_DIR / dataset_name

    benchmark_counts = {}

    # Export all original benchmark splits
    for split_name in [
        "train",
        "validation",
        "test"
    ]:

        split_df = exported[
            exported["split"].eq(split_name)
        ]

        output_path = (
            dataset_dir /
            f"{split_name}.parquet"
        )

        save_parquet(
            split_df,
            output_path
        )

        benchmark_counts[split_name] = int(
            len(split_df)
        )

    # Create separately filtered training data
    retained, excluded, training_report = (
        prepare_training_data(
            exported,
            dataset_name
        )
    )

    save_parquet(
        retained,
        dataset_dir /
        "training_ready" /
        "train.parquet"
    )

    save_parquet(
        excluded,
        dataset_dir /
        "quarantine" /
        "train_exclusions.parquet"
    )

    report = {
        "source_dataset": dataset_name,

        "benchmark_total_records": int(
            len(exported)
        ),

        "benchmark_split_counts": benchmark_counts,

        "benchmark_records_removed": 0,

        "duplicate_audit": audit_report,

        "training_preparation": training_report,

        "evaluation_overlap": (
            evaluation_overlap_report(exported)
        ),

        "evidence_storage": (
            "JSON-serialized original annotations"
            if dataset_name == "fever"
            else "Not applicable"
        ),

        "export_completed": True,
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = (
        REPORT_DIR /
        f"{dataset_name}_export_report.json"
    )

    with report_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    print("\nTRAINING PREPARATION REPORT")

    print(
        json.dumps(
            training_report,
            indent=4
        )
    )

    return report


def main():

    print("=" * 60)
    print("SATYAMLENS - Text Dataset Export Pipeline")
    print("=" * 60)

    loaders = {
        "liar": load_liar_dataset,
        "fever": load_fever_dataset,
    }

    reports = {}

    for dataset_name, loader in loaders.items():

        reports[dataset_name] = process_dataset(
            dataset_name,
            loader
        )

    summary = {
        "project": "SATYAMLENS",

        "phase": "2.10",

        "benchmark_total_records": sum(
            report["benchmark_total_records"]
            for report in reports.values()
        ),

        "benchmark_records_removed": 0,

        "original_training_records": sum(
            report["training_preparation"][
                "original_training_records"
            ]
            for report in reports.values()
        ),

        "training_ready_records": sum(
            report["training_preparation"][
                "retained_training_records"
            ]
            for report in reports.values()
        ),

        "excluded_training_records": sum(
            report["training_preparation"][
                "excluded_training_records"
            ]
            for report in reports.values()
        ),

        "datasets": reports,

        "export_completed": True,
    }

    if (
        summary["training_ready_records"]
        + summary["excluded_training_records"]
        != summary["original_training_records"]
    ):
        raise ValueError(
            "Training record accounting failed"
        )

    summary_path = (
        REPORT_DIR /
        "text_export_summary.json"
    )

    with summary_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n" + "=" * 60)
    print("FINAL TEXT DATASET EXPORT SUMMARY")
    print("=" * 60)

    print(
        "Benchmark records:",
        f"{summary['benchmark_total_records']:,}"
    )

    print(
        "Original training records:",
        f"{summary['original_training_records']:,}"
    )

    print(
        "Training-ready records:",
        f"{summary['training_ready_records']:,}"
    )

    print(
        "Excluded training records:",
        f"{summary['excluded_training_records']:,}"
    )

    print("Benchmark records removed: 0")

    print(
        "Report saved:",
        summary_path.relative_to(PROJECT_ROOT)
    )

    print("\nText dataset export completed!")


if __name__ == "__main__":
    main()
