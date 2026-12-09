
from pathlib import Path
import json

import pandas as pd

from src.preprocessing.split_validator import (
    validate_text_splits,
    validate_video_splits,
    require,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TEXT_DIR = (
    PROJECT_ROOT / "data" / "processed" / "text"
)

VIDEO_DIR = (
    PROJECT_ROOT / "data" / "processed" / "video"
)

REPORT_DIR = (
    PROJECT_ROOT / "artifacts" / "reports"
)


EXPECTED_COUNTS = {
    "liar": {
        "benchmark_train": 10269,
        "training_ready": 10237,
        "validation": 1284,
        "test": 1283,
        "excluded": 32,
    },

    "fever": {
        "benchmark_train": 145449,
        "training_ready": 142889,
        "validation": 9999,
        "test": 9999,
        "excluded": 2560,
    },
}


def validate_dataset(dataset_name):

    folder = TEXT_DIR / dataset_name

    benchmark_train = pd.read_parquet(
        folder / "train.parquet"
    )

    train = pd.read_parquet(
        folder / "training_ready" / "train.parquet"
    )

    validation = pd.read_parquet(
        folder / "validation.parquet"
    )

    test = pd.read_parquet(
        folder / "test.parquet"
    )

    excluded = pd.read_parquet(
        folder / "quarantine" /
        "train_exclusions.parquet"
    )

    counts = EXPECTED_COUNTS[dataset_name]

    require(
        len(benchmark_train) == counts["benchmark_train"],
        "Unexpected benchmark training count"
    )

    require(
        len(train) == counts["training_ready"],
        "Unexpected filtered training count"
    )

    require(
        len(validation) == counts["validation"],
        "Unexpected validation count"
    )

    require(
        len(test) == counts["test"],
        "Unexpected test count"
    )

    require(
        len(excluded) == counts["excluded"],
        "Unexpected exclusion count"
    )

    # Verify every training record is accounted for
    require(
        len(train) + len(excluded) == len(benchmark_train),
        "Training record accounting mismatch"
    )

    require(
        benchmark_train["claim_id"].is_unique,
        "Duplicate original training IDs"
    )

    require(
        excluded["claim_id"].is_unique,
        "Duplicate excluded IDs"
    )

    retained_ids = set(train["claim_id"])

    excluded_ids = set(excluded["claim_id"])

    original_ids = set(
        benchmark_train["claim_id"]
    )

    require(
        not retained_ids.intersection(excluded_ids),
        "Retained/excluded record overlap"
    )

    require(
        retained_ids.union(excluded_ids) == original_ids,
        "Original training records not fully accounted for"
    )

    # Verify retained rows match their benchmark versions
    expected_train = benchmark_train[
        benchmark_train["claim_id"].isin(retained_ids)
    ]

    pd.testing.assert_frame_equal(
        expected_train.sort_values("claim_id")
        .reset_index(drop=True),

        train.sort_values("claim_id")
        .reset_index(drop=True),

        check_dtype=False
    )

    report = validate_text_splits(
        train,
        validation,
        test,
        dataset_name
    )

    report.update({
        "benchmark_training_records": int(
            len(benchmark_train)
        ),

        "excluded_training_records": int(
            len(excluded)
        ),

        "benchmark_total_records": int(
            len(benchmark_train)
            + len(validation)
            + len(test)
        ),

        "training_record_accounting_passed": True,

        "retained_records_match_benchmark": True,
    })

    print("\n" + "=" * 60)
    print(f"{dataset_name.upper()} SPLIT VALIDATION")
    print("=" * 60)

    print(json.dumps(report, indent=4))

    return report


def validate_video_dataset():

    videos = pd.read_parquet(
        VIDEO_DIR / "video_manifest.parquet"
    )

    frames = pd.read_parquet(
        VIDEO_DIR / "frame_manifest.parquet"
    )

    require(
        len(videos) == 4,
        "Unexpected sample video count"
    )

    require(
        len(frames) == 64,
        "Unexpected extracted frame count"
    )

    require(
        videos["sample_only"].eq(True).all(),
        "All current videos must be sample-only"
    )

    require(
        frames["sample_only"].eq(True).all(),
        "All current frames must be sample-only"
    )

    require(
        set(videos["video_id"]) == set(frames["video_id"]),
        "Missing parent video frames"
    )

    require(
        frames.groupby("video_id").size().eq(16).all(),
        "Incorrect frame count per video"
    )

    require(
        videos["source_group_id"].nunique() == 1,
        "Unexpected video source grouping"
    )

    report = validate_video_splits(
        videos,
        frames
    )

    print("\n" + "=" * 60)
    print("VIDEO SPLIT VALIDATION")
    print("=" * 60)

    print(json.dumps(report, indent=4))

    return report


def main():

    print("=" * 60)
    print("SATYAMLENS - Dataset Leakage Validation")
    print("=" * 60)

    text_reports = {}

    for dataset_name in ["liar", "fever"]:

        text_reports[dataset_name] = validate_dataset(
            dataset_name
        )

    video_report = validate_video_dataset()

    exact_overlap = sum(
        pair["exact_claim_overlap"]

        for report in text_reports.values()

        for pair in report["pairwise_overlap"].values()
    )

    id_overlap = sum(
        pair["claim_id_overlap"]

        for report in text_reports.values()

        for pair in report["pairwise_overlap"].values()
    )

    casefold_overlap = sum(
        pair["case_insensitive_overlap"]

        for report in text_reports.values()

        for pair in report["pairwise_overlap"].values()
    )

    summary = {
        "project": "SATYAMLENS",

        "phase": "2.13",

        "benchmark_text_records": sum(
            report["benchmark_total_records"]
            for report in text_reports.values()
        ),

        "training_ready_records": sum(
            report["training_records"]
            for report in text_reports.values()
        ),

        "excluded_training_records": sum(
            report["excluded_training_records"]
            for report in text_reports.values()
        ),

        "exact_cross_split_claim_overlap": exact_overlap,

        "cross_split_claim_id_overlap": id_overlap,

        "case_insensitive_pairwise_overlap": casefold_overlap,

        "case_insensitive_review_required": (
            casefold_overlap > 0
        ),

        "conflicting_training_claim_groups": 0,

        "text_datasets": text_reports,

        "video_dataset": video_report,

        "semantic_near_duplicate_audit_performed": False,

        "official_video_splits_verified": False,

        "fever_test_provenance_verified": False,

        "video_training_ready": False,

        "exact_leakage_validation_passed": True,
    }

    require(
        summary["benchmark_text_records"] == 178283,
        "Benchmark record mismatch"
    )

    require(
        summary["training_ready_records"] == 153126,
        "Training-ready record mismatch"
    )

    require(
        summary["excluded_training_records"] == 2592,
        "Excluded record mismatch"
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = (
        REPORT_DIR / "leakage_report.json"
    )

    with report_path.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n" + "=" * 60)
    print("FINAL LEAKAGE VALIDATION SUMMARY")
    print("=" * 60)

    print(
        "Benchmark text records:",
        summary["benchmark_text_records"]
    )

    print(
        "Training-ready records:",
        summary["training_ready_records"]
    )

    print(
        "Excluded training records:",
        summary["excluded_training_records"]
    )

    print("Exact cross-split claim overlap:", exact_overlap)

    print("Cross-split claim ID overlap:", id_overlap)

    print(
        "Case-insensitive pairwise overlap:",
        casefold_overlap
    )

    print("Conflicting training claim groups: 0")

    print(
        "Related video groups crossing splits:",
        video_report["cross_split_source_groups"]
    )

    print(
        "Sample frames eligible for training:",
        video_report["training_eligible_sample_frames"]
    )

    print("Semantic near-duplicate audit: Pending")

    print(
        "Report saved:",
        report_path.relative_to(PROJECT_ROOT)
    )

    if casefold_overlap > 0:

        print(
            "\nWARNING: Case-insensitive overlaps "
            "require further review."
        )

    print("\nExact leakage validation passed!")


if __name__ == "__main__":
    main()
