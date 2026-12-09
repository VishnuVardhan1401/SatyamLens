
from pathlib import Path
import json


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = PROJECT_ROOT / "artifacts" / "reports"


def load_report(filename):

    path = REPORT_DIR / filename

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing report: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def main():

    duplicates = load_report(
        "duplicate_audit_summary.json"
    )

    eda = load_report(
        "eda_summary.json"
    )

    text = load_report(
        "text_export_summary.json"
    )

    video = load_report(
        "video_preprocessing_report.json"
    )

    leakage = load_report(
        "leakage_report.json"
    )

    tests = load_report(
        "automated_test_summary.json"
    )

    summary = {
        "project": "SATYAMLENS",
        "phase": "2",
        "planned_release": "v0.2.0",

        "text_preprocessing": {
            "benchmark_records":
                text["benchmark_total_records"],

            "original_training_records":
                text["original_training_records"],

            "training_ready_records":
                text["training_ready_records"],

            "excluded_training_records":
                text["excluded_training_records"],

            "benchmark_records_removed":
                text["benchmark_records_removed"],

            "modified_claims":
                eda["liar"]["modified_claims"]
                + eda["fever"]["modified_claims"],

            "duplicate_occurrences":
                duplicates[
                    "within_split_duplicate_occurrences"
                ],

            "conflicting_label_rows":
                duplicates["conflicting_label_rows"],

            "flagged_records":
                duplicates["records_requiring_review"],
        },

        "video_preprocessing": {
            "validated_videos":
                video["fully_decoded_videos"],

            "decoded_frames":
                video["total_decoded_frames"],

            "extracted_frames":
                video["total_extracted_frames"],

            "real_frames":
                video["real_frames"],

            "fake_frames":
                video["fake_frames"],

            "source_groups":
                video["source_groups"],

            "training_eligible":
                video["training_eligible"],
        },

        "leakage_validation": {
            "exact_claim_overlap":
                leakage[
                    "exact_cross_split_claim_overlap"
                ],

            "claim_id_overlap":
                leakage[
                    "cross_split_claim_id_overlap"
                ],

            "case_insensitive_overlap":
                leakage[
                    "case_insensitive_pairwise_overlap"
                ],

            "semantic_audit_performed":
                leakage[
                    "semantic_near_duplicate_audit_performed"
                ],

            "validation_passed":
                leakage[
                    "exact_leakage_validation_passed"
                ],
        },

        "automated_testing": {
            "total_tests": tests["total_tests"],
            "passed": tests["passed"],
            "failures": tests["failures"],
            "errors": tests["errors"],
            "skipped": tests["skipped"],
            "all_tests_passed": tests["all_tests_passed"],
        },

        "limitations": {
            "fever_test_provenance_verified":
                leakage["fever_test_provenance_verified"],

            "official_video_splits_verified":
                leakage["official_video_splits_verified"],

            "video_training_ready":
                leakage["video_training_ready"],

            "face_detection_performed":
                video["face_detection_performed"],

            "semantic_near_duplicate_audit_performed":
                leakage[
                    "semantic_near_duplicate_audit_performed"
                ],
        },
    }

    checks = [
        duplicates["audit_completed"],
        eda["eda_completed"],
        text["export_completed"],
        video["pipeline_completed"],
        leakage["exact_leakage_validation_passed"],
        tests["all_tests_passed"],

        text["benchmark_total_records"]
        == leakage["benchmark_text_records"]
        == duplicates["total_records"]
        == eda["total_records"]
        == 178283,

        text["training_ready_records"]
        == leakage["training_ready_records"]
        == 153126,

        text["excluded_training_records"]
        == leakage["excluded_training_records"]
        == 2592,

        text["training_ready_records"]
        + text["excluded_training_records"]
        == text["original_training_records"],

        text["benchmark_records_removed"] == 0,

        video["total_extracted_frames"] == 64,

        video["total_decoded_frames"] == 1514,

        video["training_eligible"] is False,

        leakage["exact_cross_split_claim_overlap"] == 0,

        leakage["cross_split_claim_id_overlap"] == 0,

        leakage["case_insensitive_pairwise_overlap"] == 0,

        tests["total_tests"] > 0,

        tests["passed"] == tests["total_tests"],

        tests["failures"] == 0,

        tests["errors"] == 0,

        tests["skipped"] == 0,
    ]

    if not all(checks):
        raise ValueError(
            "Phase 2 report consistency checks failed"
        )

    summary["report_consistency_checks_passed"] = True

    output_path = (
        REPORT_DIR / "phase2_summary.json"
    )

    with output_path.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    print("=" * 60)
    print("SATYAMLENS - Phase 2 Consolidated Summary")
    print("=" * 60)

    print(json.dumps(summary, indent=4))

    print(
        "\nReport saved:",
        output_path.relative_to(PROJECT_ROOT)
    )

    print("\nPhase 2 report consistency checks passed!")


if __name__ == "__main__":
    main()
