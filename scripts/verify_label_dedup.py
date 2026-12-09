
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


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = (
    PROJECT_ROOT / "artifacts" / "reports"
)


def process_dataset(dataset_name, loader):

    datasets = loader()
    encoded_splits = []

    original_count = sum(
        len(df) for df in datasets.values()
    )

    for split_name, df in datasets.items():

        cleaned = clean_dataframe(df)

        validate_text_dataframe(cleaned)

        encoded = encode_labels(cleaned)

        assert len(df) == len(encoded)

        assert encoded["label"].equals(
            encoded["original_label"]
        )

        assert (
            encoded["label_id"].isna().equals(
                encoded["label"].isna()
            )
        )

        encoded_splits.append(encoded)

        print(
            f"\n{dataset_name.upper()} "
            f"{split_name.upper()} encoded"
        )

        print(
            encoded.groupby(
                ["original_label", "label_id"],
                dropna=False
            ).size().to_string()
        )

    # Combine splits temporarily for leakage auditing
    combined = pd.concat(
        encoded_splits,
        ignore_index=True
    )

    audited, report = detect_duplicates(combined)

    assert len(audited) == original_count

    report["source_dataset"] = dataset_name

    report["split_counts"] = {
        str(split): int(count)
        for split, count in
        audited["split"].value_counts().items()
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = (
        REPORT_DIR /
        f"{dataset_name}_duplicate_audit.json"
    )

    with report_path.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    print("\n" + "=" * 60)

    print(
        f"{dataset_name.upper()} DUPLICATE AUDIT"
    )

    print("=" * 60)

    print(json.dumps(report, indent=4))

    print(
        f"\nReport saved: "
        f"{report_path.relative_to(PROJECT_ROOT)}"
    )

    return report


def main():

    print("=" * 60)
    print("SATYAMLENS - Label and Duplicate Audit")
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
        "total_records": sum(
            report["total_records"]
            for report in reports.values()
        ),

        "within_split_duplicate_occurrences": sum(
            report["within_split_duplicate_occurrences"]
            for report in reports.values()
        ),

        "conflicting_label_rows": sum(
            report["conflicting_label_rows"]
            for report in reports.values()
        ),

        "cross_split_duplicate_rows": sum(
            report["cross_split_duplicate_rows"]
            for report in reports.values()
        ),

        "records_requiring_review": sum(
            report["records_requiring_review"]
            for report in reports.values()
        ),

        "records_removed": 0,

        "audit_completed": True,
    }

    summary_path = (
        REPORT_DIR / "duplicate_audit_summary.json"
    )

    with summary_path.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    print("\n" + "=" * 60)
    print("FINAL DUPLICATE AUDIT SUMMARY")
    print("=" * 60)

    print(json.dumps(summary, indent=4))

    print(
        "\nLabel encoding and duplicate audit completed!"
    )


if __name__ == "__main__":
    main()
