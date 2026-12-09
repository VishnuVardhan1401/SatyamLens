
from pathlib import Path
import json

import pandas as pd


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# FEVER dataset directory
FEVER_DIR = PROJECT_ROOT / "data" / "raw" / "fever"


# Accepted FEVER labels
VALID_LABELS = {
    "SUPPORTS",
    "REFUTES",
    "NOT ENOUGH INFO",
}


# Actual dataset filenames
SPLIT_FILES = {
    "train": "train.jsonl",
    "validation": "dev.jsonl",
    "test": "test.jsonl",
}


def load_fever_split(file_path, split):
    """
    Load and validate one FEVER dataset split.
    """

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"FEVER dataset file not found: {file_path}"
        )

    records = []
    blank_lines = 0

    with file_path.open(
        "r", encoding="utf-8-sig"
    ) as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                blank_lines += 1
                continue

            # Parse JSON
            try:
                record = json.loads(line)

            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Malformed JSON in {file_path.name}, "
                    f"line {line_number}: {error}"
                ) from error

            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected a JSON object at "
                    f"line {line_number}"
                )

            # Validate required fields
            if "id" not in record or record["id"] is None:
                raise ValueError(
                    f"Missing ID at line {line_number}"
                )

            claim = record.get("claim")

            if not isinstance(claim, str) or not claim.strip():
                raise ValueError(
                    f"Invalid claim at line {line_number}"
                )

            # Labels may be absent in official test files
            label = record.get("label")

            if label is None and split != "test":
                raise ValueError(
                    f"Missing label in {split} "
                    f"at line {line_number}"
                )

            if label is not None:
                if (
                    not isinstance(label, str)
                    or label not in VALID_LABELS
                ):
                    raise ValueError(
                        f"Invalid FEVER label '{label}' "
                        f"at line {line_number}"
                    )

            # Preserve original evidence annotations
            evidence = record.get("evidence")

            if evidence is not None:
                if not isinstance(evidence, list):
                    raise ValueError(
                        f"Invalid evidence format "
                        f"at line {line_number}"
                    )

            # Preserve all original fields
            record["label"] = label
            record["evidence"] = evidence
            record["source_dataset"] = "fever"
            record["split"] = split
            record["claim_id"] = f"fever:{record['id']}"

            records.append(record)

    if not records:
        raise ValueError(f"Empty dataset: {file_path}")

    df = pd.DataFrame(records)

    labelled_count = int(df["label"].notna().sum())
    unlabelled_count = int(df["label"].isna().sum())
    duplicate_ids = int(df["id"].duplicated().sum())

    print(f"\nFEVER {split.upper()} loaded")
    print(f"File: {file_path.name}")
    print(f"Records: {len(df):,}")
    print(f"Labelled records: {labelled_count:,}")
    print(f"Unlabelled records: {unlabelled_count:,}")
    print(f"Duplicate IDs: {duplicate_ids}")
    print(f"Blank lines skipped: {blank_lines}")

    print("Label distribution:")

    print(
        df["label"]
        .fillna("UNLABELLED")
        .value_counts()
        .to_string()
    )

    return df


def load_fever_dataset(raw_dir=FEVER_DIR):
    """
    Load all available FEVER dataset splits.
    """

    raw_dir = Path(raw_dir)
    datasets = {}

    for split, filename in SPLIT_FILES.items():

        datasets[split] = load_fever_split(
            raw_dir / filename,
            split
        )

    return datasets


def main():

    print("=" * 50)
    print("SATYAMLENS - FEVER Dataset Loader")
    print("=" * 50)

    datasets = load_fever_dataset()

    total_records = sum(
        len(df) for df in datasets.values()
    )

    print("\n" + "=" * 50)
    print("FEVER DATASET SUMMARY")
    print("=" * 50)

    for split, df in datasets.items():
        print(f"{split}: {len(df):,}")

    print(f"Total records: {total_records:,}")
    print("FEVER dataset loaded successfully!")


if __name__ == "__main__":
    main()
