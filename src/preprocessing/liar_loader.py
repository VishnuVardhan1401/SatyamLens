
from pathlib import Path
import csv

import pandas as pd


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# LIAR dataset directory
LIAR_DIR = PROJECT_ROOT / "data" / "raw" / "liar"


# Original LIAR dataset columns
LIAR_COLUMNS = [
    "id",
    "label",
    "claim",
    "subject",
    "speaker",
    "speaker_job",
    "state",
    "party",
    "barely_true_count",
    "false_count",
    "half_true_count",
    "mostly_true_count",
    "pants_on_fire_count",
    "context",
]


# Accepted LIAR labels
VALID_LABELS = {
    "pants-fire",
    "false",
    "barely-true",
    "half-true",
    "mostly-true",
    "true",
}


# Actual dataset filenames
SPLIT_FILES = {
    "train": "train.tsv",
    "validation": "valid.tsv",
    "test": "test.tsv",
}


def load_liar_split(file_path, split):
    """
    Load and validate one LIAR dataset split.
    """

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"LIAR dataset file not found: {file_path}"
        )

    records = []

    with file_path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:

        reader = csv.reader(
            file,
            delimiter="\t",
            quoting=csv.QUOTE_NONE
        )

        for line_number, row in enumerate(reader, start=1):

            if len(row) != len(LIAR_COLUMNS):
                raise ValueError(
                    f"{file_path.name}, line {line_number}: "
                    f"Expected 14 columns, found {len(row)}"
                )

            records.append(row)

    if not records:
        raise ValueError(f"Empty dataset: {file_path}")

    df = pd.DataFrame(
        records,
        columns=LIAR_COLUMNS
    )

    # Validate claim IDs
    if df["id"].str.strip().eq("").any():
        raise ValueError(
            f"Missing claim IDs in {file_path.name}"
        )

    # Validate claims
    if df["claim"].str.strip().eq("").any():
        raise ValueError(
            f"Empty claims found in {file_path.name}"
        )

    # Validate labels
    invalid_labels = set(df["label"]) - VALID_LABELS

    if invalid_labels:
        raise ValueError(
            f"Invalid LIAR labels: {invalid_labels}"
        )

    # Report duplicate IDs without changing raw data
    duplicate_ids = int(df["id"].duplicated().sum())

    # Add dataset metadata
    df["source_dataset"] = "liar"
    df["split"] = split

    # Dataset-qualified claim ID
    df["claim_id"] = "liar:" + df["id"].astype(str)

    print(f"\nLIAR {split.upper()} loaded")
    print(f"File: {file_path.name}")
    print(f"Records: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print(f"Duplicate IDs: {duplicate_ids}")
    print("Label distribution:")
    print(df["label"].value_counts().to_string())

    return df


def load_liar_dataset(raw_dir=LIAR_DIR):
    """
    Load all official LIAR dataset splits.
    """

    raw_dir = Path(raw_dir)
    datasets = {}

    for split, filename in SPLIT_FILES.items():

        datasets[split] = load_liar_split(
            raw_dir / filename,
            split
        )

    return datasets


def main():

    print("=" * 50)
    print("SATYAMLENS - LIAR Dataset Loader")
    print("=" * 50)

    datasets = load_liar_dataset()

    total_records = sum(
        len(df) for df in datasets.values()
    )

    print("\n" + "=" * 50)
    print("LIAR DATASET SUMMARY")
    print("=" * 50)

    for split, df in datasets.items():
        print(f"{split}: {len(df):,}")

    print(f"Total records: {total_records:,}")
    print("LIAR dataset loaded successfully!")


if __name__ == "__main__":
    main()
