from pathlib import Path
import re
import unicodedata

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data/processed/text/liar"
MODEL_DIR = ROOT / "models/nlp"
REPORT_DIR = ROOT / "reports/nlp"

SEED = 42
TEXT_COL = "clean_claim"
LABEL_COL = "label_id"
LABEL_IDS = list(range(6))

FILES = {
    "train": DATA_DIR / "training_ready/train.parquet",
    "validation": DATA_DIR / "validation.parquet",
    "test": DATA_DIR / "test.parquet",
}


def normalize_text(text):
    if not isinstance(text, str):
        raise ValueError("Claim must be a string")

    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        raise ValueError("Claim cannot be empty")

    return text


def load_split(split, path=None):
    if split not in FILES:
        raise ValueError(f"Unknown split: {split}")

    path = Path(path) if path is not None else FILES[split]

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_parquet(path)

    required = {
        TEXT_COL,
        LABEL_COL,
        "original_label",
        "split",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df.empty:
        raise ValueError("Dataset is empty")

    if df[list(required)].isna().any().any():
        raise ValueError("Missing values detected")

    if set(df["split"].unique()) != {split}:
        raise ValueError("Unexpected split values")

    if not df[LABEL_COL].isin(LABEL_IDS).all():
        raise ValueError("Invalid labels")

    df = df.copy()
    df[TEXT_COL] = df[TEXT_COL].map(normalize_text)
    df[LABEL_COL] = df[LABEL_COL].astype(int)

    return df


def get_label_map(df):
    pairs = df[
        [LABEL_COL, "original_label"]
    ].drop_duplicates()

    if (
        len(pairs) != 6
        or pairs[LABEL_COL].nunique() != 6
        or pairs["original_label"].nunique() != 6
    ):
        raise ValueError("Invalid LIAR label mapping")

    return {
        int(row.label_id): str(row.original_label)
        for row in pairs.itertuples(index=False)
    }


def check_label_map(df, label_map):
    expected = df[LABEL_COL].map(label_map)

    if not expected.eq(df["original_label"]).all():
        raise ValueError("Label mapping mismatch")


def assert_no_overlap(left, right):
    left_keys = set(left[TEXT_COL].str.casefold())
    right_keys = set(right[TEXT_COL].str.casefold())

    overlap = left_keys & right_keys

    if overlap:
        raise ValueError(
            f"Data leakage: {len(overlap)} overlapping claims"
        )


def load_development_data():
    train = load_split("train")
    validation = load_split("validation")

    label_map = get_label_map(train)
    check_label_map(validation, label_map)

    assert_no_overlap(train, validation)

    return train, validation, label_map


if __name__ == "__main__":
    train, validation, labels = load_development_data()

    print("Training rows:", len(train))
    print("Validation rows:", len(validation))
    print("Labels:", labels)