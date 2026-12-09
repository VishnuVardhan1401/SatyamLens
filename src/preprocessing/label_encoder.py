
import pandas as pd


LIAR_LABEL_MAP = {
    "pants-fire": 0,
    "false": 1,
    "barely-true": 2,
    "half-true": 3,
    "mostly-true": 4,
    "true": 5,
}


FEVER_LABEL_MAP = {
    "SUPPORTS": 0,
    "REFUTES": 1,
    "NOT ENOUGH INFO": 2,
}


LABEL_MAPS = {
    "liar": LIAR_LABEL_MAP,
    "fever": FEVER_LABEL_MAP,
}


def encode_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode labels using dataset-specific mappings.

    Preserve original labels and support unlabelled
    FEVER test records.
    """

    required = {"label", "source_dataset", "split"}

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if df.empty:
        raise ValueError("Dataset cannot be empty")

    encoded_df = df.copy()

    if not encoded_df["source_dataset"].isin(
        LABEL_MAPS.keys()
    ).all():
        raise ValueError("Unknown source dataset")

    encoded_df["original_label"] = encoded_df["label"]

    encoded_df["label_id"] = pd.array(
        [pd.NA] * len(encoded_df),
        dtype="Int64"
    )

    for dataset_name, mapping in LABEL_MAPS.items():

        mask = encoded_df["source_dataset"].eq(
            dataset_name
        )

        if not mask.any():
            continue

        labels = encoded_df.loc[mask, "label"]

        invalid = labels.notna() & ~labels.isin(
            mapping.keys()
        )

        if invalid.any():
            raise ValueError(
                f"Unknown labels in {dataset_name}: "
                f"{labels[invalid].unique().tolist()}"
            )

        missing_labels = labels.isna()

        allowed_missing = (
            (dataset_name == "fever")
            & encoded_df.loc[mask, "split"].eq("test")
        )

        if (missing_labels & ~allowed_missing).any():
            raise ValueError(
                f"Missing required labels in {dataset_name}"
            )

        encoded_df.loc[mask, "label_id"] = (
            labels.map(mapping).astype("Int64")
        )

    return encoded_df


def decode_label(dataset_name, label_id):
    """
    Convert a numerical class ID to its original label.
    """

    if dataset_name not in LABEL_MAPS:
        raise ValueError("Unknown dataset")

    reverse_map = {
        value: key
        for key, value in LABEL_MAPS[dataset_name].items()
    }

    if label_id not in reverse_map:
        raise ValueError("Unknown label ID")

    return reverse_map[label_id]


def main():

    print("=" * 50)
    print("SATYAMLENS - Label Encoder")
    print("=" * 50)

    for dataset_name, mapping in LABEL_MAPS.items():

        print(f"\n{dataset_name.upper()} LABEL MAPPING")

        for label, label_id in mapping.items():
            print(f"{label}: {label_id}")

    assert decode_label("liar", 5) == "true"
    assert decode_label("fever", 1) == "REFUTES"

    print("\nLabel mapping smoke checks passed!")


if __name__ == "__main__":
    main()
