
import json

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


def main():

    dataset_loaders = {
        "liar": load_liar_dataset,
        "fever": load_fever_dataset,
    }

    total_records = 0
    total_changed = 0
    total_validated_splits = 0

    print("=" * 60)
    print("SATYAMLENS - Text Preprocessing Verification")
    print("=" * 60)

    for dataset_name, loader in dataset_loaders.items():

        datasets = loader()

        for split_name, original_df in datasets.items():

            cleaned_df = clean_dataframe(original_df)

            report = validate_text_dataframe(
                cleaned_df
            )

            assert len(original_df) == len(cleaned_df), (
                "Record count changed during cleaning"
            )

            total_records += report["total_records"]

            total_changed += report["changed_claims"]

            total_validated_splits += 1

            print("\n" + "=" * 60)

            print(
                f"DATASET: {dataset_name.upper()} | "
                f"SPLIT: {split_name.upper()}"
            )

            print(json.dumps(report, indent=4))

        del datasets, original_df, cleaned_df

    print("\n" + "=" * 60)
    print("FINAL TEXT PREPROCESSING SUMMARY")
    print("=" * 60)

    print(f"Total records: {total_records:,}")
    print(f"Modified claims: {total_changed:,}")

    print(
        f"Unchanged claims: "
        f"{total_records - total_changed:,}"
    )

    print(
        f"Validated splits: "
        f"{total_validated_splits}"
    )

    print("\nAll text preprocessing checks passed!")


if __name__ == "__main__":
    main()
