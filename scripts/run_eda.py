
from pathlib import Path
import json

import matplotlib

# Generate charts without opening GUI windows
matplotlib.use("Agg")

import matplotlib.pyplot as plt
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


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

EDA_DIR = PROJECT_ROOT / "artifacts" / "eda"

REPORT_DIR = PROJECT_ROOT / "artifacts" / "reports"

RANDOM_SEED = 42


# Consistent chart appearance
plt.rcParams.update({
    "figure.figsize": (10, 6),
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 11,
    "figure.dpi": 120,
})


def save_chart(fig, filename):
    """Save a chart and release its memory."""

    EDA_DIR.mkdir(parents=True, exist_ok=True)

    output_path = EDA_DIR / filename

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Chart saved: {filename}")


def prepare_dataset(loader):
    """Load, clean, validate and encode a dataset."""

    raw_splits = loader()
    processed_splits = []

    for split_name, df in raw_splits.items():

        cleaned = clean_dataframe(df)

        validate_text_dataframe(cleaned)

        encoded = encode_labels(cleaned)

        processed_splits.append(encoded)

    combined = pd.concat(
        processed_splits,
        ignore_index=True
    )

    audited, audit_report = detect_duplicates(
        combined
    )

    return audited, audit_report


def plot_class_distribution(df, dataset_name):
    """Plot training label distribution."""

    train = df[df["split"].eq("train")]

    counts = (
        train.groupby(
            ["label_id", "original_label"]
        )
        .size()
        .sort_index()
    )

    labels = [
        label for _, label in counts.index
    ]

    fig, ax = plt.subplots()

    bars = ax.bar(
        labels,
        counts.values
    )

    ax.bar_label(
        bars,
        fmt="%d",
        padding=3
    )

    ax.set_title(
        f"{dataset_name.upper()} Training "
        "Class Distribution"
    )

    ax.set_xlabel("Class")
    ax.set_ylabel("Number of claims")

    ax.tick_params(
        axis="x",
        labelrotation=25
    )

    ax.set_ylim(
        0, counts.max() * 1.15
    )

    save_chart(
        fig,
        f"{dataset_name}_class_distribution.png"
    )


def plot_claim_length(df, dataset_name):
    """Analyze training claim word counts."""

    train = df[df["split"].eq("train")]

    lengths = train["word_count"]

    fig, ax = plt.subplots()

    ax.hist(
        lengths,
        bins=30,
        edgecolor="white"
    )

    ax.axvline(
        lengths.mean(),
        linestyle="--",
        label=f"Mean: {lengths.mean():.2f}"
    )

    ax.axvline(
        lengths.median(),
        linestyle=":",
        label=f"Median: {lengths.median():.2f}"
    )

    ax.set_title(
        f"{dataset_name.upper()} Training "
        "Claim Length"
    )

    ax.set_xlabel("Words per claim")
    ax.set_ylabel("Frequency")
    ax.legend()

    save_chart(
        fig,
        f"{dataset_name}_claim_length.png"
    )


def plot_liar_missing_values(df):
    """Analyze missing original LIAR fields."""

    train = df[df["split"].eq("train")]

    original_columns = [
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

    missing_counts = {}

    for column in original_columns:

        values = train[column]

        missing = (
            values.isna()
            | values.astype("string")
            .str.strip()
            .eq("")
            .fillna(False)
        )

        missing_counts[column] = int(
            missing.sum()
        )

    missing_series = pd.Series(
        missing_counts
    ).sort_values()

    fig, ax = plt.subplots(
        figsize=(10, 7)
    )

    bars = ax.barh(
        missing_series.index,
        missing_series.values
    )

    ax.bar_label(
        bars,
        fmt="%d",
        padding=3
    )

    ax.set_title(
        "LIAR Training - Missing Original Fields"
    )

    ax.set_xlabel("Missing values")

    ax.set_xlim(
        0,
        max(1, missing_series.max() * 1.15)
    )

    save_chart(
        fig,
        "liar_missing_values.png"
    )

    return missing_counts


def has_evidence_reference(evidence):
    """
    Check whether a FEVER record has at least one
    valid-looking page and sentence reference.

    This does not verify the evidence text itself.
    """

    if not isinstance(evidence, list):
        return False

    for evidence_group in evidence:

        if not isinstance(evidence_group, list):
            continue

        for item in evidence_group:

            if not isinstance(item, (list, tuple)):
                continue

            if len(item) < 4:
                continue

            page = item[2]
            sentence_id = item[3]

            if (
                isinstance(page, str)
                and bool(page.strip())
                and isinstance(sentence_id, int)
                and not isinstance(sentence_id, bool)
                and sentence_id >= 0
            ):
                return True

    return False


def plot_fever_evidence(df):
    """Analyze evidence references by training label."""

    train = df[
        df["split"].eq("train")
    ].copy()

    train["has_evidence_reference"] = (
        train["evidence"]
        .apply(has_evidence_reference)
    )

    table = pd.crosstab(
        train["original_label"],
        train["has_evidence_reference"]
    )

    table = table.reindex(
        columns=[False, True],
        fill_value=0
    )

    table.columns = [
        "No usable reference",
        "Has reference"
    ]

    ax = table.plot(
        kind="bar",
        stacked=True,
        figsize=(10, 6)
    )

    ax.set_title(
        "FEVER Training - Evidence References "
        "by Label"
    )

    ax.set_xlabel("Verification label")
    ax.set_ylabel("Number of claims")

    ax.tick_params(
        axis="x",
        labelrotation=20
    )

    ax.legend()

    save_chart(
        ax.figure,
        "fever_evidence_distribution.png"
    )

    return {
        str(label): {
            str(status): int(count)
            for status, count in row.items()
        }
        for label, row in table.iterrows()
    }


def plot_split_distribution(liar, fever):
    """Compare the original dataset split sizes."""

    split_order = [
        "train",
        "validation",
        "test"
    ]

    table = pd.DataFrame({
        "LIAR": (
            liar["split"]
            .value_counts()
            .reindex(split_order, fill_value=0)
        ),

        "FEVER": (
            fever["split"]
            .value_counts()
            .reindex(split_order, fill_value=0)
        ),
    })

    ax = table.plot(
        kind="bar",
        figsize=(10, 6)
    )

    ax.set_title(
        "Dataset Split Distribution"
    )

    ax.set_xlabel("Dataset split")
    ax.set_ylabel("Number of claims")
    ax.tick_params(axis="x", labelrotation=0)

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%d",
            padding=3
        )

    ax.set_ylim(
        0,
        table.max().max() * 1.15
    )

    save_chart(
        ax.figure,
        "split_distribution.png"
    )


def plot_duplicate_distribution(liar, fever):
    """
    Plot duplicate audit flags.

    Categories may overlap.
    """

    columns = [
        "duplicate_within_split",
        "conflicting_label",
        "cross_split_duplicate",
        "requires_review",
    ]

    labels = [
        "Within-split duplicate rows",
        "Conflicting label rows",
        "Cross-split duplicate rows",
        "All flagged rows",
    ]

    table = pd.DataFrame({
        "LIAR": [
            int(liar[col].sum())
            for col in columns
        ],

        "FEVER": [
            int(fever[col].sum())
            for col in columns
        ],
    }, index=labels)

    ax = table.plot(
        kind="barh",
        figsize=(11, 6)
    )

    ax.set_title(
        "Duplicate Audit - Flagged Rows"
    )

    ax.set_xlabel(
        "Number of rows (categories overlap)"
    )

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%d",
            padding=3
        )

    ax.set_xlim(
        0,
        max(1, table.max().max() * 1.2)
    )

    save_chart(
        ax.figure,
        "duplicate_distribution.png"
    )


def summarize_dataset(df, audit_report):
    """Generate machine-readable EDA statistics."""

    train = df[df["split"].eq("train")]

    word_counts = train["word_count"]

    label_counts = (
        train["original_label"]
        .value_counts()
    )

    return {
        "total_records": int(len(df)),

        "training_records": int(len(train)),

        "split_counts": {
            str(split): int(count)
            for split, count in
            df["split"].value_counts().items()
        },

        "training_label_distribution": {
            str(label): int(count)
            for label, count in label_counts.items()
        },

        "training_class_imbalance_ratio": round(
            float(
                label_counts.max()
                / label_counts.min()
            ),
            4
        ),

        "training_claim_length": {
            "mean_words": round(
                float(word_counts.mean()), 2
            ),

            "median_words": float(
                word_counts.median()
            ),

            "minimum_words": int(
                word_counts.min()
            ),

            "maximum_words": int(
                word_counts.max()
            ),

            "p95_words": round(
                float(word_counts.quantile(0.95)),
                2
            ),
        },

        "modified_claims": int(
            df["text_changed"].sum()
        ),

        "missing_labels": int(
            df["label"].isna().sum()
        ),

        "audit": audit_report,
    }


def main():

    EDA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("SATYAMLENS - Exploratory Data Analysis")
    print("=" * 60)

    # Prepare audited datasets
    liar, liar_audit = prepare_dataset(
        load_liar_dataset
    )

    fever, fever_audit = prepare_dataset(
        load_fever_dataset
    )

    total_records = len(liar) + len(fever)

    assert total_records == 178283, (
        f"Unexpected record count: {total_records}"
    )

    print("\nGenerating LIAR charts...")

    plot_class_distribution(liar, "liar")

    plot_claim_length(liar, "liar")

    liar_missing = plot_liar_missing_values(
        liar
    )

    print("\nGenerating FEVER charts...")

    plot_class_distribution(fever, "fever")

    plot_claim_length(fever, "fever")

    fever_evidence = plot_fever_evidence(
        fever
    )

    print("\nGenerating combined audit charts...")

    plot_split_distribution(liar, fever)

    plot_duplicate_distribution(liar, fever)

    liar_summary = summarize_dataset(
        liar,
        liar_audit
    )

    fever_summary = summarize_dataset(
        fever,
        fever_audit
    )

    liar_summary[
        "training_missing_original_fields"
    ] = liar_missing

    fever_summary[
        "training_evidence_references"
    ] = fever_evidence

    summary = {
        "project": "SATYAMLENS",

        "phase": "2.9",

        "total_records": int(total_records),

        "records_removed": 0,

        "analysis_policy": (
            "Training-only descriptive analysis; "
            "all-split structural and duplicate auditing"
        ),

        "liar": liar_summary,

        "fever": fever_summary,

        "eda_completed": True,
    }

    output_path = (
        REPORT_DIR / "eda_summary.json"
    )

    with output_path.open(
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
    print("FINAL EDA SUMMARY")
    print("=" * 60)

    print(f"LIAR records: {len(liar):,}")
    print(f"FEVER records: {len(fever):,}")

    print(
        f"Total analyzed records: "
        f"{total_records:,}"
    )

    print("Records removed: 0")
    print("Charts generated: 8")

    print(
        f"Report saved: "
        f"{output_path.relative_to(PROJECT_ROOT)}"
    )

    print("\nExploratory Data Analysis completed!")


if __name__ == "__main__":
    main()
