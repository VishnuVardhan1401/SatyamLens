
import json
from itertools import combinations

import pandas as pd

from src.preprocessing.deduplicator import (
    generate_claim_hash,
)

from src.preprocessing.text_cleaner import (
    clean_text,
)

from src.preprocessing.label_encoder import (
    LABEL_MAPS,
)


VALID_SPLITS = {
    "train",
    "validation",
    "test",
}


def require(condition, message):
    """Raise an error when an integrity check fails."""

    if not condition:
        raise ValueError(message)


def validate_text_splits(
    train,
    validation,
    test,
    dataset_name
):
    """Validate independent text dataset partitions."""

    require(
        dataset_name in LABEL_MAPS,
        "Unknown dataset"
    )

    splits = {
        "train": train,
        "validation": validation,
        "test": test,
    }

    required_columns = {
        "claim_id",
        "raw_claim",
        "clean_claim",
        "claim_hash",
        "source_dataset",
        "split",
        "original_label",
        "label_id",
    }

    for split_name, df in splits.items():

        missing = required_columns - set(df.columns)

        require(
            not missing,
            f"Missing columns: {missing}"
        )

        require(
            not df.empty,
            f"Empty split: {split_name}"
        )

        require(
            df["split"].eq(split_name).all(),
            f"Incorrect split: {split_name}"
        )

        require(
            df["source_dataset"].eq(dataset_name).all(),
            "Incorrect dataset name"
        )

        require(
            df["claim_id"].notna().all(),
            "Missing claim IDs"
        )

        require(
            df["claim_id"].is_unique,
            f"Duplicate IDs in {split_name}"
        )

        # Verify cleaned text against original text
        expected_text = df["raw_claim"].map(clean_text)

        require(
            expected_text.eq(df["clean_claim"]).all(),
            f"Incorrect cleaned text in {split_name}"
        )

        # Recalculate hashes independently
        expected_hash = df["clean_claim"].map(
            generate_claim_hash
        )

        require(
            expected_hash.eq(df["claim_hash"]).all(),
            f"Incorrect claim hash in {split_name}"
        )

        # Validate original labels and encoded IDs
        mapping = LABEL_MAPS[dataset_name]

        labelled = df["original_label"].notna()

        require(
            df.loc[labelled, "original_label"]
            .isin(mapping.keys()).all(),
            "Unknown original label"
        )

        expected_labels = (
            df["original_label"]
            .map(mapping)
            .astype("Int64")
        )

        require(
            expected_labels.equals(
                df["label_id"].astype("Int64")
            ),
            "Incorrect encoded labels"
        )

        if not (
            dataset_name == "fever"
            and split_name == "test"
        ):

            require(
                df["label_id"].notna().all(),
                "Unexpected missing labels"
            )

    # Check every pair of dataset splits
    pairwise_overlap = {}

    for first, second in combinations(splits, 2):

        left = splits[first]
        right = splits[second]

        shared_hashes = (
            set(left["claim_hash"])
            & set(right["claim_hash"])
        )

        shared_ids = (
            set(left["claim_id"])
            & set(right["claim_id"])
        )

        # Additional case-insensitive diagnostic
        shared_casefold = (
            set(left["clean_claim"].str.casefold())
            & set(right["clean_claim"].str.casefold())
        )

        pair_name = f"{first}_vs_{second}"

        pairwise_overlap[pair_name] = {
            "exact_claim_overlap": len(shared_hashes),

            "claim_id_overlap": len(shared_ids),

            "case_insensitive_overlap": len(
                shared_casefold
            ),
        }

        require(
            not shared_hashes,
            f"Text leakage detected: {pair_name}"
        )

        require(
            not shared_ids,
            f"ID leakage detected: {pair_name}"
        )

    # Conflicting labels within training
    conflicting = (
        train.groupby("claim_hash")["label_id"]
        .nunique()
        .gt(1)
    )

    require(
        not conflicting.any(),
        "Conflicting training labels remain"
    )

    # Check dataset-specific compatible duplicates
    duplicate_keys = [
        "claim_hash",
        "label_id",
    ]

    if dataset_name == "fever":

        require(
            "evidence_json" in train.columns,
            "FEVER evidence is missing"
        )

        duplicate_keys.append("evidence_json")

    require(
        not train.duplicated(
            subset=duplicate_keys
        ).any(),
        "Compatible training duplicates remain"
    )

    return {
        "source_dataset": dataset_name,

        "training_records": int(len(train)),

        "validation_records": int(len(validation)),

        "test_records": int(len(test)),

        "pairwise_overlap": pairwise_overlap,

        "conflicting_training_claim_groups": 0,

        "compatible_training_duplicates": 0,

        "exact_split_validation_passed": True,
    }


def validate_video_splits(videos, frames):
    """Validate video grouping and frame inheritance."""

    require(
        not videos.empty and not frames.empty,
        "Empty video or frame manifest"
    )

    video_columns = {
        "video_id",
        "source_dataset",
        "source_video_ids",
        "source_group_id",
        "split",
        "sample_only",
        "label",
        "label_id",
        "frame_count",
        "sha256",
    }

    frame_columns = {
        "frame_id",
        "frame_path",
        "video_id",
        "source_dataset",
        "source_video_ids",
        "source_group_id",
        "split",
        "sample_only",
        "training_eligible",
        "label",
        "label_id",
        "frame_index",
    }

    require(
        video_columns.issubset(videos.columns),
        "Missing video manifest columns"
    )

    require(
        frame_columns.issubset(frames.columns),
        "Missing frame manifest columns"
    )

    require(
        videos["video_id"].is_unique,
        "Duplicate video IDs"
    )

    require(
        frames["frame_id"].is_unique,
        "Duplicate frame IDs"
    )

    require(
        frames["frame_path"].is_unique,
        "Duplicate frame paths"
    )

    require(
        not frames.duplicated(
            ["video_id", "frame_index"]
        ).any(),
        "Duplicate frame indices"
    )

    allowed_splits = VALID_SPLITS | {"unassigned"}

    require(
        videos["split"].isin(allowed_splits).all(),
        "Unknown video split"
    )

    require(
        frames["split"].isin(allowed_splits).all(),
        "Unknown frame split"
    )

    # Validate relationships with parent videos
    require(
        set(frames["video_id"]).issubset(
            set(videos["video_id"])
        ),
        "Frame without parent video"
    )

    parents = videos.set_index("video_id")

    inherited_fields = [
        "label",
        "label_id",
        "split",
        "source_dataset",
        "source_group_id",
        "source_video_ids",
        "sample_only",
    ]

    for field in inherited_fields:

        expected = frames["video_id"].map(
            parents[field]
        )

        require(
            frames[field].eq(expected).all(),
            f"Frame/parent mismatch: {field}"
        )

    # Verify original frame indices
    parent_counts = frames["video_id"].map(
        parents["frame_count"]
    )

    require(
        frames["frame_index"].ge(0).all()
        and frames["frame_index"].lt(parent_counts).all(),
        "Frame index outside parent video"
    )

    # Check assigned groups across dataset splits
    assigned = videos[
        videos["split"].isin(VALID_SPLITS)
    ]

    group_overlap = (
        assigned.groupby(
            ["source_dataset", "source_group_id"]
        )["split"]
        .nunique()
        .gt(1)
    )

    require(
        not group_overlap.any(),
        "Source-video group crosses splits"
    )

    checksum_overlap = (
        assigned.groupby("sha256")["split"]
        .nunique()
        .gt(1)
    )

    require(
        not checksum_overlap.any(),
        "Identical video file crosses splits"
    )

    # Check source IDs independently of group names
    source_records = []

    for row in videos.itertuples(index=False):

        source_ids = json.loads(
            row.source_video_ids
        )

        require(
            isinstance(source_ids, list)
            and len(source_ids) > 0
            and all(
                isinstance(source_id, str)
                and bool(source_id.strip())
                for source_id in source_ids
            ),
            "Invalid source-video IDs"
        )

        for source_id in source_ids:

            source_records.append({
                "source_dataset": row.source_dataset,
                "source_id": source_id,
                "source_group_id": row.source_group_id,
                "split": row.split,
            })

    sources = pd.DataFrame(source_records)

    source_group_overlap = (
        sources.groupby(
            ["source_dataset", "source_id"]
        )["source_group_id"]
        .nunique()
        .gt(1)
    )

    require(
        not source_group_overlap.any(),
        "Related videos assigned different groups"
    )

    assigned_sources = sources[
        sources["split"].isin(VALID_SPLITS)
    ]

    source_split_overlap = (
        assigned_sources.groupby(
            ["source_dataset", "source_id"]
        )["split"]
        .nunique()
        .gt(1)
    )

    require(
        not source_split_overlap.any(),
        "Related source IDs cross dataset splits"
    )

    # Enforce sample-only restrictions
    sample_videos = videos[
        videos["sample_only"].eq(True)
    ]

    sample_frames = frames[
        frames["sample_only"].eq(True)
    ]

    require(
        sample_videos["split"].eq("unassigned").all(),
        "Sample video assigned to an ML split"
    )

    require(
        sample_frames["split"].eq("unassigned").all(),
        "Sample frame assigned to an ML split"
    )

    require(
        sample_frames["training_eligible"].eq(False).all(),
        "Sample frames marked training eligible"
    )

    return {
        "total_videos": int(len(videos)),

        "total_frames": int(len(frames)),

        "source_groups": int(
            videos.groupby(
                ["source_dataset", "source_group_id"]
            ).ngroups
        ),

        "unique_source_video_ids": int(
            sources[
                ["source_dataset", "source_id"]
            ].drop_duplicates().shape[0]
        ),

        "assigned_videos": int(len(assigned)),

        "sample_only_videos": int(len(sample_videos)),

        "sample_only_frames": int(len(sample_frames)),

        "training_eligible_sample_frames": 0,

        "cross_split_source_groups": 0,

        "cross_split_source_ids": 0,

        "orphan_frames": 0,

        "parent_relationships_validated": True,

        "sample_restrictions_passed": True,

        "video_split_validation_passed": True,
    }
