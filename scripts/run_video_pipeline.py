
from pathlib import Path
import json

import pandas as pd
import yaml

from src.preprocessing.video_manifest import (
    calculate_sha256,
)

from src.data_validation.video_validator import (
    validate_video,
)

from src.preprocessing.frame_extractor import (
    extract_video_frames,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

VIDEO_DIR = (
    PROJECT_ROOT / "data" / "processed" / "video"
)

FRAME_DIR = VIDEO_DIR / "frames"

REPORT_DIR = (
    PROJECT_ROOT / "artifacts" / "reports"
)

CONFIG_PATH = (
    PROJECT_ROOT / "configs" / "preprocessing.yaml"
)


def load_video_config():
    """Load video settings from project configuration."""

    with CONFIG_PATH.open(
        "r", encoding="utf-8"
    ) as file:

        config = yaml.safe_load(file)

    settings = config["video"]

    if settings["image_format"].lower() not in {
        "jpg", "jpeg"
    }:
        raise ValueError(
            "This pipeline expects JPEG output"
        )

    return {
        "max_frames": int(
            settings["max_frames_per_video"]
        ),

        "image_size": int(
            settings["image_size"]
        ),

        "jpeg_quality": int(
            settings["jpeg_quality"]
        ),
    }


def main():

    print("=" * 60)
    print("SATYAMLENS - Video Preprocessing Pipeline")
    print("=" * 60)

    settings = load_video_config()

    FRAME_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    manifest = pd.read_parquet(
        VIDEO_DIR / "video_manifest.parquet"
    )

    if len(manifest) != 4:
        raise ValueError(
            "Expected four Phase 1 sample videos"
        )

    if not manifest["video_id"].is_unique:
        raise ValueError("Duplicate video IDs")

    if not manifest["is_valid"].all():
        raise ValueError(
            "Invalid video in original manifest"
        )

    if not manifest["sample_only"].all():
        raise ValueError(
            "This pipeline is restricted to samples"
        )

    if not manifest["split"].eq("unassigned").all():
        raise ValueError(
            "Sample videos must remain unassigned"
        )

    if manifest["source_group_id"].nunique() != 1:
        raise ValueError(
            "Unexpected sample source groups"
        )

    frame_records = []
    video_results = []

    for row in manifest.itertuples(index=False):

        video_path = (
            PROJECT_ROOT / row.file_path
        )

        # Verify that the raw video has not changed
        if calculate_sha256(video_path) != row.sha256:
            raise ValueError(
                f"Video checksum mismatch: "
                f"{row.filename}"
            )

        print(
            f"\nValidating video: {row.filename}"
        )

        validation = validate_video(
            video_path,

            expected_frame_count=int(
                row.frame_count
            ),

            expected_width=int(row.width),

            expected_height=int(row.height)
        )

        print(
            "Decoded frames:",
            validation["decoded_frames"]
        )

        # Use method-specific unique directory names
        folder_name = row.video_id.replace(
            ":", "_"
        )

        output_dir = (
            FRAME_DIR / folder_name
        )

        extracted = extract_video_frames(
            video_path=video_path,

            output_dir=output_dir,

            total_frames=validation[
                "decoded_frames"
            ],

            **settings
        )

        for frame in extracted:

            frame_index = frame["frame_index"]

            frame_path = Path(
                frame["frame_path"]
            )

            frame.update({
                "frame_id": (
                    f"{row.video_id}:"
                    f"{frame_index:06d}"
                ),

                "video_id": row.video_id,

                "source_dataset": (
                    row.source_dataset
                ),

                "label": row.label,

                "label_id": int(row.label_id),

                "manipulation_method": (
                    row.manipulation_method
                ),

                "compression": row.compression,

                "source_video_ids": (
                    row.source_video_ids
                ),

                "source_group_id": (
                    row.source_group_id
                ),

                "split": "unassigned",

                "sample_only": True,

                "training_eligible": False,

                "estimated_timestamp_seconds": round(
                    frame_index / row.fps,
                    6
                ),

                "frame_path": frame_path
                .relative_to(PROJECT_ROOT)
                .as_posix(),

                "sha256": calculate_sha256(
                    frame_path
                ),

                "file_size_bytes": (
                    frame_path.stat().st_size
                ),
            })

            frame_records.append(frame)

        # Ensure raw video remains unchanged
        if calculate_sha256(video_path) != row.sha256:
            raise ValueError(
                "Raw video changed during processing"
            )

        video_results.append({
            "video_id": row.video_id,

            "filename": row.filename,

            "label": row.label,

            "decoded_frames": validation[
                "decoded_frames"
            ],

            "extracted_frames": len(extracted),

            "full_decode_passed": True,
        })

        print(
            f"Extracted frames: {len(extracted)}"
        )

    frames = pd.DataFrame(frame_records)

    if not frames["frame_id"].is_unique:
        raise ValueError(
            "Duplicate frame identifiers"
        )

    if not frames["frame_path"].is_unique:
        raise ValueError(
            "Duplicate frame paths"
        )

    if frames["training_eligible"].any():
        raise ValueError(
            "Sample frames cannot be training eligible"
        )

    expected_total = sum(
        min(
            result["decoded_frames"],
            settings["max_frames"]
        )
        for result in video_results
    )

    if len(frames) != expected_total:
        raise ValueError(
            "Extracted frame count mismatch"
        )

    # Detect stale images from previous runs
    expected_paths = set(
        frames["frame_path"]
    )

    actual_paths = {
        path.relative_to(PROJECT_ROOT).as_posix()
        for path in FRAME_DIR.rglob("*.jpg")
    }

    if actual_paths != expected_paths:
        raise ValueError(
            "Frame directory contains missing or "
            "unexpected JPEG files"
        )

    frame_manifest_path = (
        VIDEO_DIR / "frame_manifest.parquet"
    )

    frames.to_parquet(
        frame_manifest_path,

        engine="pyarrow",

        compression="snappy",

        index=False
    )

    restored = pd.read_parquet(
        frame_manifest_path
    )

    pd.testing.assert_frame_equal(
        frames,
        restored,
        check_dtype=False
    )

    report = {
        "project": "SATYAMLENS",

        "phase": "2.12",

        "total_videos": int(len(manifest)),

        "fully_decoded_videos": len(
            video_results
        ),

        "total_reported_frames": int(
            manifest["frame_count"].sum()
        ),

        "total_decoded_frames": sum(
            result["decoded_frames"]
            for result in video_results
        ),

        "total_extracted_frames": int(
            len(frames)
        ),

        "real_frames": int(
            frames["label"].eq("real").sum()
        ),

        "fake_frames": int(
            frames["label"].eq("fake").sum()
        ),

        "sampling_method": "uniform",

        "max_frames_per_video": settings[
            "max_frames"
        ],

        "image_size": settings["image_size"],

        "image_format": "jpg",

        "jpeg_quality": settings["jpeg_quality"],

        "source_groups": int(
            frames["source_group_id"].nunique()
        ),

        "extracted_images_size_mib": round(
            frames["file_size_bytes"].sum()
            / (1024 * 1024),
            3
        ),

        "timestamp_method": (
            "Estimated from frame index and FPS"
        ),

        "sample_only": True,

        "training_eligible": False,

        "face_detection_performed": False,

        "videos": video_results,

        "pipeline_completed": True,
    }

    report_path = (
        REPORT_DIR / "video_preprocessing_report.json"
    )

    with report_path.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n" + "=" * 60)
    print("FINAL VIDEO PREPROCESSING SUMMARY")
    print("=" * 60)

    print(
        "Videos validated:",
        report["fully_decoded_videos"]
    )

    print(
        "Total decoded frames:",
        report["total_decoded_frames"]
    )

    print(
        "Extracted frames:",
        report["total_extracted_frames"]
    )

    print(
        "Real frames:",
        report["real_frames"]
    )

    print(
        "Fake frames:",
        report["fake_frames"]
    )

    print("Training eligible: False")

    print(
        "Manifest saved:",
        frame_manifest_path.relative_to(
            PROJECT_ROOT
        )
    )

    print(
        "Report saved:",
        report_path.relative_to(
            PROJECT_ROOT
        )
    )

    print(
        "\nVideo preprocessing completed successfully!"
    )

if __name__ == "__main__":
    main()
