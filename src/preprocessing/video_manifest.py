
from pathlib import Path
import hashlib
import json
import math
import re

import cv2
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = (
    PROJECT_ROOT / "data" / "raw" / "faceforensics"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "processed" / "video"
)

REPORT_DIR = (
    PROJECT_ROOT / "artifacts" / "reports"
)

VALID_COMPRESSION = {"c0", "c23", "c40"}

VALID_METHODS = {
    "Deepfakes",
    "Face2Face",
    "FaceSwap",
    "NeuralTextures",
}


# Verified Phase 1 sample group.
# Do not use this fixed mapping for the full dataset.
SAMPLE_SOURCE_IDS = {"585", "599"}

SAMPLE_GROUP_ID = "ffpp:585_599"


def calculate_sha256(file_path):
    """
    Calculate a file fingerprint without
    loading the entire video into memory.
    """

    sha256 = hashlib.sha256()

    with Path(file_path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


def parse_video_identity(file_path, raw_dir=RAW_DIR):
    """
    Identify video labels and source IDs
    using the dataset directory structure.
    """

    file_path = Path(file_path)

    relative_path = file_path.relative_to(
        Path(raw_dir)
    )

    parts = relative_path.parts
    stem = file_path.stem

    # Original FaceForensics++ YouTube videos
    if (
        len(parts) == 5
        and parts[0] == "original_sequences"
        and parts[1] == "youtube"
        and parts[3] == "videos"
    ):

        label = "real"
        label_id = 0
        method = "original"
        compression = parts[2]

        if not re.fullmatch(r"\d{3}", stem):
            raise ValueError(
                f"Invalid original video ID: {stem}"
            )

        source_ids = [stem]

    # Manipulated FaceForensics++ videos
    elif (
        len(parts) == 5
        and parts[0] == "manipulated_sequences"
        and parts[1] in VALID_METHODS
        and parts[3] == "videos"
    ):

        label = "fake"
        label_id = 1
        method = parts[1]
        compression = parts[2]

        if not re.fullmatch(
            r"\d{3}_\d{3}", stem
        ):
            raise ValueError(
                f"Invalid manipulated video ID: {stem}"
            )

        source_ids = stem.split("_")

    else:

        raise ValueError(
            f"Unrecognized video path: {relative_path}"
        )

    if compression not in VALID_COMPRESSION:

        raise ValueError(
            f"Unknown compression: {compression}"
        )

    # Current pipeline is restricted to Phase 1 samples
    if not set(source_ids).issubset(
        SAMPLE_SOURCE_IDS
    ):

        raise ValueError(
            f"Unexpected source IDs: {source_ids}. "
            "Expand the grouping logic before "
            "processing a larger dataset."
        )

    return {
        "video_id": (
            f"ffpp:{method}:{compression}:{stem}"
        ),

        "source_dataset": "faceforensics++",

        "label": label,

        "label_id": label_id,

        "manipulation_method": method,

        "compression": compression,

        "source_video_ids": json.dumps(
            source_ids
        ),

        "source_group_id": SAMPLE_GROUP_ID,

        "split": "unassigned",

        "sample_only": True,
    }


def read_video_metadata(file_path):
    """
    Read video properties and perform a basic
    first-frame decoding check.
    """

    capture = cv2.VideoCapture(
        str(file_path)
    )

    metadata = {
        "fps": None,
        "width": None,
        "height": None,
        "frame_count": None,
        "duration_seconds": None,
        "first_frame_decodable": False,
        "is_valid": False,
        "validation_error": None,
    }

    try:

        if not capture.isOpened():

            metadata["validation_error"] = (
                "Video could not be opened"
            )

            return metadata

        fps = capture.get(
            cv2.CAP_PROP_FPS
        )

        width = capture.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )

        height = capture.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )

        frame_count = capture.get(
            cv2.CAP_PROP_FRAME_COUNT
        )

        properties = [
            fps,
            width,
            height,
            frame_count,
        ]

        if not all(
            math.isfinite(value) and value > 0
            for value in properties
        ):

            metadata["validation_error"] = (
                "Invalid video metadata"
            )

            return metadata

        metadata.update({
            "fps": round(float(fps), 6),

            "width": int(width),

            "height": int(height),

            "frame_count": int(frame_count),

            "duration_seconds": round(
                frame_count / fps,
                3
            ),
        })

        success, frame = capture.read()

        if (
            not success
            or frame is None
            or frame.size == 0
        ):

            metadata["validation_error"] = (
                "First frame could not be decoded"
            )

            return metadata

        metadata[
            "first_frame_decodable"
        ] = True

        metadata["is_valid"] = True

        return metadata

    finally:

        capture.release()


def build_video_manifest(raw_dir=RAW_DIR):
    """
    Discover videos, identify labels,
    calculate checksums and collect metadata.
    """

    raw_dir = Path(raw_dir)

    if not raw_dir.is_dir():

        raise FileNotFoundError(
            f"Dataset directory not found: {raw_dir}"
        )

    videos = sorted(
        path for path in raw_dir.rglob("*.mp4")
        if path.is_file()
    )

    if not videos:

        raise ValueError(
            "No MP4 videos were found"
        )

    records = []

    for video_path in videos:

        identity = parse_video_identity(
            video_path,
            raw_dir
        )

        metadata = read_video_metadata(
            video_path
        )

        record = {
            **identity,

            "file_path": video_path.resolve()
            .relative_to(PROJECT_ROOT)
            .as_posix(),

            "filename": video_path.name,

            "file_size_bytes": (
                video_path.stat().st_size
            ),

            "sha256": calculate_sha256(
                video_path
            ),

            **metadata,
        }

        records.append(record)

        print(
            f"{video_path.name} | "
            f"{record['label']} | "
            f"{record['width']}x"
            f"{record['height']} | "
            f"FPS: {record['fps']} | "
            f"Frames: {record['frame_count']} | "
            f"Valid: {record['is_valid']}"
        )

    df = pd.DataFrame(records)

    if df["video_id"].duplicated().any():

        raise ValueError(
            "Duplicate video IDs detected"
        )

    return df


def generate_manifest_report(df):
    """
    Summarize video properties and
    sample dataset limitations.
    """

    valid = df[df["is_valid"]]

    return {
        "project": "SATYAMLENS",

        "phase": "2.11",

        "source_dataset": "faceforensics++",

        "total_videos": int(len(df)),

        "real_videos": int(
            df["label"].eq("real").sum()
        ),

        "fake_videos": int(
            df["label"].eq("fake").sum()
        ),

        "valid_videos": int(
            df["is_valid"].sum()
        ),

        "invalid_videos": int(
            (~df["is_valid"]).sum()
        ),

        "duplicate_file_occurrences": int(
            df["sha256"].duplicated().sum()
        ),

        "source_groups": int(
            df["source_group_id"].nunique()
        ),

        "total_reported_frames": int(
            valid["frame_count"].sum()
        ),

        "total_estimated_duration_seconds": round(
            float(
                valid["duration_seconds"].sum()
            ),
            3
        ),

        "total_size_mb": round(
            df["file_size_bytes"].sum()
            / (1024 * 1024),
            3
        ),

        "compression_distribution": {
            str(key): int(value)
            for key, value in
            df["compression"]
            .value_counts().items()
        },

        "manipulation_distribution": {
            str(key): int(value)
            for key, value in
            df["manipulation_method"]
            .value_counts().items()
        },

        "sample_only": True,

        "training_eligible": False,

        "official_split_verified": False,

        "validation_scope": (
            "Metadata and first-frame decoding only"
        ),

        "manifest_generated": True,
    }


def main():

    print("=" * 60)
    print("SATYAMLENS - Deepfake Video Manifest")
    print("=" * 60)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    manifest = build_video_manifest()

    report = generate_manifest_report(
        manifest
    )

    manifest_path = (
        OUTPUT_DIR / "video_manifest.parquet"
    )

    manifest.to_parquet(
        manifest_path,
        engine="pyarrow",
        compression="snappy",
        index=False
    )

    # Verify saved manifest
    restored = pd.read_parquet(
        manifest_path
    )

    pd.testing.assert_frame_equal(
        manifest,
        restored,
        check_dtype=False
    )

    report_path = (
        REPORT_DIR / "video_manifest_report.json"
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
    print("VIDEO MANIFEST SUMMARY")
    print("=" * 60)

    print(json.dumps(report, indent=4))

    print(
        "\nManifest saved:",
        manifest_path.relative_to(PROJECT_ROOT)
    )

    print(
        "Report saved:",
        report_path.relative_to(PROJECT_ROOT)
    )

    # Stop if the downloaded sample is incomplete
    if (
        report["total_videos"] != 4
        or report["real_videos"] != 2
        or report["fake_videos"] != 2
        or report["invalid_videos"] != 0
        or report["duplicate_file_occurrences"] != 0
    ):

        raise RuntimeError(
            "Video sample verification failed. "
            "Inspect the manifest report."
        )

    print(
        "\nVideo manifest generated successfully!"
    )


if __name__ == "__main__":
    main()
