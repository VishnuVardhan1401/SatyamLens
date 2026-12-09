
import json

import cv2
import numpy as np
import pandas as pd
import pytest

from src.preprocessing.video_manifest import (
    calculate_sha256,
    parse_video_identity,
)

from src.data_validation.video_validator import (
    validate_decoded_frame,
    validate_video,
)

from src.preprocessing.frame_extractor import (
    sample_frame_indices,
    resize_with_padding,
    extract_video_frames,
)

from src.preprocessing.split_validator import (
    validate_video_splits,
)


# ==========================================
# VIDEO MANIFEST TESTS
# ==========================================

def test_real_video_identity(tmp_path):

    path = tmp_path / (
        "original_sequences/youtube/"
        "c23/videos/585.mp4"
    )

    identity = parse_video_identity(
        path, tmp_path
    )

    assert identity["label"] == "real"
    assert identity["label_id"] == 0
    assert identity["compression"] == "c23"

    assert identity["sample_only"] is True


def test_fake_video_identity(tmp_path):

    path = tmp_path / (
        "manipulated_sequences/Deepfakes/"
        "c23/videos/585_599.mp4"
    )

    identity = parse_video_identity(
        path, tmp_path
    )

    assert identity["label"] == "fake"
    assert identity["label_id"] == 1

    assert identity[
        "manipulation_method"
    ] == "Deepfakes"

    assert set(
        json.loads(identity["source_video_ids"])
    ) == {"585", "599"}


def test_invalid_video_path(tmp_path):

    with pytest.raises(ValueError):

        parse_video_identity(
            tmp_path / "unknown.mp4",
            tmp_path
        )


def test_file_checksum(tmp_path):

    path = tmp_path / "sample.bin"

    path.write_bytes(b"SATYAMLENS")

    first = calculate_sha256(path)

    assert len(first) == 64

    assert first == calculate_sha256(path)

    path.write_bytes(b"Modified content")

    assert calculate_sha256(path) != first


# ==========================================
# FRAME VALIDATION TESTS
# ==========================================

def test_valid_decoded_frame():

    frame = np.zeros(
        (100, 100, 3),
        dtype=np.uint8
    )

    assert validate_decoded_frame(frame) is True


@pytest.mark.parametrize(
    "frame",
    [
        None,

        np.zeros(
            (0, 0, 3),
            dtype=np.uint8
        ),

        np.zeros(
            (10, 10),
            dtype=np.uint8
        ),

        np.zeros(
            (10, 10, 4),
            dtype=np.uint8
        ),

        np.zeros(
            (10, 10, 3),
            dtype=np.float32
        ),
    ]
)
def test_invalid_decoded_frame(frame):

    with pytest.raises(ValueError):
        validate_decoded_frame(frame)


# ==========================================
# FRAME SAMPLING TESTS
# ==========================================

def test_uniform_frame_sampling():

    indices = sample_frame_indices(400, 16)

    assert len(indices) == 16
    assert len(set(indices)) == 16
    assert indices[0] == 0
    assert indices[-1] == 399


def test_short_video_sampling():

    assert sample_frame_indices(
        5, 16
    ) == [0, 1, 2, 3, 4]


def test_single_frame_sampling():

    assert sample_frame_indices(
        1, 16
    ) == [0]


@pytest.mark.parametrize(
    "total, maximum",
    [
        (0, 16),
        (-1, 16),
        (100, 0),
    ]
)
def test_invalid_sampling(total, maximum):

    with pytest.raises(ValueError):

        sample_frame_indices(
            total, maximum
        )


def test_aspect_ratio_preserving_resize():

    frame = np.full(
        (480, 640, 3),
        255,
        dtype=np.uint8
    )

    resized = resize_with_padding(
        frame, 224
    )

    assert resized.shape == (224, 224, 3)

    assert resized.dtype == np.uint8

    assert (resized[:28] == 0).all()

    assert (resized[28:196] == 255).all()

    assert (resized[196:] == 0).all()


# ==========================================
# SYNTHETIC VIDEO DECODING TESTS
# ==========================================

class FakeCapture:
    """Simulate a video containing four frames."""

    def __init__(self, path):

        self.frames = [
            np.full(
                (48, 64, 3),
                value,
                dtype=np.uint8
            )
            for value in [20, 60, 100, 150]
        ]

        self.index = 0

    def isOpened(self):

        return True

    def read(self):

        if self.index >= len(self.frames):
            return False, None

        frame = self.frames[self.index]

        self.index += 1

        return True, frame

    def release(self):

        pass


def test_full_video_decoding(
    tmp_path,
    monkeypatch
):

    path = tmp_path / "synthetic.mp4"

    path.write_bytes(b"synthetic test")

    monkeypatch.setattr(
        cv2, "VideoCapture", FakeCapture
    )

    report = validate_video(
        path,
        expected_frame_count=4,
        expected_width=64,
        expected_height=48
    )

    assert report["decoded_frames"] == 4

    assert report["full_decode_passed"] is True


def test_frame_count_mismatch(
    tmp_path,
    monkeypatch
):

    path = tmp_path / "synthetic.mp4"

    path.write_bytes(b"synthetic test")

    monkeypatch.setattr(
        cv2, "VideoCapture", FakeCapture
    )

    with pytest.raises(ValueError):

        validate_video(
            path,
            expected_frame_count=5
        )


def test_extract_synthetic_frames(
    tmp_path,
    monkeypatch
):

    monkeypatch.setattr(
        cv2, "VideoCapture", FakeCapture
    )

    output_dir = tmp_path / "frames"

    records = extract_video_frames(
        video_path=tmp_path / "synthetic.mp4",
        output_dir=output_dir,
        total_frames=4,
        max_frames=2,
        image_size=224
    )

    assert len(records) == 2

    assert [
        row["frame_index"]
        for row in records
    ] == [0, 3]

    images = list(
        output_dir.glob("*.jpg")
    )

    assert len(images) == 2

    for path in images:

        image = cv2.imread(str(path))

        assert image is not None

        assert image.shape == (224, 224, 3)


# ==========================================
# VIDEO SPLIT VALIDATION TESTS
# ==========================================

@pytest.fixture
def video_manifests():

    videos = pd.DataFrame([
        {
            "video_id": "video_1",
            "source_dataset": "faceforensics++",
            "source_video_ids": '["585"]',
            "source_group_id": "group_1",
            "split": "unassigned",
            "sample_only": True,
            "label": "real",
            "label_id": 0,
            "frame_count": 10,
            "sha256": "checksum_1",
        },
        {
            "video_id": "video_2",
            "source_dataset": "faceforensics++",
            "source_video_ids": '["585", "599"]',
            "source_group_id": "group_1",
            "split": "unassigned",
            "sample_only": True,
            "label": "fake",
            "label_id": 1,
            "frame_count": 10,
            "sha256": "checksum_2",
        },
    ])

    frames = []

    for row in videos.to_dict("records"):

        frames.append({
            "frame_id": row["video_id"] + ":0",
            "frame_path": row["video_id"] + ".jpg",
            "video_id": row["video_id"],
            "source_dataset": row["source_dataset"],
            "source_video_ids": row["source_video_ids"],
            "source_group_id": row["source_group_id"],
            "split": row["split"],
            "sample_only": row["sample_only"],
            "training_eligible": False,
            "label": row["label"],
            "label_id": row["label_id"],
            "frame_index": 0,
        })

    return videos, pd.DataFrame(frames)


def test_valid_sample_video_splits(video_manifests):

    videos, frames = video_manifests

    report = validate_video_splits(
        videos, frames
    )

    assert report[
        "video_split_validation_passed"
    ] is True

    assert report[
        "training_eligible_sample_frames"
    ] == 0


def test_orphan_frame_rejected(video_manifests):

    videos, frames = video_manifests

    frames.loc[0, "video_id"] = "missing_video"

    with pytest.raises(
        ValueError,
        match="Frame without parent video"
    ):

        validate_video_splits(videos, frames)


def test_parent_label_mismatch(video_manifests):

    videos, frames = video_manifests

    frames.loc[0, "label"] = "fake"

    with pytest.raises(
        ValueError,
        match="Frame/parent mismatch"
    ):

        validate_video_splits(videos, frames)


def test_sample_training_rejected(video_manifests):

    videos, frames = video_manifests

    frames.loc[0, "training_eligible"] = True

    with pytest.raises(
        ValueError,
        match="Sample frames marked training eligible"
    ):

        validate_video_splits(videos, frames)


def test_related_video_leakage_rejected(
    video_manifests
):

    videos, frames = video_manifests

    videos["sample_only"] = False
    frames["sample_only"] = False

    videos["split"] = ["train", "test"]
    frames["split"] = ["train", "test"]

    with pytest.raises(
        ValueError,
        match="Source-video group crosses splits"
    ):

        validate_video_splits(videos, frames)


def test_inconsistent_source_groups_rejected(
    video_manifests
):

    videos, frames = video_manifests

    videos.loc[1, "source_group_id"] = "group_2"
    frames.loc[1, "source_group_id"] = "group_2"

    with pytest.raises(
        ValueError,
        match="Related videos assigned different groups"
    ):

        validate_video_splits(videos, frames)
