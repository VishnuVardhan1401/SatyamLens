
from pathlib import Path

import cv2
import numpy as np


def validate_decoded_frame(frame):
    """Validate the structure of a decoded image."""

    if frame is None:
        raise ValueError("Frame is missing")

    if not isinstance(frame, np.ndarray):
        raise ValueError("Invalid frame data type")

    if frame.size == 0:
        raise ValueError("Empty video frame")

    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Expected a three-channel image")

    if frame.dtype != np.uint8:
        raise ValueError("Expected uint8 image data")

    return True


def validate_video(
    video_path,
    expected_frame_count=None,
    expected_width=None,
    expected_height=None
):
    """Sequentially decode and validate a video."""

    video_path = Path(video_path)

    if not video_path.is_file():
        raise FileNotFoundError(video_path)

    capture = cv2.VideoCapture(str(video_path))

    decoded_frames = 0

    try:

        if not capture.isOpened():
            raise ValueError(
                f"Cannot open video: {video_path}"
            )

        while True:

            success, frame = capture.read()

            if not success:
                break

            validate_decoded_frame(frame)

            height, width = frame.shape[:2]

            if (
                expected_width is not None
                and width != expected_width
            ):
                raise ValueError(
                    "Decoded frame width mismatch"
                )

            if (
                expected_height is not None
                and height != expected_height
            ):
                raise ValueError(
                    "Decoded frame height mismatch"
                )

            decoded_frames += 1

        if decoded_frames == 0:
            raise ValueError(
                f"No decodable frames: {video_path}"
            )

        if (
            expected_frame_count is not None
            and decoded_frames != expected_frame_count
        ):
            raise ValueError(
                f"Frame count mismatch for "
                f"{video_path.name}: "
                f"expected {expected_frame_count}, "
                f"decoded {decoded_frames}"
            )

        return {
            "decoded_frames": decoded_frames,
            "expected_frames": expected_frame_count,
            "full_decode_passed": True,
        }

    finally:

        capture.release()
