
from pathlib import Path

import cv2
import numpy as np

from src.data_validation.video_validator import (
    validate_decoded_frame,
)


def sample_frame_indices(
    total_frames,
    max_frames=16
):
    """Select evenly spaced frame indices."""

    if total_frames <= 0:
        raise ValueError(
            "Total frames must be positive"
        )

    if max_frames <= 0:
        raise ValueError(
            "Maximum frames must be positive"
        )

    count = min(total_frames, max_frames)

    indices = np.linspace(
        0,
        total_frames - 1,
        num=count,
        dtype=int
    ).tolist()

    return indices


def resize_with_padding(
    frame,
    image_size=224
):
    """Resize without stretching the original image."""

    validate_decoded_frame(frame)

    if image_size <= 0:
        raise ValueError(
            "Image size must be positive"
        )

    height, width = frame.shape[:2]

    scale = min(
        image_size / width,
        image_size / height
    )

    new_width = max(
        1, round(width * scale)
    )

    new_height = max(
        1, round(height * scale)
    )

    interpolation = (
        cv2.INTER_AREA
        if scale < 1
        else cv2.INTER_LINEAR
    )

    resized = cv2.resize(
        frame,
        (new_width, new_height),
        interpolation=interpolation
    )

    canvas = np.zeros(
        (image_size, image_size, 3),
        dtype=np.uint8
    )

    x_offset = (
        image_size - new_width
    ) // 2

    y_offset = (
        image_size - new_height
    ) // 2

    canvas[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized

    return canvas


def extract_video_frames(
    video_path,
    output_dir,
    total_frames,
    max_frames=16,
    image_size=224,
    jpeg_quality=95
):
    """Extract selected frames using sequential decoding."""

    video_path = Path(video_path)
    output_dir = Path(output_dir)

    if not 0 <= jpeg_quality <= 100:
        raise ValueError("Invalid JPEG quality")

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    selected_indices = sample_frame_indices(
        total_frames,
        max_frames
    )

    selected_set = set(selected_indices)

    capture = cv2.VideoCapture(
        str(video_path)
    )

    records = []
    frame_index = 0

    try:

        if not capture.isOpened():
            raise ValueError(
                f"Cannot open video: {video_path}"
            )

        while True:

            success, frame = capture.read()

            if not success:
                break

            if frame_index in selected_set:

                validate_decoded_frame(frame)

                original_height, original_width = (
                    frame.shape[:2]
                )

                processed = resize_with_padding(
                    frame,
                    image_size
                )

                filename = (
                    f"frame_{frame_index:06d}.jpg"
                )

                output_path = (
                    output_dir / filename
                )

                saved = cv2.imwrite(
                    str(output_path),
                    processed,
                    [
                        cv2.IMWRITE_JPEG_QUALITY,
                        jpeg_quality
                    ]
                )

                if not saved:
                    raise IOError(
                        f"Could not save {output_path}"
                    )

                restored = cv2.imread(
                    str(output_path)
                )

                validate_decoded_frame(restored)

                if restored.shape != (
                    image_size,
                    image_size,
                    3
                ):
                    raise ValueError(
                        "Saved image shape mismatch"
                    )

                records.append({
                    "frame_index": frame_index,
                    "frame_path": str(output_path),
                    "original_width": original_width,
                    "original_height": original_height,
                    "output_width": image_size,
                    "output_height": image_size,
                })

            frame_index += 1

        if frame_index != total_frames:
            raise ValueError(
                "Frame count changed during extraction"
            )

        actual_indices = [
            record["frame_index"]
            for record in records
        ]

        if actual_indices != selected_indices:
            raise ValueError(
                "Extracted frame indices do not match "
                "the sampling plan"
            )

        return records

    finally:

        capture.release()
