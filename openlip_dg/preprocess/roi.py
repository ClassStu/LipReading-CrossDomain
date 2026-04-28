from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def center_mouth_crop(frame: np.ndarray, size: int = 96) -> np.ndarray:
    """A dependency-light placeholder crop around the lower-center face area.

    For serious experiments, replace this function with a landmark detector
    such as RetinaFace/MediaPipe and align faces before cropping the lip ROI.
    """

    height, width = frame.shape[:2]
    crop_w = min(width, int(width * 0.42))
    crop_h = min(height, int(height * 0.28))
    cx = width // 2
    cy = int(height * 0.64)
    x1 = max(0, cx - crop_w // 2)
    y1 = max(0, cy - crop_h // 2)
    x2 = min(width, x1 + crop_w)
    y2 = min(height, y1 + crop_h)
    roi = frame[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)


def video_to_roi_npy(video_path: str | Path, output_path: str | Path, size: int = 96, max_frames: int | None = None) -> Path:
    video_path = Path(video_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    frames: list[np.ndarray] = []
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(center_mouth_crop(frame, size=size))
        if max_frames is not None and len(frames) >= max_frames:
            break
    cap.release()

    if not frames:
        raise RuntimeError(f"No frames decoded from {video_path}")
    np.save(output_path, np.stack(frames, axis=0).astype(np.uint8))
    return output_path
