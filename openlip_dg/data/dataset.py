from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from openlip_dg.utils.vocab import CharVocabulary


class ManifestLipDataset(Dataset):
    """Load preprocessed lip ROI arrays from a CSV manifest.

    Expected columns:
    - video_path: path to a .npy ROI sequence, shape [T, H, W] or [T, H, W, C]
    - text: transcript
    - speaker_id: optional integer speaker id for adversarial training
    """

    def __init__(self, manifest_path: str | Path, vocab: CharVocabulary, root_dir: str | Path | None = None) -> None:
        self.manifest_path = Path(manifest_path)
        self.root_dir = Path(root_dir) if root_dir else self.manifest_path.parent
        self.vocab = vocab
        self.rows = pd.read_csv(self.manifest_path).to_dict("records")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        video_path = Path(row["video_path"])
        if not video_path.is_absolute():
            video_path = self.root_dir / video_path

        video = np.load(video_path)
        if video.ndim == 3:
            video = video[:, None, :, :]
        elif video.ndim == 4 and video.shape[-1] in (1, 3):
            video = np.transpose(video, (0, 3, 1, 2))
        else:
            raise ValueError(f"Unsupported ROI shape {video.shape} in {video_path}")

        video_tensor = torch.from_numpy(video).float()
        if video_tensor.max() > 2.0:
            video_tensor = video_tensor / 255.0

        target = torch.tensor(self.vocab.encode(str(row["text"])), dtype=torch.long)
        speaker_id = int(row.get("speaker_id", -1)) if "speaker_id" in row else -1
        return {
            "video": video_tensor,
            "video_length": video_tensor.size(0),
            "target": target,
            "target_length": target.numel(),
            "text": str(row["text"]),
            "speaker_id": speaker_id,
        }


def collate_lip_batch(samples: list[dict]) -> dict[str, torch.Tensor | list[str]]:
    max_t = max(item["video"].size(0) for item in samples)
    max_u = max(item["target"].numel() for item in samples)
    channels, height, width = samples[0]["video"].shape[1:]

    videos = []
    targets = []
    for item in samples:
        video = item["video"]
        pad_t = max_t - video.size(0)
        videos.append(F.pad(video, (0, 0, 0, 0, 0, 0, 0, pad_t)))

        target = item["target"]
        targets.append(F.pad(target, (0, max_u - target.numel()), value=0))

    return {
        "video": torch.stack(videos).reshape(len(samples), max_t, channels, height, width),
        "video_lengths": torch.tensor([item["video_length"] for item in samples], dtype=torch.long),
        "targets": torch.stack(targets),
        "target_lengths": torch.tensor([item["target_length"] for item in samples], dtype=torch.long),
        "speaker_ids": torch.tensor([item["speaker_id"] for item in samples], dtype=torch.long),
        "texts": [item["text"] for item in samples],
    }
