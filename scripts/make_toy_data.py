from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Create tiny random ROI data for local demos.")
    parser.add_argument("--output-dir", default="data/roi_samples")
    parser.add_argument("--manifest", default="data/manifest.toy.csv")
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--size", type=int, default=96)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    texts = [
        "明天下午两点开会",
        "欢迎使用唇语识别系统",
        "跨域泛化能力测试",
        "深度监督提升收敛",
    ]

    rows = []
    rng = np.random.default_rng(42)
    for idx in range(args.num_samples):
        array = rng.integers(0, 256, size=(args.frames, args.size, args.size), dtype=np.uint8)
        path = output_dir / f"toy_{idx:04d}.npy"
        np.save(path, array)
        rows.append(
            {
                "video_path": str(path),
                "text": texts[idx % len(texts)],
                "speaker_id": idx % 4,
            }
        )

    manifest = Path(args.manifest)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(manifest, index=False)
    print(f"wrote {manifest} with {len(rows)} samples")


if __name__ == "__main__":
    main()
