from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml

from openlip_dg.models import build_lip_reader
from openlip_dg.utils import decreasing_aux_weights, lipreading_loss


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a synthetic forward/backward pass.")
    parser.add_argument("--config", default="configs/cmlr_demo.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    model_cfg = cfg["model"]
    model = build_lip_reader(model_cfg)
    model.set_grl_weight(cfg["training"]["grl_max_weight"])

    batch_size, time, channels, height, width = 2, 24, model_cfg["input_channels"], 96, 96
    video = torch.randn(batch_size, time, channels, height, width)
    video_lengths = torch.tensor([time, time - 4], dtype=torch.long)
    targets = torch.tensor([[2, 3, 4, 5, 0, 0], [3, 4, 6, 0, 0, 0]], dtype=torch.long)
    target_lengths = torch.tensor([4, 3], dtype=torch.long)
    speaker_ids = torch.tensor([0, 1], dtype=torch.long)

    outputs = model(video, video_lengths)
    aux_weights = decreasing_aux_weights(
        model_cfg["aux_layers"],
        cfg["training"]["aux_base_weight"],
        cfg["training"]["aux_decay"],
    )
    losses = lipreading_loss(
        outputs,
        targets,
        video_lengths,
        target_lengths,
        speaker_ids=speaker_ids,
        aux_weights=aux_weights,
        speaker_weight=cfg["training"]["speaker_adv_weight"],
    )
    losses["loss"].backward()

    print(
        "ok",
        {
            "loss": round(float(losses["loss"]), 4),
            "ctc": round(float(losses["ctc_loss"]), 4),
            "aux": round(float(losses["aux_loss"]), 4),
            "speaker": round(float(losses["speaker_loss"]), 4),
        },
    )


if __name__ == "__main__":
    main()
