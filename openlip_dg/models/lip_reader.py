from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from openlip_dg.models.grl import GradientReversal
from openlip_dg.models.modules import ConformerBlock, PositionalEncoding, VisualFrontend, lengths_to_padding_mask


@dataclass
class LipReaderConfig:
    vocab_size: int
    input_channels: int = 1
    hidden_dim: int = 256
    num_layers: int = 6
    num_heads: int = 4
    ff_expansion: int = 4
    conv_kernel_size: int = 31
    dropout: float = 0.1
    aux_layers: tuple[int, ...] = (2, 4)
    num_speakers: int = 0


class SpeakerDiscriminator(nn.Module):
    def __init__(self, hidden_dim: int, num_speakers: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_speakers),
        )

    def forward(self, features: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        mask = (~lengths_to_padding_mask(lengths, features.size(1))).unsqueeze(-1).to(features.dtype)
        pooled = (features * mask).sum(dim=1) / lengths.clamp_min(1).unsqueeze(1).to(features.dtype)
        return self.net(pooled)


class DeepSupervisedLipReader(nn.Module):
    """Conformer lip reader with InterCTC heads and optional enc-only GRL branch."""

    def __init__(self, config: LipReaderConfig) -> None:
        super().__init__()
        self.config = config
        self.frontend = VisualFrontend(config.input_channels, config.hidden_dim)
        self.positional_encoding = PositionalEncoding(config.hidden_dim, config.dropout)
        self.encoder = nn.ModuleList(
            [
                ConformerBlock(
                    dim=config.hidden_dim,
                    num_heads=config.num_heads,
                    ff_expansion=config.ff_expansion,
                    conv_kernel_size=config.conv_kernel_size,
                    dropout=config.dropout,
                )
                for _ in range(config.num_layers)
            ]
        )
        self.ctc_head = nn.Linear(config.hidden_dim, config.vocab_size)
        self.aux_heads = nn.ModuleDict(
            {str(layer): nn.Linear(config.hidden_dim, config.vocab_size) for layer in config.aux_layers}
        )

        self.grl = GradientReversal(1.0)
        self.speaker_discriminator = (
            SpeakerDiscriminator(config.hidden_dim, config.num_speakers, config.dropout)
            if config.num_speakers > 0
            else None
        )

    def set_grl_weight(self, weight: float) -> None:
        self.grl.weight = float(weight)

    def forward(self, video: torch.Tensor, video_lengths: torch.Tensor) -> dict[str, torch.Tensor | dict[int, torch.Tensor]]:
        features = self.frontend(video)
        features = self.positional_encoding(features)
        padding_mask = lengths_to_padding_mask(video_lengths, features.size(1))

        aux_logits: dict[int, torch.Tensor] = {}
        encoded = features
        for layer_idx, block in enumerate(self.encoder, start=1):
            encoded = block(encoded, padding_mask)
            if str(layer_idx) in self.aux_heads:
                aux_logits[layer_idx] = self.aux_heads[str(layer_idx)](encoded)

        outputs: dict[str, torch.Tensor | dict[int, torch.Tensor]] = {
            "logits": self.ctc_head(encoded),
            "aux_logits": aux_logits,
            "features": encoded,
        }
        if self.speaker_discriminator is not None:
            outputs["speaker_logits"] = self.speaker_discriminator(self.grl(encoded), video_lengths)
        return outputs


def build_lip_reader(config: dict) -> DeepSupervisedLipReader:
    cfg = LipReaderConfig(
        vocab_size=int(config["vocab_size"]),
        input_channels=int(config.get("input_channels", 1)),
        hidden_dim=int(config.get("hidden_dim", 256)),
        num_layers=int(config.get("num_layers", 6)),
        num_heads=int(config.get("num_heads", 4)),
        ff_expansion=int(config.get("ff_expansion", 4)),
        conv_kernel_size=int(config.get("conv_kernel_size", 31)),
        dropout=float(config.get("dropout", 0.1)),
        aux_layers=tuple(int(x) for x in config.get("aux_layers", [2, 4])),
        num_speakers=int(config.get("num_speakers", 0)),
    )
    return DeepSupervisedLipReader(cfg)
