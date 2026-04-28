from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def ctc_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    input_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
    blank_id: int = 0,
) -> torch.Tensor:
    """Compute CTC loss for logits shaped [B, T, V]."""

    log_probs = F.log_softmax(logits, dim=-1).transpose(0, 1)
    return F.ctc_loss(
        log_probs,
        targets,
        input_lengths.cpu(),
        target_lengths.cpu(),
        blank=blank_id,
        zero_infinity=True,
    )


def decreasing_aux_weights(aux_layers: list[int] | tuple[int, ...], base_weight: float = 0.3, decay: float = 0.7) -> dict[int, float]:
    """Assign stronger supervision to shallower auxiliary layers."""

    sorted_layers = sorted(int(layer) for layer in aux_layers)
    return {layer: float(base_weight) * (float(decay) ** idx) for idx, layer in enumerate(sorted_layers)}


def lipreading_loss(
    outputs: dict,
    targets: torch.Tensor,
    input_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
    speaker_ids: torch.Tensor | None = None,
    aux_weights: dict[int, float] | None = None,
    speaker_weight: float = 0.0,
    blank_id: int = 0,
) -> dict[str, torch.Tensor]:
    """Combine final CTC, optional InterCTC and optional speaker adversarial losses."""

    main = ctc_loss(outputs["logits"], targets, input_lengths, target_lengths, blank_id)
    total = main
    aux_total = torch.zeros_like(main)

    if aux_weights:
        for layer, weight in aux_weights.items():
            aux_logits = outputs.get("aux_logits", {}).get(layer)
            if aux_logits is None:
                continue
            layer_loss = ctc_loss(aux_logits, targets, input_lengths, target_lengths, blank_id)
            aux_total = aux_total + float(weight) * layer_loss
        total = total + aux_total

    speaker_loss = torch.zeros_like(main)
    if speaker_ids is not None and "speaker_logits" in outputs and speaker_weight > 0:
        speaker_loss = nn.CrossEntropyLoss()(outputs["speaker_logits"], speaker_ids)
        total = total + float(speaker_weight) * speaker_loss

    return {
        "loss": total,
        "ctc_loss": main.detach(),
        "aux_loss": aux_total.detach(),
        "speaker_loss": speaker_loss.detach(),
    }


def greedy_decode(logits: torch.Tensor) -> list[list[int]]:
    """CTC greedy path decoding for logits shaped [B, T, V]."""

    return logits.argmax(dim=-1).tolist()
