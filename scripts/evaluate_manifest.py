from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from openlip_dg.data import ManifestLipDataset, collate_lip_batch
from openlip_dg.models import build_lip_reader
from openlip_dg.utils import CharVocabulary, character_error_rate, greedy_decode


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on a manifest.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    vocab = CharVocabulary(ckpt["vocab"])
    model = build_lip_reader(ckpt["config"]["model"])
    model.load_state_dict(ckpt["model"])
    model.eval()

    dataset = ManifestLipDataset(args.manifest, vocab)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_lip_batch)

    references: list[str] = []
    hypotheses: list[str] = []
    with torch.no_grad():
        for batch in loader:
            outputs = model(batch["video"], batch["video_lengths"])
            paths = greedy_decode(outputs["logits"])
            hypotheses.extend(vocab.decode(path) for path in paths)
            references.extend(batch["texts"])

    cer = character_error_rate(references, hypotheses)
    print(f"CER: {cer:.4f}")
    for ref, hyp in list(zip(references, hypotheses))[:5]:
        print(f"REF: {ref}")
        print(f"HYP: {hyp}")


if __name__ == "__main__":
    main()
