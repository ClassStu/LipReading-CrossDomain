from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from openlip_dg.data import ManifestLipDataset, collate_lip_batch
from openlip_dg.models import build_lip_reader
from openlip_dg.utils import CharVocabulary, decreasing_aux_weights, lipreading_loss


def build_vocab_if_needed(manifest_path: str, vocab_path: str) -> CharVocabulary:
    vocab_file = Path(vocab_path)
    if vocab_file.exists():
        return CharVocabulary.from_file(vocab_file)
    texts = pd.read_csv(manifest_path)["text"].astype(str).tolist()
    vocab = CharVocabulary.from_texts(texts)
    vocab_file.parent.mkdir(parents=True, exist_ok=True)
    vocab.save(vocab_file)
    return vocab


def grl_weight_for_epoch(epoch: int, warmup_epochs: int, max_weight: float) -> float:
    if epoch < warmup_epochs:
        return 0.0
    return float(max_weight)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OpenLip-DG from a CSV manifest.")
    parser.add_argument("--config", default="configs/cmlr_demo.yaml")
    parser.add_argument("--output", default="outputs/demo_model.pt")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    vocab = build_vocab_if_needed(cfg["data"]["train_manifest"], cfg["data"]["vocab_path"])
    cfg["model"]["vocab_size"] = len(vocab)

    dataset = ManifestLipDataset(cfg["data"]["train_manifest"], vocab)
    loader = DataLoader(
        dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        collate_fn=collate_lip_batch,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_lip_reader(cfg["model"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["training"]["lr"])
    aux_weights = decreasing_aux_weights(
        cfg["model"]["aux_layers"],
        cfg["training"]["aux_base_weight"],
        cfg["training"]["aux_decay"],
    )

    model.train()
    for epoch in range(cfg["training"]["epochs"]):
        model.set_grl_weight(
            grl_weight_for_epoch(
                epoch,
                cfg["training"]["grl_warmup_epochs"],
                cfg["training"]["grl_max_weight"],
            )
        )
        progress = tqdm(loader, desc=f"epoch {epoch + 1}")
        for batch in progress:
            batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
            outputs = model(batch["video"], batch["video_lengths"])
            speaker_ids = batch["speaker_ids"] if (batch["speaker_ids"] >= 0).all() else None
            losses = lipreading_loss(
                outputs,
                batch["targets"],
                batch["video_lengths"],
                batch["target_lengths"],
                speaker_ids=speaker_ids,
                aux_weights=aux_weights,
                speaker_weight=cfg["training"]["speaker_adv_weight"],
                blank_id=cfg["training"]["blank_id"],
            )
            optimizer.zero_grad(set_to_none=True)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
            progress.set_postfix(loss=float(losses["loss"]))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": cfg, "vocab": vocab.id_to_token}, output)
    print(f"saved checkpoint to {output}")


if __name__ == "__main__":
    main()
