"""Real CPU SFT training loop for packed and unpacked batches."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch.optim import AdamW

from sft_forge.data import ConversationExample
from sft_forge.model import ModelConfig, SFTTransformer
from sft_forge.packing import pack_examples, packed_batch_tensors, unpacked_batch_tensors
from sft_forge.tokenizer import ByteTokenizer


@dataclass
class TrainConfig:
    epochs: int = 3
    batch_size: int = 4
    lr: float = 3e-3
    weight_decay: float = 0.01
    max_seq_len: int = 192
    pack: bool = True
    seed: int = 0
    device: str = "cpu"
    log_every: int = 1
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 128
    dropout: float = 0.0
    grad_clip: float = 1.0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrainResult:
    history: list[dict[str, float | int]]
    checkpoint_dir: str | None
    final_loss: float
    steps: int
    packed: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "history": self.history,
            "checkpoint_dir": self.checkpoint_dir,
            "final_loss": self.final_loss,
            "steps": self.steps,
            "packed": self.packed,
        }


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def build_model(tokenizer: ByteTokenizer, config: TrainConfig) -> SFTTransformer:
    model_config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=config.d_model,
        n_heads=config.n_heads,
        n_layers=config.n_layers,
        d_ff=config.d_ff,
        max_seq_len=config.max_seq_len,
        dropout=config.dropout,
        pad_id=tokenizer.pad_id,
    )
    return SFTTransformer(model_config)


def _iterate_packed(
    examples: list[ConversationExample],
    config: TrainConfig,
    pad_id: int,
) -> list[dict[str, torch.Tensor]]:
    report = pack_examples(examples, config.max_seq_len, pad_id=pad_id)
    batches: list[dict[str, torch.Tensor]] = []
    sequences = list(report.sequences)
    for start in range(0, len(sequences), config.batch_size):
        chunk = sequences[start : start + config.batch_size]
        batches.append(packed_batch_tensors(chunk, device=config.device))
    return batches


def _iterate_unpacked(
    examples: list[ConversationExample],
    config: TrainConfig,
    pad_id: int,
) -> list[dict[str, torch.Tensor]]:
    batches: list[dict[str, torch.Tensor]] = []
    for start in range(0, len(examples), config.batch_size):
        chunk = examples[start : start + config.batch_size]
        batches.append(
            unpacked_batch_tensors(
                chunk,
                max_seq_len=config.max_seq_len,
                pad_id=pad_id,
                device=config.device,
            )
        )
    return batches


def train_sft(
    examples: list[ConversationExample],
    tokenizer: ByteTokenizer,
    config: TrainConfig | None = None,
    *,
    model: SFTTransformer | None = None,
    output_dir: str | Path | None = None,
    template: str = "chatml",
) -> tuple[SFTTransformer, TrainResult]:
    if not examples:
        raise ValueError("training requires at least one example")
    config = config or TrainConfig()
    set_seed(config.seed)
    device = torch.device(config.device)
    model = model or build_model(tokenizer, config)
    model.to(device)
    model.train()
    optimizer = AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    history: list[dict[str, float | int]] = []
    step = 0
    last_loss = float("nan")
    for epoch in range(1, config.epochs + 1):
        order = list(examples)
        random.Random(config.seed + epoch).shuffle(order)
        batches = (
            _iterate_packed(order, config, tokenizer.pad_id)
            if config.pack
            else _iterate_unpacked(order, config, tokenizer.pad_id)
        )
        epoch_loss = 0.0
        epoch_steps = 0
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            output = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                position_ids=batch["position_ids"],
                document_ids=batch["document_ids"],
                labels=batch["labels"],
            )
            loss = output["loss"]
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite training loss at step {step}")
            loss.backward()
            if config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            last_loss = float(loss.detach().cpu())
            epoch_loss += last_loss
            epoch_steps += 1
            step += 1
            if config.log_every and step % config.log_every == 0:
                history.append(
                    {
                        "step": step,
                        "epoch": epoch,
                        "loss": last_loss,
                    }
                )
        history.append(
            {
                "step": step,
                "epoch": epoch,
                "epoch_loss": epoch_loss / max(epoch_steps, 1),
            }
        )

    checkpoint_dir = None
    if output_dir is not None:
        checkpoint_dir = str(
            save_checkpoint(model, tokenizer, config, output_dir, template=template)
        )
    result = TrainResult(
        history=history,
        checkpoint_dir=checkpoint_dir,
        final_loss=last_loss,
        steps=step,
        packed=config.pack,
    )
    return model, result


def save_checkpoint(
    model: SFTTransformer,
    tokenizer: ByteTokenizer,
    config: TrainConfig,
    output_dir: str | Path,
    *,
    template: str = "chatml",
) -> Path:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path / "model.pt")
    payload = {
        "model_config": model.config.as_dict(),
        "train_config": config.as_dict(),
        "template": template,
        "special_tokens": list(tokenizer.special_tokens),
        "vocab_size": tokenizer.vocab_size,
    }
    (path / "config.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def load_checkpoint(
    checkpoint_dir: str | Path,
    *,
    device: str = "cpu",
) -> tuple[SFTTransformer, ByteTokenizer, dict[str, Any]]:
    path = Path(checkpoint_dir)
    config_path = path / "config.json"
    weights_path = path / "model.pt"
    if not config_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(f"checkpoint is missing config.json or model.pt in {path}")
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    tokenizer = ByteTokenizer(payload["special_tokens"])
    model = SFTTransformer(ModelConfig(**payload["model_config"]))
    state = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, tokenizer, payload
