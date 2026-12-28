"""Per-domain assistant-only perplexity reports."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from sft_forge.data import ConversationExample
from sft_forge.model import SFTTransformer, token_nll
from sft_forge.packing import unpacked_batch_tensors
from sft_forge.tokenizer import ByteTokenizer


@dataclass(frozen=True)
class DomainMetrics:
    domain: str
    examples: int
    tokens: int
    loss: float
    perplexity: float

    def as_dict(self) -> dict[str, float | int | str]:
        return {
            "domain": self.domain,
            "examples": self.examples,
            "tokens": self.tokens,
            "loss": self.loss,
            "perplexity": self.perplexity,
        }


@dataclass
class PerplexityReport:
    domains: list[DomainMetrics]
    overall: DomainMetrics
    template: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "template": self.template,
            "domains": [item.as_dict() for item in self.domains],
            "overall": self.overall.as_dict(),
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.as_dict(), indent=indent)

    def to_markdown(self) -> str:
        lines = [
            "| Domain | Examples | Assistant tokens | Loss | Perplexity |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for item in [*self.domains, self.overall]:
            lines.append(
                f"| {item.domain} | {item.examples} | {item.tokens} | "
                f"{item.loss:.4f} | {item.perplexity:.4f} |"
            )
        return "\n".join(lines)

    def to_table(self) -> str:
        header = f"{'Domain':<12} {'Examples':>8} {'Tokens':>8} {'Loss':>10} {'PPL':>10}"
        rule = "-" * len(header)
        rows = [header, rule]
        for item in [*self.domains, self.overall]:
            rows.append(
                f"{item.domain:<12} {item.examples:>8} {item.tokens:>8} "
                f"{item.loss:>10.4f} {item.perplexity:>10.4f}"
            )
        return "\n".join(rows)


def _safe_perplexity(loss: float) -> float:
    if not math.isfinite(loss):
        return float("inf")
    try:
        return math.exp(loss)
    except OverflowError:
        return float("inf")


@torch.no_grad()
def evaluate_perplexity(
    model: SFTTransformer,
    examples: Sequence[ConversationExample],
    tokenizer: ByteTokenizer,
    *,
    max_seq_len: int | None = None,
    batch_size: int = 4,
    device: str = "cpu",
    template: str = "chatml",
) -> PerplexityReport:
    if not examples:
        raise ValueError("evaluation requires at least one example")
    model.eval()
    model.to(device)
    seq_len = max_seq_len or model.config.max_seq_len
    grouped: dict[str, list[ConversationExample]] = defaultdict(list)
    for example in examples:
        grouped[example.domain].append(example)

    domain_metrics: list[DomainMetrics] = []
    overall_nll = 0.0
    overall_tokens = 0
    overall_examples = 0
    for domain in sorted(grouped):
        nll, tokens = _domain_nll(
            model,
            grouped[domain],
            tokenizer,
            max_seq_len=seq_len,
            batch_size=batch_size,
            device=device,
        )
        loss = (nll / tokens) if tokens else float("nan")
        domain_metrics.append(
            DomainMetrics(
                domain=domain,
                examples=len(grouped[domain]),
                tokens=tokens,
                loss=loss,
                perplexity=_safe_perplexity(loss) if tokens else float("nan"),
            )
        )
        overall_nll += nll
        overall_tokens += tokens
        overall_examples += len(grouped[domain])

    overall_loss = (overall_nll / overall_tokens) if overall_tokens else float("nan")
    overall = DomainMetrics(
        domain="overall",
        examples=overall_examples,
        tokens=overall_tokens,
        loss=overall_loss,
        perplexity=_safe_perplexity(overall_loss) if overall_tokens else float("nan"),
    )
    return PerplexityReport(domains=domain_metrics, overall=overall, template=template)


def _domain_nll(
    model: SFTTransformer,
    examples: Sequence[ConversationExample],
    tokenizer: ByteTokenizer,
    *,
    max_seq_len: int,
    batch_size: int,
    device: str,
) -> tuple[float, int]:
    total_nll = 0.0
    total_tokens = 0
    for start in range(0, len(examples), batch_size):
        chunk = list(examples[start : start + batch_size])
        batch = unpacked_batch_tensors(
            chunk,
            max_seq_len=max_seq_len,
            pad_id=tokenizer.pad_id,
            device=device,
        )
        output = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            position_ids=batch["position_ids"],
            document_ids=batch["document_ids"],
        )
        nll, tokens = token_nll(output["logits"], batch["labels"])
        total_nll += float(nll.cpu())
        total_tokens += int(tokens.cpu())
    return total_nll, total_tokens


def write_report(report: PerplexityReport, output_dir: str | Path) -> tuple[Path, Path]:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    json_path = path / "perplexity.json"
    md_path = path / "perplexity.md"
    json_path.write_text(report.to_json() + "\n", encoding="utf-8")
    md_path.write_text(report.to_markdown() + "\n", encoding="utf-8")
    return json_path, md_path
