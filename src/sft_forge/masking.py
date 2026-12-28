"""Assistant-only label masking and inspection helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from sft_forge.templates import EncodedConversation, Span

IGNORE_INDEX = -100


@dataclass(frozen=True)
class MaskStats:
    total_tokens: int
    supervised_tokens: int
    ignored_tokens: int
    supervised_ratio: float

    def as_dict(self) -> dict[str, float | int]:
        return {
            "total_tokens": self.total_tokens,
            "supervised_tokens": self.supervised_tokens,
            "ignored_tokens": self.ignored_tokens,
            "supervised_ratio": self.supervised_ratio,
        }


def build_labels(
    encoded: EncodedConversation,
    *,
    ignore_index: int = IGNORE_INDEX,
) -> list[int]:
    """Copy ``input_ids`` and mask every non-assistant token with ``ignore_index``."""
    labels = [ignore_index] * len(encoded.input_ids)
    for span in encoded.spans:
        if not span.supervised:
            continue
        for index in range(span.start, span.end):
            labels[index] = encoded.input_ids[index]
    return labels


def apply_ignore_mask(
    labels: Sequence[int],
    ignore_positions: Sequence[int],
    *,
    ignore_index: int = IGNORE_INDEX,
) -> list[int]:
    masked = list(labels)
    for index in ignore_positions:
        if index < 0 or index >= len(masked):
            raise IndexError(f"ignore position {index} is out of range for length {len(masked)}")
        masked[index] = ignore_index
    return masked


def mask_document_boundaries(
    labels: Sequence[int],
    document_ids: Sequence[int],
    *,
    ignore_index: int = IGNORE_INDEX,
    pad_document_id: int = -1,
) -> list[int]:
    """Mask pad tokens and the first token of every packed document.

    Causal LM loss uses ``labels[t+1]``. Masking the first token of document B
    prevents the last token of document A from supervising B.
    """
    if len(labels) != len(document_ids):
        raise ValueError("labels and document_ids must have the same length")
    masked = list(labels)
    previous: int | None = None
    for index, document_id in enumerate(document_ids):
        if document_id == pad_document_id:
            masked[index] = ignore_index
            previous = document_id
            continue
        if previous is None or document_id != previous:
            masked[index] = ignore_index
        previous = document_id
    return masked


def mask_stats(
    labels: Sequence[int],
    *,
    ignore_index: int = IGNORE_INDEX,
) -> MaskStats:
    total = len(labels)
    supervised = sum(1 for label in labels if label != ignore_index)
    ignored = total - supervised
    ratio = (supervised / total) if total else 0.0
    return MaskStats(
        total_tokens=total,
        supervised_tokens=supervised,
        ignored_tokens=ignored,
        supervised_ratio=ratio,
    )


def inspect_mask(
    encoded: EncodedConversation,
    labels: Sequence[int],
    tokenizer_decode,
    *,
    ignore_index: int = IGNORE_INDEX,
) -> list[dict[str, object]]:
    """Return a token-level view of supervision for debugging and CLI inspection."""
    if len(labels) != len(encoded.input_ids):
        raise ValueError("labels must align with input_ids")
    rows: list[dict[str, object]] = []
    span_for_index = _span_index(encoded.spans, len(encoded.input_ids))
    for index, (token_id, label) in enumerate(zip(encoded.input_ids, labels, strict=True)):
        span = span_for_index[index]
        rows.append(
            {
                "index": index,
                "token_id": token_id,
                "token": tokenizer_decode([token_id]),
                "role": span.role if span is not None else "unknown",
                "label": label,
                "supervised": label != ignore_index,
            }
        )
    return rows


def _span_index(spans: Sequence[Span], length: int) -> list[Span | None]:
    mapping: list[Span | None] = [None] * length
    for span in spans:
        for index in range(span.start, span.end):
            mapping[index] = span
    return mapping
