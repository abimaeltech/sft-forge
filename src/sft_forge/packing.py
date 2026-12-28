"""Sequence packing with block-diagonal causal masks and reset position ids."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch

from sft_forge.data import ConversationExample
from sft_forge.masking import IGNORE_INDEX, mask_document_boundaries, mask_stats

PAD_DOCUMENT_ID = -1


@dataclass
class PackedSequence:
    input_ids: list[int]
    labels: list[int]
    position_ids: list[int]
    document_ids: list[int]
    example_ids: list[str]
    domains: list[str]
    lengths: list[int]

    @property
    def real_tokens(self) -> int:
        return sum(self.lengths)

    @property
    def max_seq_len(self) -> int:
        return len(self.input_ids)


@dataclass
class PackingReport:
    max_seq_len: int
    num_examples: int
    num_packed: int
    real_tokens: int
    packed_capacity: int
    unpacked_capacity: int
    token_utilization: float
    packing_efficiency: float
    truncated_examples: int
    sequences: list[PackedSequence] = field(default_factory=list)

    def as_dict(self) -> dict[str, float | int]:
        return {
            "max_seq_len": self.max_seq_len,
            "num_examples": self.num_examples,
            "num_packed": self.num_packed,
            "real_tokens": self.real_tokens,
            "packed_capacity": self.packed_capacity,
            "unpacked_capacity": self.unpacked_capacity,
            "token_utilization": self.token_utilization,
            "packing_efficiency": self.packing_efficiency,
            "truncated_examples": self.truncated_examples,
        }


def truncate_example(
    example: ConversationExample,
    max_seq_len: int,
) -> tuple[ConversationExample, bool]:
    if len(example.input_ids) <= max_seq_len:
        return example, False
    example.encoded.input_ids = example.encoded.input_ids[:max_seq_len]
    example.labels = example.labels[:max_seq_len]
    example.encoded.spans = [
        span
        if span.end <= max_seq_len
        else type(span)(
            start=span.start,
            end=max_seq_len,
            role=span.role,
            supervised=span.supervised,
            text=span.text,
        )
        for span in example.encoded.spans
        if span.start < max_seq_len
    ]
    return example, True


def first_fit_decreasing(lengths: Sequence[int], max_seq_len: int) -> list[list[int]]:
    """Return bins of example indices using first-fit decreasing."""
    if max_seq_len <= 0:
        raise ValueError("max_seq_len must be positive")
    order = sorted(range(len(lengths)), key=lambda idx: (-lengths[idx], idx))
    bins: list[list[int]] = []
    remaining: list[int] = []
    for idx in order:
        length = lengths[idx]
        if length > max_seq_len:
            raise ValueError(f"example length {length} exceeds max_seq_len {max_seq_len}")
        if length <= 0:
            raise ValueError("cannot pack an empty sequence")
        placed = False
        for bin_index, free in enumerate(remaining):
            if length <= free:
                bins[bin_index].append(idx)
                remaining[bin_index] -= length
                placed = True
                break
        if not placed:
            bins.append([idx])
            remaining.append(max_seq_len - length)
    return bins


def pack_examples(
    examples: Sequence[ConversationExample],
    max_seq_len: int,
    *,
    pad_id: int = 0,
    ignore_index: int = IGNORE_INDEX,
    truncate: bool = True,
) -> PackingReport:
    if not examples:
        raise ValueError("no examples to pack")
    prepared: list[ConversationExample] = []
    truncated = 0
    for example in examples:
        current = example
        if truncate:
            current, was_truncated = truncate_example(example, max_seq_len)
            truncated += int(was_truncated)
        elif len(example.input_ids) > max_seq_len:
            raise ValueError(
                f"example {example.example_id} has length {len(example.input_ids)} "
                f"> max_seq_len {max_seq_len}"
            )
        prepared.append(current)

    lengths = [len(example.input_ids) for example in prepared]
    bins = first_fit_decreasing(lengths, max_seq_len)
    sequences: list[PackedSequence] = []
    for bin_indices in bins:
        sequences.append(
            _assemble_bin(
                [prepared[idx] for idx in bin_indices],
                max_seq_len=max_seq_len,
                pad_id=pad_id,
                ignore_index=ignore_index,
            )
        )

    real_tokens = sum(lengths)
    packed_capacity = len(sequences) * max_seq_len
    unpacked_capacity = len(prepared) * max_seq_len
    utilization = real_tokens / packed_capacity if packed_capacity else 0.0
    efficiency = unpacked_capacity / packed_capacity if packed_capacity else 0.0
    return PackingReport(
        max_seq_len=max_seq_len,
        num_examples=len(prepared),
        num_packed=len(sequences),
        real_tokens=real_tokens,
        packed_capacity=packed_capacity,
        unpacked_capacity=unpacked_capacity,
        token_utilization=utilization,
        packing_efficiency=efficiency,
        truncated_examples=truncated,
        sequences=sequences,
    )


def _assemble_bin(
    examples: Sequence[ConversationExample],
    *,
    max_seq_len: int,
    pad_id: int,
    ignore_index: int,
) -> PackedSequence:
    input_ids: list[int] = []
    labels: list[int] = []
    position_ids: list[int] = []
    document_ids: list[int] = []
    example_ids: list[str] = []
    domains: list[str] = []
    lengths: list[int] = []
    for document_id, example in enumerate(examples):
        length = len(example.input_ids)
        input_ids.extend(example.input_ids)
        labels.extend(example.labels)
        position_ids.extend(range(length))
        document_ids.extend([document_id] * length)
        example_ids.append(example.example_id)
        domains.append(example.domain)
        lengths.append(length)
    pad_count = max_seq_len - len(input_ids)
    if pad_count < 0:
        raise ValueError("packed bin overflowed max_seq_len")
    input_ids.extend([pad_id] * pad_count)
    labels.extend([ignore_index] * pad_count)
    position_ids.extend([0] * pad_count)
    document_ids.extend([PAD_DOCUMENT_ID] * pad_count)
    labels = mask_document_boundaries(
        labels,
        document_ids,
        ignore_index=ignore_index,
        pad_document_id=PAD_DOCUMENT_ID,
    )
    return PackedSequence(
        input_ids=input_ids,
        labels=labels,
        position_ids=position_ids,
        document_ids=document_ids,
        example_ids=example_ids,
        domains=domains,
        lengths=lengths,
    )


def build_block_diagonal_causal_mask(
    document_ids: torch.Tensor,
    *,
    pad_document_id: int = PAD_DOCUMENT_ID,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return an additive attention mask of shape ``[batch, 1, seq, seq]``.

    A query at position i may attend to key j only when both tokens belong to
    the same real document and ``j <= i``. Pad queries attend only to themselves
    so softmax stays finite.
    """
    if document_ids.ndim == 1:
        document_ids = document_ids.unsqueeze(0)
    if document_ids.ndim != 2:
        raise ValueError("document_ids must have shape [batch, seq] or [seq]")
    batch, seq = document_ids.shape
    device = document_ids.device
    same_doc = document_ids.unsqueeze(2) == document_ids.unsqueeze(1)
    real = document_ids != pad_document_id
    real_pair = real.unsqueeze(2) & real.unsqueeze(1)
    causal = torch.tril(torch.ones(seq, seq, dtype=torch.bool, device=device))
    allowed = same_doc & real_pair & causal.unsqueeze(0)
    pad_query = ~real
    eye = torch.eye(seq, dtype=torch.bool, device=device).unsqueeze(0)
    allowed = allowed | (pad_query.unsqueeze(2) & eye)
    mask = torch.zeros(batch, seq, seq, dtype=dtype, device=device)
    mask = mask.masked_fill(~allowed, torch.finfo(dtype).min)
    return mask.unsqueeze(1)


def packed_batch_tensors(
    sequences: Sequence[PackedSequence],
    *,
    device: torch.device | str | None = None,
) -> dict[str, torch.Tensor]:
    if not sequences:
        raise ValueError("no packed sequences to collate")
    input_ids = torch.tensor([seq.input_ids for seq in sequences], dtype=torch.long, device=device)
    labels = torch.tensor([seq.labels for seq in sequences], dtype=torch.long, device=device)
    position_ids = torch.tensor(
        [seq.position_ids for seq in sequences], dtype=torch.long, device=device
    )
    document_ids = torch.tensor(
        [seq.document_ids for seq in sequences], dtype=torch.long, device=device
    )
    attention_mask = build_block_diagonal_causal_mask(document_ids)
    return {
        "input_ids": input_ids,
        "labels": labels,
        "position_ids": position_ids,
        "document_ids": document_ids,
        "attention_mask": attention_mask,
    }


def unpacked_batch_tensors(
    examples: Sequence[ConversationExample],
    *,
    max_seq_len: int,
    pad_id: int = 0,
    ignore_index: int = IGNORE_INDEX,
    device: torch.device | str | None = None,
) -> dict[str, torch.Tensor]:
    if not examples:
        raise ValueError("no examples to collate")
    batch_ids: list[list[int]] = []
    batch_labels: list[list[int]] = []
    batch_positions: list[list[int]] = []
    batch_docs: list[list[int]] = []
    for example in examples:
        ids = list(example.input_ids[:max_seq_len])
        labels = list(example.labels[:max_seq_len])
        length = len(ids)
        pad = max_seq_len - length
        document_ids = [0] * length + [PAD_DOCUMENT_ID] * pad
        labels = labels + [ignore_index] * pad
        labels = mask_document_boundaries(labels, document_ids, ignore_index=ignore_index)
        batch_ids.append(ids + [pad_id] * pad)
        batch_labels.append(labels)
        batch_positions.append(list(range(length)) + [0] * pad)
        batch_docs.append(document_ids)
    input_ids = torch.tensor(batch_ids, dtype=torch.long, device=device)
    labels_t = torch.tensor(batch_labels, dtype=torch.long, device=device)
    position_ids = torch.tensor(batch_positions, dtype=torch.long, device=device)
    document_ids_t = torch.tensor(batch_docs, dtype=torch.long, device=device)
    attention_mask = build_block_diagonal_causal_mask(document_ids_t)
    return {
        "input_ids": input_ids,
        "labels": labels_t,
        "position_ids": position_ids,
        "document_ids": document_ids_t,
        "attention_mask": attention_mask,
    }


def packing_mask_summary(report: PackingReport) -> dict[str, float | int]:
    total = 0
    supervised = 0
    for sequence in report.sequences:
        stats = mask_stats(sequence.labels)
        total += stats.total_tokens
        supervised += stats.supervised_tokens
    return {
        "packed_tokens": total,
        "supervised_tokens": supervised,
        "supervised_ratio": (supervised / total) if total else 0.0,
    }
