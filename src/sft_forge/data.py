"""JSONL conversation loading and encoding."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sft_forge.masking import IGNORE_INDEX, build_labels, mask_stats
from sft_forge.templates import EncodedConversation, encode_conversation, normalize_messages
from sft_forge.tokenizer import ByteTokenizer


@dataclass
class ConversationExample:
    example_id: str
    domain: str
    messages: list[dict[str, str]]
    encoded: EncodedConversation
    labels: list[int]

    @property
    def input_ids(self) -> list[int]:
        return self.encoded.input_ids


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"dataset not found: {file_path}")
    records: list[dict[str, Any]] = []
    with file_path.open(encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{file_path}:{line_number}: invalid JSON ({exc})") from exc
            if not isinstance(payload, dict):
                raise ValueError(f"{file_path}:{line_number}: each JSONL row must be an object")
            records.append(payload)
    if not records:
        raise ValueError(f"{file_path} contains no records")
    return records


def parse_record(
    record: Mapping[str, Any], *, default_id: str
) -> tuple[str, str, list[dict[str, str]]]:
    if "messages" not in record:
        raise ValueError("record is missing 'messages'")
    messages = normalize_messages(record["messages"])
    example_id = str(record.get("id", default_id))
    domain = str(record.get("domain", "general"))
    serialized = [{"role": message.role, "content": message.content} for message in messages]
    return example_id, domain, serialized


def encode_records(
    records: Iterable[Mapping[str, Any]],
    tokenizer: ByteTokenizer,
    *,
    template: str = "chatml",
    max_seq_len: int | None = None,
) -> list[ConversationExample]:
    examples: list[ConversationExample] = []
    for index, record in enumerate(records):
        example_id, domain, messages = parse_record(record, default_id=f"ex-{index:04d}")
        encoded = encode_conversation(messages, tokenizer, template=template)
        labels = build_labels(encoded)
        if max_seq_len is not None and len(encoded.input_ids) > max_seq_len:
            encoded.input_ids = encoded.input_ids[:max_seq_len]
            labels = labels[:max_seq_len]
            encoded.spans = [
                span
                if span.end <= max_seq_len
                else type(span)(
                    start=span.start,
                    end=max_seq_len,
                    role=span.role,
                    supervised=span.supervised,
                    text=span.text,
                )
                for span in encoded.spans
                if span.start < max_seq_len
            ]
        examples.append(
            ConversationExample(
                example_id=example_id,
                domain=domain,
                messages=messages,
                encoded=encoded,
                labels=labels,
            )
        )
    return examples


def load_examples(
    path: str | Path,
    tokenizer: ByteTokenizer,
    *,
    template: str = "chatml",
    max_seq_len: int | None = None,
) -> list[ConversationExample]:
    return encode_records(
        load_jsonl(path),
        tokenizer,
        template=template,
        max_seq_len=max_seq_len,
    )


def dataset_mask_summary(examples: Iterable[ConversationExample]) -> dict[str, float | int]:
    total = 0
    supervised = 0
    count = 0
    domains: dict[str, int] = {}
    for example in examples:
        stats = mask_stats(example.labels, ignore_index=IGNORE_INDEX)
        total += stats.total_tokens
        supervised += stats.supervised_tokens
        count += 1
        domains[example.domain] = domains.get(example.domain, 0) + 1
    return {
        "examples": count,
        "total_tokens": total,
        "supervised_tokens": supervised,
        "ignored_tokens": total - supervised,
        "supervised_ratio": (supervised / total) if total else 0.0,
        "domains": domains,
    }


def iter_domains(examples: Iterable[ConversationExample]) -> Iterator[str]:
    seen: set[str] = set()
    for example in examples:
        if example.domain not in seen:
            seen.add(example.domain)
            yield example.domain
