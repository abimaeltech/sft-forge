from pathlib import Path

import torch

from sft_forge.data import load_examples
from sft_forge.masking import IGNORE_INDEX, build_labels
from sft_forge.packing import (
    PAD_DOCUMENT_ID,
    build_block_diagonal_causal_mask,
    first_fit_decreasing,
    pack_examples,
    packed_batch_tensors,
)
from sft_forge.templates import encode_conversation
from sft_forge.tokenizer import ByteTokenizer

SAMPLE_DATA = Path(__file__).resolve().parents[1] / "examples" / "sample.jsonl"


def _example(tokenizer: ByteTokenizer, example_id: str, user: str, assistant: str):
    from sft_forge.data import ConversationExample

    messages = [
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ]
    encoded = encode_conversation(messages, tokenizer, template="chatml")
    return ConversationExample(
        example_id=example_id,
        domain="general",
        messages=messages,
        encoded=encoded,
        labels=build_labels(encoded),
    )


def test_first_fit_decreasing_packs_short_sequences() -> None:
    bins = first_fit_decreasing([6, 5, 4, 3], max_seq_len=10)
    packed_count = len(bins)
    assert packed_count < 4
    for bin_indices in bins:
        assert sum([6, 5, 4, 3][i] for i in bin_indices) <= 10


def test_pack_reports_utilization_and_resets_positions(tokenizer: ByteTokenizer) -> None:
    examples = [
        _example(tokenizer, "a", "Hi", "Hello"),
        _example(tokenizer, "b", "Yo", "Hey"),
        _example(tokenizer, "c", "Ping", "Pong"),
    ]
    max_seq_len = 96
    report = pack_examples(examples, max_seq_len, pad_id=tokenizer.pad_id)
    assert report.num_examples == 3
    assert report.num_packed <= 3
    assert report.real_tokens == sum(len(example.input_ids) for example in examples)
    assert 0.0 < report.token_utilization <= 1.0
    assert report.packing_efficiency >= 1.0
    packed_docs = sum(len(sequence.example_ids) for sequence in report.sequences)
    assert packed_docs == 3
    for sequence in report.sequences:
        assert len(sequence.input_ids) == max_seq_len
        cursor = 0
        for length in sequence.lengths:
            assert sequence.position_ids[cursor : cursor + length] == list(range(length))
            cursor += length
        assert all(doc == PAD_DOCUMENT_ID for doc in sequence.document_ids[cursor:])
        assert all(label == IGNORE_INDEX for label in sequence.labels[cursor:])


def test_block_diagonal_mask_blocks_cross_document_attention() -> None:
    document_ids = torch.tensor([[0, 0, 0, 1, 1, -1]])
    mask = build_block_diagonal_causal_mask(document_ids)
    assert mask.shape == (1, 1, 6, 6)
    allowed = mask[0, 0] == 0
    # token 3 (doc 1) cannot attend to tokens 0..2 (doc 0)
    assert not bool(allowed[3, 0])
    assert not bool(allowed[4, 2])
    # causal within document 1
    assert bool(allowed[4, 3])
    assert not bool(allowed[3, 4])
    # causal within document 0
    assert bool(allowed[2, 0])
    assert not bool(allowed[0, 2])
    # pad query attends only to itself
    assert bool(allowed[5, 5])
    assert not bool(allowed[5, 0])


def test_boundary_labels_prevent_cross_document_loss(tokenizer: ByteTokenizer) -> None:
    examples = [
        _example(tokenizer, "a", "Hi", "Hello there"),
        _example(tokenizer, "b", "Yo", "Hey you"),
    ]
    max_seq_len = 128
    report = pack_examples(examples, max_seq_len, pad_id=tokenizer.pad_id, truncate=False)
    assert report.num_packed == 1
    sequence = report.sequences[0]
    first_b = sequence.lengths[0]
    assert sequence.document_ids[first_b] == 1
    assert sequence.labels[first_b] == IGNORE_INDEX
    # last token of document A remains eligible if it was an assistant token
    last_a = first_b - 1
    assert sequence.document_ids[last_a] == 0


def test_sample_dataset_packs_on_cpu(tokenizer: ByteTokenizer) -> None:
    examples = load_examples(SAMPLE_DATA, tokenizer, template="chatml")
    report = pack_examples(examples, max_seq_len=192, pad_id=tokenizer.pad_id)
    assert report.num_examples == 24
    assert report.num_packed < report.num_examples
    assert report.token_utilization > 0.5
    batch = packed_batch_tensors(report.sequences[:2])
    assert batch["attention_mask"].shape[-1] == 192
    assert batch["input_ids"].device.type == "cpu"
