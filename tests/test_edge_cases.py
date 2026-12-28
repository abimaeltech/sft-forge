from pathlib import Path

import pytest
import torch

from sft_forge.data import load_jsonl
from sft_forge.masking import mask_document_boundaries
from sft_forge.model import ModelConfig, SFTTransformer
from sft_forge.packing import first_fit_decreasing, pack_examples
from sft_forge.templates import encode_conversation, render_conversation
from sft_forge.tokenizer import ByteTokenizer

SAMPLE_DATA = Path(__file__).resolve().parents[1] / "examples" / "sample.jsonl"


def test_empty_jsonl_rejected(tmp_path) -> None:
    path = tmp_path / "empty.jsonl"
    path.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no records"):
        load_jsonl(path)


def test_empty_conversation_rejected() -> None:
    with pytest.raises(ValueError, match="at least one message"):
        render_conversation([])


def test_pack_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="no examples"):
        pack_examples([], max_seq_len=16)


def test_overlong_sequence_truncates(tokenizer: ByteTokenizer) -> None:
    from sft_forge.data import ConversationExample
    from sft_forge.masking import build_labels

    messages = [{"role": "user", "content": "x" * 80}, {"role": "assistant", "content": "y" * 80}]
    encoded = encode_conversation(messages, tokenizer, template="chatml")
    example = ConversationExample("long", "general", messages, encoded, build_labels(encoded))
    assert len(example.input_ids) > 32
    report = pack_examples([example], max_seq_len=32, pad_id=tokenizer.pad_id, truncate=True)
    assert report.truncated_examples == 1
    assert len(report.sequences[0].input_ids) == 32


def test_boundary_mask_on_pad_and_document_starts() -> None:
    labels = [11, 12, 13, 21, 22, 0]
    document_ids = [0, 0, 0, 1, 1, -1]
    masked = mask_document_boundaries(labels, document_ids)
    assert masked[0] == -100
    assert masked[1] == 12
    assert masked[3] == -100
    assert masked[4] == 22
    assert masked[5] == -100


def test_model_rejects_sequence_longer_than_context(tokenizer: ByteTokenizer) -> None:
    model = SFTTransformer(ModelConfig(vocab_size=tokenizer.vocab_size, max_seq_len=8))
    input_ids = torch.ones(1, 9, dtype=torch.long)
    with pytest.raises(ValueError, match="exceeds model max_seq_len"):
        model(input_ids)


def test_sample_file_has_four_domains() -> None:
    records = load_jsonl(SAMPLE_DATA)
    domains = {record["domain"] for record in records}
    assert domains == {"code", "math", "reasoning", "general"}
    assert any(
        sum(1 for message in record["messages"] if message["role"] == "assistant") >= 2
        for record in records
    )


def test_first_fit_rejects_oversize_item() -> None:
    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        first_fit_decreasing([12], max_seq_len=8)
