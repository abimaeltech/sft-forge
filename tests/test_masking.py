from sft_forge.masking import IGNORE_INDEX, build_labels, inspect_mask, mask_stats
from sft_forge.templates import encode_conversation
from sft_forge.tokenizer import ByteTokenizer


def test_single_turn_masks_non_assistant_tokens(tokenizer: ByteTokenizer) -> None:
    encoded = encode_conversation(
        [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Ping"},
            {"role": "assistant", "content": "Pong"},
        ],
        tokenizer,
        template="chatml",
    )
    labels = build_labels(encoded)
    assert len(labels) == len(encoded.input_ids)
    supervised_indices = encoded.assistant_token_indices()
    assert supervised_indices
    for index, label in enumerate(labels):
        if index in supervised_indices:
            assert label == encoded.input_ids[index]
        else:
            assert label == IGNORE_INDEX
    stats = mask_stats(labels)
    assert stats.supervised_tokens == len(supervised_indices)
    assert stats.total_tokens == len(labels)
    assert 0.0 < stats.supervised_ratio < 1.0


def test_multi_turn_supervises_every_assistant_turn(tokenizer: ByteTokenizer) -> None:
    encoded = encode_conversation(
        [
            {"role": "user", "content": "Name a prime."},
            {"role": "assistant", "content": "2"},
            {"role": "user", "content": "Another?"},
            {"role": "assistant", "content": "3"},
        ],
        tokenizer,
        template="llama3",
    )
    labels = build_labels(encoded)
    supervised_text = tokenizer.decode(
        [labels[i] for i in encoded.assistant_token_indices()],
        skip_special=False,
    )
    assert "2" in supervised_text
    assert "3" in supervised_text
    assert supervised_text.count("<|eot_id|>") == 2
    user_spans = [span for span in encoded.spans if span.role == "user"]
    for span in user_spans:
        assert all(labels[i] == IGNORE_INDEX for i in range(span.start, span.end))


def test_inspect_mask_marks_roles(tokenizer: ByteTokenizer) -> None:
    encoded = encode_conversation(
        [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Yo"},
        ],
        tokenizer,
        template="chatml",
    )
    labels = build_labels(encoded)
    rows = inspect_mask(encoded, labels, tokenizer.decode)
    assert len(rows) == len(labels)
    assert any(row["supervised"] and row["role"] == "assistant" for row in rows)
    assert any((not row["supervised"]) and row["role"] == "user" for row in rows)


def test_conversation_without_assistant_has_zero_supervised_tokens(
    tokenizer: ByteTokenizer,
) -> None:
    encoded = encode_conversation(
        [{"role": "user", "content": "Just a prompt"}],
        tokenizer,
        template="chatml",
    )
    labels = build_labels(encoded)
    stats = mask_stats(labels)
    assert stats.supervised_tokens == 0
    assert stats.supervised_ratio == 0.0
