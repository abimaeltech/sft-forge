from sft_forge.tokenizer import ByteTokenizer


def test_special_tokens_are_atomic(tokenizer: ByteTokenizer) -> None:
    ids = tokenizer.encode("<|im_start|>user\nHi<|im_end|>")
    assert ids[0] == tokenizer.special_to_id["<|im_start|>"]
    assert tokenizer.special_to_id["<|im_end|>"] in ids
    decoded = tokenizer.decode(ids)
    assert decoded == "<|im_start|>user\nHi<|im_end|>"


def test_utf8_roundtrip(tokenizer: ByteTokenizer) -> None:
    text = "café — 東京"
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_empty_encode(tokenizer: ByteTokenizer) -> None:
    assert tokenizer.encode("") == []
    assert tokenizer.decode([]) == ""


def test_vocab_covers_bytes(tokenizer: ByteTokenizer) -> None:
    assert tokenizer.vocab_size == len(tokenizer.special_tokens) + 256
    assert tokenizer.pad_id == 0
