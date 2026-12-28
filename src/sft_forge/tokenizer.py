"""Byte-level tokenizer with atomic chat special tokens."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

DEFAULT_SPECIAL_TOKENS: tuple[str, ...] = (
    "<pad>",
    "<unk>",
    "<bos>",
    "<eos>",
    "<|im_start|>",
    "<|im_end|>",
    "<|begin_of_text|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|eot_id|>",
    "[INST]",
    "[/INST]",
    "<<SYS>>",
    "<</SYS>>",
)


class ByteTokenizer:
    """UTF-8 byte tokenizer that keeps registered special tokens as single ids.

    Vocabulary layout:
      - ids ``[0, n_special)`` are special tokens
      - ids ``[n_special, n_special + 256)`` are raw bytes ``0..255``
    """

    def __init__(self, special_tokens: Sequence[str] | None = None) -> None:
        tokens = (
            list(special_tokens) if special_tokens is not None else list(DEFAULT_SPECIAL_TOKENS)
        )
        if len(tokens) != len(set(tokens)):
            raise ValueError("special tokens must be unique")
        if "<pad>" not in tokens:
            raise ValueError("special tokens must include <pad>")
        self.special_tokens = tuple(tokens)
        self.special_to_id = {token: idx for idx, token in enumerate(self.special_tokens)}
        self.id_to_special = {idx: token for token, idx in self.special_to_id.items()}
        self.byte_offset = len(self.special_tokens)
        self._specials_by_length = tuple(sorted(self.special_tokens, key=len, reverse=True))

    @property
    def vocab_size(self) -> int:
        return self.byte_offset + 256

    @property
    def pad_id(self) -> int:
        return self.special_to_id["<pad>"]

    @property
    def unk_id(self) -> int:
        return self.special_to_id.get("<unk>", self.pad_id)

    @property
    def bos_id(self) -> int:
        return self.special_to_id.get("<bos>", self.pad_id)

    @property
    def eos_id(self) -> int:
        return self.special_to_id.get("<eos>", self.pad_id)

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        ids: list[int] = []
        index = 0
        length = len(text)
        while index < length:
            matched = False
            for token in self._specials_by_length:
                if text.startswith(token, index):
                    ids.append(self.special_to_id[token])
                    index += len(token)
                    matched = True
                    break
            if matched:
                continue
            for byte in text[index].encode("utf-8"):
                ids.append(self.byte_offset + byte)
            index += 1
        return ids

    def decode(self, ids: Iterable[int], *, skip_special: bool = False) -> str:
        pieces: list[str] = []
        byte_buffer = bytearray()

        def flush_bytes() -> None:
            if byte_buffer:
                pieces.append(byte_buffer.decode("utf-8", errors="replace"))
                byte_buffer.clear()

        for token_id in ids:
            if token_id in self.id_to_special:
                flush_bytes()
                if not skip_special:
                    pieces.append(self.id_to_special[token_id])
                continue
            byte_value = token_id - self.byte_offset
            if 0 <= byte_value <= 255:
                byte_buffer.append(byte_value)
            else:
                flush_bytes()
                if not skip_special:
                    pieces.append("<unk>")
        flush_bytes()
        return "".join(pieces)

    def token_to_id(self, token: str) -> int:
        if token in self.special_to_id:
            return self.special_to_id[token]
        encoded = self.encode(token)
        if len(encoded) != 1:
            raise ValueError(f"{token!r} is not a single token")
        return encoded[0]
