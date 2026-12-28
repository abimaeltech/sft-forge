from __future__ import annotations

from pathlib import Path

import pytest

from sft_forge.tokenizer import ByteTokenizer

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DATA = ROOT / "examples" / "sample.jsonl"


@pytest.fixture
def tokenizer() -> ByteTokenizer:
    return ByteTokenizer()


@pytest.fixture
def sample_path() -> Path:
    return SAMPLE_DATA
