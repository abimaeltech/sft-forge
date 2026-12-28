import pytest

from sft_forge.templates import (
    available_templates,
    encode_conversation,
    register_template,
    render_conversation,
)
from sft_forge.tokenizer import ByteTokenizer

CHATML_MESSAGES = [
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": "Hi"},
    {"role": "assistant", "content": "Hello!"},
]

MULTI_TURN = [
    {"role": "user", "content": "2+2?"},
    {"role": "assistant", "content": "4"},
    {"role": "user", "content": "times 3?"},
    {"role": "assistant", "content": "12"},
]


def test_chatml_render_includes_all_roles() -> None:
    text = render_conversation(CHATML_MESSAGES, template="chatml")
    assert text == (
        "<|im_start|>system\nYou are helpful.<|im_end|>\n"
        "<|im_start|>user\nHi<|im_end|>\n"
        "<|im_start|>assistant\nHello!<|im_end|>\n"
    )


def test_llama3_render_and_alias() -> None:
    text = render_conversation(CHATML_MESSAGES, template="llama")
    assert text.startswith("<|begin_of_text|>")
    assert "<|start_header_id|>system<|end_header_id|>\n\nYou are helpful.<|eot_id|>" in text
    assert "<|start_header_id|>assistant<|end_header_id|>\n\nHello!<|eot_id|>" in text
    assert render_conversation(CHATML_MESSAGES, template="llama3") == text


def test_llama2_render_multi_turn() -> None:
    text = render_conversation(MULTI_TURN, template="llama2")
    assert text.startswith("<bos>[INST] 2+2? [/INST] 4 <eos>")
    assert "<bos>[INST] times 3? [/INST] 12 <eos>" in text


def test_chatml_assistant_spans_are_exact(tokenizer: ByteTokenizer) -> None:
    encoded = encode_conversation(CHATML_MESSAGES, tokenizer, template="chatml")
    supervised = [span for span in encoded.spans if span.supervised]
    assert [span.text for span in supervised] == ["Hello!", "<|im_end|>"]
    reconstructed = tokenizer.decode(encoded.input_ids)
    assert reconstructed == encoded.text
    for span in supervised:
        piece = tokenizer.decode(encoded.input_ids[span.start : span.end])
        assert piece == span.text
    prompt_roles = {span.role for span in encoded.spans if not span.supervised}
    assert "system" in prompt_roles
    assert "user" in prompt_roles
    assert "assistant_prompt" in prompt_roles


def test_llama_multi_turn_assistant_boundaries(tokenizer: ByteTokenizer) -> None:
    encoded = encode_conversation(MULTI_TURN, tokenizer, template="llama3")
    supervised_text = [
        tokenizer.decode(encoded.input_ids[span.start : span.end])
        for span in encoded.spans
        if span.supervised
    ]
    assert supervised_text == ["4", "<|eot_id|>", "12", "<|eot_id|>"]
    for span in encoded.spans:
        if span.role in {"user", "bos"}:
            assert span.supervised is False


def test_registry_lists_builtin_templates() -> None:
    names = available_templates()
    assert "chatml" in names
    assert "llama" in names
    assert "llama2" in names
    assert "llama3" in names


def test_unknown_template_raises() -> None:
    with pytest.raises(KeyError, match="unknown template"):
        render_conversation(CHATML_MESSAGES, template="not-a-template")


def test_custom_template_registration(tokenizer: ByteTokenizer) -> None:
    def formatter(messages):
        segments = []
        for message in messages:
            supervised = message.role == "assistant"
            segments.append((f"{message.role}:{message.content}|", message.role, supervised))
        return segments

    register_template("toy", formatter, overwrite=True)
    encoded = encode_conversation(
        [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}],
        tokenizer,
        template="toy",
    )
    assert encoded.text == "user:Q|assistant:A|"
    assert any(span.supervised and span.text == "assistant:A|" for span in encoded.spans)


def test_invalid_role_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported role"):
        render_conversation([{"role": "tool", "content": "x"}])
