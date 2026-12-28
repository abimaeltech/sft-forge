"""Chat templates with exact token/span boundaries for assistant turns."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from sft_forge.tokenizer import ByteTokenizer

VALID_ROLES = frozenset({"system", "user", "assistant"})


@dataclass(frozen=True)
class Message:
    role: str
    content: str

    def __post_init__(self) -> None:
        if self.role not in VALID_ROLES:
            allowed = sorted(VALID_ROLES)
            raise ValueError(f"unsupported role {self.role!r}; expected one of {allowed}")
        if not isinstance(self.content, str):
            raise TypeError("message content must be a string")


@dataclass(frozen=True)
class Span:
    """Half-open token span ``[start, end)`` produced by a template segment."""

    start: int
    end: int
    role: str
    supervised: bool
    text: str

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass
class EncodedConversation:
    input_ids: list[int]
    spans: list[Span]
    text: str
    template: str
    messages: list[Message] = field(default_factory=list)

    @property
    def assistant_spans(self) -> list[Span]:
        return [span for span in self.spans if span.supervised]

    def assistant_token_indices(self) -> list[int]:
        indices: list[int] = []
        for span in self.assistant_spans:
            indices.extend(range(span.start, span.end))
        return indices


def normalize_messages(messages: Sequence[Message | Mapping[str, Any]]) -> list[Message]:
    normalized: list[Message] = []
    for item in messages:
        if isinstance(item, Message):
            normalized.append(item)
            continue
        if not isinstance(item, Mapping):
            raise TypeError("each message must be a Message or mapping with role/content")
        if "role" not in item or "content" not in item:
            raise ValueError("each message mapping must contain 'role' and 'content'")
        normalized.append(Message(role=str(item["role"]), content=str(item["content"])))
    if not normalized:
        raise ValueError("conversation must contain at least one message")
    return normalized


Segment = tuple[str, str, bool]
TemplateFn = Callable[[Sequence[Message]], list[Segment]]


def _chatml_segments(messages: Sequence[Message]) -> list[Segment]:
    segments: list[Segment] = []
    for message in messages:
        header = f"<|im_start|>{message.role}\n"
        if message.role == "assistant":
            segments.append((header, "assistant_prompt", False))
            segments.append((message.content, "assistant", True))
            segments.append(("<|im_end|>", "assistant", True))
            segments.append(("\n", "assistant_suffix", False))
        else:
            segments.append((header, message.role, False))
            segments.append((message.content, message.role, False))
            segments.append(("<|im_end|>\n", message.role, False))
    return segments


def _llama3_segments(messages: Sequence[Message]) -> list[Segment]:
    segments: list[Segment] = [("<|begin_of_text|>", "bos", False)]
    for message in messages:
        header = f"<|start_header_id|>{message.role}<|end_header_id|>\n\n"
        if message.role == "assistant":
            segments.append((header, "assistant_prompt", False))
            segments.append((message.content, "assistant", True))
            segments.append(("<|eot_id|>", "assistant", True))
        else:
            segments.append((header, message.role, False))
            segments.append((message.content, message.role, False))
            segments.append(("<|eot_id|>", message.role, False))
    return segments


def _llama2_segments(messages: Sequence[Message]) -> list[Segment]:
    segments: list[Segment] = []
    system_text = ""
    pending_user: str | None = None
    started = False

    def open_turn(user_text: str, *, first: bool) -> None:
        prefix = "<bos>" if first else "<bos>"
        if first and system_text:
            body = f"{prefix}[INST] <<SYS>>\n{system_text}\n<</SYS>>\n\n{user_text} [/INST] "
        else:
            body = f"{prefix}[INST] {user_text} [/INST] "
        segments.append((body, "user", False))

    for message in messages:
        if message.role == "system":
            if started or pending_user is not None:
                raise ValueError("llama2 system message must appear before the first user turn")
            system_text = message.content
            continue
        if message.role == "user":
            if pending_user is not None:
                raise ValueError("llama2 template requires alternating user/assistant turns")
            pending_user = message.content
            continue
        if pending_user is None:
            raise ValueError("llama2 assistant turn must follow a user turn")
        open_turn(pending_user, first=not started)
        started = True
        pending_user = None
        segments.append((message.content, "assistant", True))
        segments.append((" ", "assistant", True))
        segments.append(("<eos>", "assistant", True))
    if pending_user is not None:
        open_turn(pending_user, first=not started)
    if not segments:
        raise ValueError("llama2 conversation produced no tokens")
    return segments


_REGISTRY: dict[str, TemplateFn] = {}
_ALIASES: dict[str, str] = {"llama": "llama3"}


def register_template(name: str, formatter: TemplateFn, *, overwrite: bool = False) -> None:
    key = name.strip().lower()
    if not key:
        raise ValueError("template name must be non-empty")
    if key in _REGISTRY and not overwrite:
        raise ValueError(f"template {key!r} is already registered")
    _REGISTRY[key] = formatter


def available_templates() -> list[str]:
    names = set(_REGISTRY) | set(_ALIASES)
    return sorted(names)


def resolve_template_name(name: str) -> str:
    key = name.strip().lower()
    key = _ALIASES.get(key, key)
    if key not in _REGISTRY:
        known = ", ".join(available_templates())
        raise KeyError(f"unknown template {name!r}; available: {known}")
    return key


def get_template(name: str) -> TemplateFn:
    return _REGISTRY[resolve_template_name(name)]


def render_conversation(
    messages: Sequence[Message | Mapping[str, Any]],
    template: str = "chatml",
) -> str:
    normalized = normalize_messages(messages)
    segments = get_template(template)(normalized)
    return "".join(text for text, _role, _supervised in segments)


def encode_conversation(
    messages: Sequence[Message | Mapping[str, Any]],
    tokenizer: ByteTokenizer,
    template: str = "chatml",
) -> EncodedConversation:
    normalized = normalize_messages(messages)
    resolved = resolve_template_name(template)
    segments = get_template(resolved)(normalized)
    input_ids: list[int] = []
    spans: list[Span] = []
    texts: list[str] = []
    for text, role, supervised in segments:
        if text == "":
            continue
        piece_ids = tokenizer.encode(text)
        start = len(input_ids)
        input_ids.extend(piece_ids)
        spans.append(
            Span(
                start=start,
                end=len(input_ids),
                role=role,
                supervised=supervised,
                text=text,
            )
        )
        texts.append(text)
    if not input_ids:
        raise ValueError("encoded conversation is empty")
    return EncodedConversation(
        input_ids=input_ids,
        spans=spans,
        text="".join(texts),
        template=resolved,
        messages=normalized,
    )


register_template("chatml", _chatml_segments)
register_template("llama3", _llama3_segments)
register_template("llama2", _llama2_segments)
