"""CPU-friendly causal Transformer that accepts packed attention masks."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from sft_forge.masking import IGNORE_INDEX
from sft_forge.packing import build_block_diagonal_causal_mask


@dataclass
class ModelConfig:
    vocab_size: int
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 128
    max_seq_len: int = 256
    dropout: float = 0.0
    pad_id: int = 0

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")

    def as_dict(self) -> dict[str, int | float]:
        return asdict(self)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model)
        self.out = nn.Linear(config.d_model, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        batch, seq, width = hidden.shape
        qkv = self.qkv(hidden)
        query, key, value = qkv.chunk(3, dim=-1)
        query = query.view(batch, seq, self.n_heads, self.head_dim).transpose(1, 2)
        key = key.view(batch, seq, self.n_heads, self.head_dim).transpose(1, 2)
        value = value.view(batch, seq, self.n_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(query, key.transpose(-2, -1)) * self.scale
        scores = scores + attention_mask
        weights = torch.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        context = torch.matmul(weights, value)
        context = context.transpose(1, 2).contiguous().view(batch, seq, width)
        return self.out(context)


class FeedForward(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff),
            nn.GELU(),
            nn.Linear(config.d_ff, config.d_model),
            nn.Dropout(config.dropout),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.net(hidden)


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.ff = FeedForward(config)

    def forward(self, hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = hidden + self.attn(self.ln1(hidden), attention_mask)
        hidden = hidden + self.ff(self.ln2(hidden))
        return hidden


class SFTTransformer(nn.Module):
    """Decoder-only Transformer for assistant-only SFT."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embed = nn.Embedding(
            config.vocab_size, config.d_model, padding_idx=config.pad_id
        )
        self.pos_embed = nn.Embedding(config.max_seq_len, config.d_model)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.n_layers))
        self.ln_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embed.weight
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()

    def _prepare_mask(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        document_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        if attention_mask is not None and attention_mask.ndim == 4:
            return attention_mask.to(dtype=self.token_embed.weight.dtype)
        if attention_mask is not None and attention_mask.ndim == 3:
            return attention_mask.unsqueeze(1).to(dtype=self.token_embed.weight.dtype)
        if document_ids is not None:
            return build_block_diagonal_causal_mask(
                document_ids, dtype=self.token_embed.weight.dtype
            )
        batch, seq = input_ids.shape
        device = input_ids.device
        if attention_mask is not None and attention_mask.ndim == 2:
            real = attention_mask.to(dtype=torch.bool)
            document_ids = torch.where(
                real,
                torch.zeros(batch, seq, dtype=torch.long, device=device),
                torch.full((batch, seq), -1, dtype=torch.long, device=device),
            )
            return build_block_diagonal_causal_mask(
                document_ids, dtype=self.token_embed.weight.dtype
            )
        document_ids = torch.zeros(batch, seq, dtype=torch.long, device=device)
        return build_block_diagonal_causal_mask(document_ids, dtype=self.token_embed.weight.dtype)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        document_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, seq]")
        _batch, seq = input_ids.shape
        if seq > self.config.max_seq_len:
            raise ValueError(
                f"sequence length {seq} exceeds model max_seq_len {self.config.max_seq_len}"
            )
        if position_ids is None:
            position_ids = (
                torch.arange(seq, device=input_ids.device).unsqueeze(0).expand_as(input_ids)
            )
        if position_ids.max().item() >= self.config.max_seq_len:
            raise ValueError("position_ids exceed model max_seq_len")
        hidden = self.token_embed(input_ids) + self.pos_embed(position_ids)
        hidden = self.drop(hidden)
        mask = self._prepare_mask(input_ids, attention_mask, document_ids)
        for block in self.blocks:
            hidden = block(hidden, mask)
        hidden = self.ln_f(hidden)
        logits = self.lm_head(hidden)
        output: dict[str, torch.Tensor] = {"logits": logits, "hidden_states": hidden}
        if labels is not None:
            output["loss"] = assistant_cross_entropy(logits, labels)
        return output


def assistant_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    """Mean token-level CE after the standard causal shift, ignoring ``ignore_index``."""
    if logits.shape[:2] != labels.shape:
        raise ValueError("logits and labels must share batch and sequence dimensions")
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    vocab = shift_logits.size(-1)
    flat_logits = shift_logits.view(-1, vocab)
    flat_labels = shift_labels.view(-1)
    valid = flat_labels != ignore_index
    if not torch.any(valid):
        return logits.sum() * 0.0
    return F.cross_entropy(flat_logits, flat_labels, ignore_index=ignore_index)


def token_nll(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = IGNORE_INDEX,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return summed NLL and supervised token count after the causal shift."""
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    vocab = shift_logits.size(-1)
    nll = F.cross_entropy(
        shift_logits.view(-1, vocab),
        shift_labels.view(-1),
        ignore_index=ignore_index,
        reduction="none",
    )
    valid = shift_labels.view(-1) != ignore_index
    token_count = valid.sum()
    total = nll[valid].sum() if torch.any(valid) else nll.new_zeros(())
    return total, token_count
