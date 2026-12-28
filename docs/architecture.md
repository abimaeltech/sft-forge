# Architecture

`sft-forge` is a small, CPU-runnable supervised fine-tuning stack. Each stage is a real module with inspectable tensors.

```
JSONL conversations
        │
        ▼
  Chat templates  ──► token ids + role spans
        │
        ▼
  Assistant-only masking  ──► labels with -100 on prompt tokens
        │
        ▼
  Sequence packing  ──► fixed bins, reset position_ids, block-diagonal causal mask
        │
        ▼
  Causal Transformer  ──► SFT loss on assistant tokens only
        │
        ▼
  Per-domain eval  ──► token-weighted CE, perplexity, JSON + table
```

## Isolation invariants

1. Tokens in packed document A cannot attend to tokens in document B.
2. `position_ids` restart at 0 for every packed document.
3. The first label of every packed document is `-100`, so the last token of A never predicts the first token of B.
4. Cross-entropy is reduced only over assistant response tokens (content plus the end-of-turn marker).
