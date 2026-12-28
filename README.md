# sft-forge

CPU-friendly supervised fine-tuning toolkit for chat models. `sft-forge` renders ChatML and Llama conversations, masks loss to assistant tokens only, packs variable-length dialogues into fixed bins without attention leakage, trains a small causal Transformer on CPU, and reports per-domain perplexity.

Part of the [abimaeltech AI Training Suite](https://github.com/abimaeltech) (NEURON: pre-training and SFT).

## Architecture

```mermaid
flowchart LR
    A[JSONL conversations] --> B[Chat templates]
    B --> C[Assistant-only labels]
    C --> D[Leak-free packing]
    D --> E[Causal Transformer SFT]
    E --> F[Per-domain perplexity]
    B --> G[CLI: pack / train / eval]
    D --> G
    E --> G
    F --> G
```

1. **Templates** (`templates.py`) emit ChatML, Llama 3, and Llama 2 strings plus exact token spans for system, user, and assistant turns.
2. **Masking** (`masking.py`) writes `labels` aligned with `input_ids` and sets every non-assistant token to `ignore_index = -100`.
3. **Packing** (`packing.py`) uses first-fit decreasing bins, resets `position_ids` per document, and builds a block-diagonal causal attention mask.
4. **Model / trainer** (`model.py`, `trainer.py`) run a real PyTorch SFT loop on packed or unpacked CPU batches.
5. **Eval** (`eval.py`) computes token-weighted assistant-only cross-entropy and perplexity (`exp(loss)`) per domain.

Packed isolation invariants:

- Tokens in document A cannot attend to tokens in document B.
- `position_ids` restart at 0 for every packed conversation.
- The first label of every packed document is `-100`, so the last token of A never predicts the first token of B.

## Features

- ChatML and Llama-style templates with system, user, and multi-turn assistant messages
- Extensible template registry (`chatml`, `llama` / `llama3`, `llama2`)
- Assistant-only loss masking with total / supervised token counts and ratios
- Sequence packing with token utilization and packing efficiency
- Block-diagonal causal masks and a PyTorch test that perturbing document A leaves document B logits and gradients unchanged
- Boundary loss masking at packed document edges
- CPU SFT trainer with checkpoint save/load
- Per-domain perplexity report as JSON and a Markdown / terminal table
- Console script: `sft-forge pack|train|eval|inspect|templates`

## Installation

Requires Python 3.11+ and CPU PyTorch.

```bash
python -m pip install -e ".[dev]"
```

## CLI

Sample multi-domain data lives in `examples/sample.jsonl` (`code`, `math`, `reasoning`, `general`).

```bash
sft-forge templates
sft-forge inspect --data examples/sample.jsonl --index 0
sft-forge pack --data examples/sample.jsonl --max-seq-len 192 --show-masks
sft-forge train --data examples/sample.jsonl --max-seq-len 192 --epochs 3 --output runs/sft-forge
sft-forge eval --data examples/sample.jsonl --checkpoint runs/sft-forge --max-seq-len 192
```

Train without packing:

```bash
sft-forge train --data examples/sample.jsonl --no-pack --epochs 1 --output runs/unpacked
```

## Python API

```python
from sft_forge.data import load_examples
from sft_forge.eval import evaluate_perplexity
from sft_forge.packing import pack_examples
from sft_forge.tokenizer import ByteTokenizer
from sft_forge.trainer import TrainConfig, train_sft

tokenizer = ByteTokenizer()
examples = load_examples("examples/sample.jsonl", tokenizer, template="chatml")
packed = pack_examples(examples, max_seq_len=192, pad_id=tokenizer.pad_id)
print(packed.token_utilization, packed.num_packed)

model, result = train_sft(
    examples,
    tokenizer,
    TrainConfig(epochs=3, max_seq_len=192, pack=True),
    output_dir="runs/sft-forge",
)
report = evaluate_perplexity(model, examples, tokenizer, max_seq_len=192)
print(report.to_table())
print(report.to_json())
```

See also `examples/python_api.py`.

## CPU results

Measured in this repository on CPU with PyTorch 2.16.0+cpu, Python 3.12.3, ChatML, `max_seq_len=192`, 24 sample conversations.

### Verification gate

```text
pytest -q
........................................                                 [100%]

ruff check .
All checks passed!

ruff format --check .
24 files already formatted
```

40 behavioral tests cover templates, multi-turn assistant-only masking, packing efficiency, zero cross-document attention and gradient leakage, boundary loss masking, the CPU SFT loop, per-domain perplexity, edge cases, and CLI smoke.

### Packing

```text
examples: 24
packed sequences: 11
max_seq_len: 192
real tokens: 1976
token utilization: 0.9356
packing efficiency: 2.1818
truncated examples: 0
supervised tokens (unpacked): 376
supervised ratio (unpacked): 0.1903
supervised tokens (packed): 376
```

### SFT training (3 epochs, packed, CPU)

```text
step    1 epoch 1 loss 5.6160
step    2 epoch 1 loss 5.3452
step    3 epoch 1 loss 5.2969
epoch 1 mean loss 5.4194
step    4 epoch 2 loss 4.9004
step    5 epoch 2 loss 4.7494
step    6 epoch 2 loss 4.7087
epoch 2 mean loss 4.7862
step    7 epoch 3 loss 4.3348
step    8 epoch 3 loss 4.2326
step    9 epoch 3 loss 4.2690
epoch 3 mean loss 4.2788
final loss: 4.2690
```

### Per-domain perplexity after that run

Assistant-token counts are the shifted supervised targets used by eval.

```text
Domain       Examples   Tokens       Loss        PPL
----------------------------------------------------
code                6       85     4.0066    54.9620
general             6       74     3.9924    54.1838
math                6       19     4.3363    76.4266
reasoning           6      198     3.8904    48.9292
overall            24      376     3.9593    52.4190
```

| Domain | Examples | Assistant tokens | Loss | Perplexity |
| --- | ---: | ---: | ---: | ---: |
| code | 6 | 85 | 4.0066 | 54.9620 |
| general | 6 | 74 | 3.9924 | 54.1838 |
| math | 6 | 19 | 4.3363 | 76.4266 |
| reasoning | 6 | 198 | 3.8904 | 48.9292 |
| overall | 24 | 376 | 3.9593 | 52.4190 |

The tiny byte-level model is a correctness harness, not a production LM. Loss falling from 5.62 to 4.27 and finite per-domain perplexities show the training and eval path is real.

## Project structure

```text
sft-forge/
├── src/sft_forge/
│   ├── templates.py    # ChatML / Llama templates and span boundaries
│   ├── masking.py      # assistant-only labels and inspection helpers
│   ├── packing.py      # bin packing, reset positions, block-diagonal masks
│   ├── model.py        # causal Transformer with custom 4D masks
│   ├── trainer.py      # CPU SFT loop and checkpoints
│   ├── eval.py         # per-domain perplexity reports
│   ├── tokenizer.py    # byte tokenizer with atomic special tokens
│   ├── data.py         # JSONL loading
│   └── cli.py          # sft-forge console entrypoint
├── tests/              # behavioral unit and CLI tests
├── examples/           # sample.jsonl and Python API demo
├── docs/architecture.md
├── pyproject.toml
└── LICENSE
```

## License

MIT. See [LICENSE](LICENSE).
