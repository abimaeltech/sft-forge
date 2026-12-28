# Contributing to sft-forge

## Setup

```bash
python -m pip install -e ".[dev]"
```

## Verification gate

Every change must keep the suite green on CPU:

```bash
pytest -q
ruff check .
ruff format --check .
sft-forge pack --data examples/sample.jsonl
sft-forge train --data examples/sample.jsonl --epochs 1 --output /tmp/sft-forge-demo
sft-forge eval --data examples/sample.jsonl --checkpoint /tmp/sft-forge-demo
```

## Design rules

- No stubs, fake metrics, or placeholder tests.
- Assistant-only loss: non-assistant tokens stay at `ignore_index = -100`.
- Packed sequences must use block-diagonal causal masks and per-document `position_ids`.
- Document A's last token must never supervise document B's first token.
- Report real numbers from an actual CPU run.
