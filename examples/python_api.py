"""Minimal Python API walkthrough for sft-forge."""

from pathlib import Path

from sft_forge.data import load_examples
from sft_forge.eval import evaluate_perplexity
from sft_forge.packing import pack_examples
from sft_forge.tokenizer import ByteTokenizer
from sft_forge.trainer import TrainConfig, train_sft

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples" / "sample.jsonl"


def main() -> None:
    tokenizer = ByteTokenizer()
    examples = load_examples(DATA, tokenizer, template="chatml")
    packed = pack_examples(examples, max_seq_len=192, pad_id=tokenizer.pad_id)
    print(
        f"packed {packed.num_examples} examples into {packed.num_packed} sequences "
        f"(utilization={packed.token_utilization:.3f})"
    )
    model, result = train_sft(
        examples,
        tokenizer,
        TrainConfig(epochs=1, max_seq_len=192, pack=True),
        output_dir=ROOT / "runs" / "python-api",
    )
    print(f"train final loss={result.final_loss:.4f}")
    report = evaluate_perplexity(model, examples, tokenizer, max_seq_len=192)
    print(report.to_table())


if __name__ == "__main__":
    main()
