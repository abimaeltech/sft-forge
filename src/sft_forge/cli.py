"""Command-line interface for packing, SFT training, and domain eval."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sft_forge.data import dataset_mask_summary, load_examples
from sft_forge.eval import evaluate_perplexity, write_report
from sft_forge.masking import inspect_mask, mask_stats
from sft_forge.packing import pack_examples, packing_mask_summary
from sft_forge.templates import available_templates, encode_conversation, render_conversation
from sft_forge.tokenizer import ByteTokenizer
from sft_forge.trainer import TrainConfig, load_checkpoint, train_sft


def _default_data() -> str:
    candidate = Path("examples/sample.jsonl")
    return str(candidate)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sft-forge",
        description="CPU-friendly supervised fine-tuning with leak-free packing.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    pack = sub.add_parser("pack", help="Pack conversations and report token utilization")
    _add_data_args(pack)
    pack.add_argument("--max-seq-len", type=int, default=192)
    pack.add_argument("--show-masks", action="store_true")

    train = sub.add_parser("train", help="Run a real CPU SFT loop")
    _add_data_args(train)
    train.add_argument("--max-seq-len", type=int, default=192)
    train.add_argument("--epochs", type=int, default=3)
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--lr", type=float, default=3e-3)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--no-pack", action="store_true", help="Train on unpacked padded batches")
    train.add_argument("--output", type=str, default="runs/sft-forge")

    evaluate = sub.add_parser("eval", help="Per-domain assistant-only perplexity report")
    _add_data_args(evaluate)
    evaluate.add_argument("--checkpoint", type=str, required=True)
    evaluate.add_argument("--max-seq-len", type=int, default=192)
    evaluate.add_argument("--batch-size", type=int, default=4)
    evaluate.add_argument("--output", type=str, default=None)
    evaluate.add_argument("--json", action="store_true", help="Print JSON instead of a table")

    inspect = sub.add_parser("inspect", help="Show template rendering and assistant-only masks")
    inspect.add_argument("--data", type=str, default=_default_data())
    inspect.add_argument("--template", type=str, default="chatml")
    inspect.add_argument("--index", type=int, default=0)

    templates = sub.add_parser("templates", help="List registered chat templates")
    templates.set_defaults(command="templates")
    return parser


def _add_data_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data", type=str, default=_default_data())
    parser.add_argument("--template", type=str, default="chatml", choices=available_templates())


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "pack":
            return cmd_pack(args)
        if args.command == "train":
            return cmd_train(args)
        if args.command == "eval":
            return cmd_eval(args)
        if args.command == "inspect":
            return cmd_inspect(args)
        if args.command == "templates":
            return cmd_templates()
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"error: {exc}", file=sys.stderr)
        return 1
    parser.error(f"unknown command {args.command}")
    return 2


def cmd_templates() -> int:
    for name in available_templates():
        print(name)
    return 0


def cmd_pack(args: argparse.Namespace) -> int:
    tokenizer = ByteTokenizer()
    examples = load_examples(args.data, tokenizer, template=args.template)
    report = pack_examples(examples, args.max_seq_len, pad_id=tokenizer.pad_id)
    summary = dataset_mask_summary(examples)
    packed_summary = packing_mask_summary(report)
    print(f"template: {args.template}")
    print(f"examples: {report.num_examples}")
    print(f"packed sequences: {report.num_packed}")
    print(f"max_seq_len: {report.max_seq_len}")
    print(f"real tokens: {report.real_tokens}")
    print(f"token utilization: {report.token_utilization:.4f}")
    print(f"packing efficiency: {report.packing_efficiency:.4f}")
    print(f"truncated examples: {report.truncated_examples}")
    print(f"supervised tokens (unpacked): {summary['supervised_tokens']}")
    print(f"supervised ratio (unpacked): {summary['supervised_ratio']:.4f}")
    print(f"supervised tokens (packed): {packed_summary['supervised_tokens']}")
    if args.show_masks:
        for index, sequence in enumerate(report.sequences):
            stats = mask_stats(sequence.labels)
            print(
                f"  bin {index}: docs={sequence.example_ids} "
                f"supervised={stats.supervised_tokens}/{stats.total_tokens}"
            )
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    tokenizer = ByteTokenizer()
    examples = load_examples(args.data, tokenizer, template=args.template)
    config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_seq_len=args.max_seq_len,
        pack=not args.no_pack,
        seed=args.seed,
        device="cpu",
    )
    print(
        f"training on CPU: examples={len(examples)} pack={config.pack} "
        f"epochs={config.epochs} max_seq_len={config.max_seq_len}"
    )
    _model, result = train_sft(
        examples,
        tokenizer,
        config,
        output_dir=args.output,
        template=args.template,
    )
    for row in result.history:
        if "loss" in row:
            print(f"step {row['step']:>4} epoch {row['epoch']} loss {row['loss']:.4f}")
        elif "epoch_loss" in row:
            print(f"epoch {row['epoch']} mean loss {row['epoch_loss']:.4f}")
    print(f"final loss: {result.final_loss:.4f}")
    print(f"checkpoint: {result.checkpoint_dir}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    model, tokenizer, payload = load_checkpoint(args.checkpoint, device="cpu")
    template = args.template or payload.get("template", "chatml")
    examples = load_examples(args.data, tokenizer, template=template)
    report = evaluate_perplexity(
        model,
        examples,
        tokenizer,
        max_seq_len=args.max_seq_len,
        batch_size=args.batch_size,
        device="cpu",
        template=template,
    )
    if args.json:
        print(report.to_json())
    else:
        print(report.to_table())
        print()
        print(report.to_markdown())
    if args.output:
        json_path, md_path = write_report(report, args.output)
        print(f"wrote {json_path}")
        print(f"wrote {md_path}")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    tokenizer = ByteTokenizer()
    examples = load_examples(args.data, tokenizer, template=args.template)
    if args.index < 0 or args.index >= len(examples):
        raise IndexError(f"index {args.index} out of range for {len(examples)} examples")
    example = examples[args.index]
    rendered = render_conversation(example.messages, template=args.template)
    encoded = encode_conversation(example.messages, tokenizer, template=args.template)
    stats = mask_stats(example.labels)
    print(f"id: {example.example_id}")
    print(f"domain: {example.domain}")
    print(f"template: {args.template}")
    print("rendered:")
    print(rendered)
    print(
        f"tokens={stats.total_tokens} supervised={stats.supervised_tokens} "
        f"ratio={stats.supervised_ratio:.4f}"
    )
    rows = inspect_mask(encoded, example.labels, tokenizer.decode)
    preview = rows[:24]
    print(json.dumps(preview, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
