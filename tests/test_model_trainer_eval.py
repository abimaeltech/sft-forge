import math
from pathlib import Path

import torch

from sft_forge.data import load_examples
from sft_forge.eval import evaluate_perplexity
from sft_forge.model import ModelConfig, SFTTransformer, assistant_cross_entropy, token_nll
from sft_forge.packing import unpacked_batch_tensors
from sft_forge.tokenizer import ByteTokenizer
from sft_forge.trainer import TrainConfig, load_checkpoint, train_sft

SAMPLE_DATA = Path(__file__).resolve().parents[1] / "examples" / "sample.jsonl"


def test_model_accepts_block_diagonal_mask_and_computes_finite_loss(
    tokenizer: ByteTokenizer,
) -> None:
    examples = load_examples(SAMPLE_DATA, tokenizer, template="chatml")[:2]
    batch = unpacked_batch_tensors(examples, max_seq_len=192, pad_id=tokenizer.pad_id)
    model = SFTTransformer(
        ModelConfig(vocab_size=tokenizer.vocab_size, max_seq_len=192, dropout=0.0)
    )
    output = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        position_ids=batch["position_ids"],
        labels=batch["labels"],
    )
    assert output["logits"].shape[:2] == batch["input_ids"].shape
    assert torch.isfinite(output["loss"])
    nll, tokens = token_nll(output["logits"], batch["labels"])
    assert int(tokens) > 0
    assert torch.isfinite(nll)


def test_loss_ignores_prompt_tokens(tokenizer: ByteTokenizer) -> None:
    examples = load_examples(SAMPLE_DATA, tokenizer, template="chatml")[:1]
    batch = unpacked_batch_tensors(examples, max_seq_len=192, pad_id=tokenizer.pad_id)
    model = SFTTransformer(
        ModelConfig(vocab_size=tokenizer.vocab_size, max_seq_len=192, dropout=0.0)
    )
    model.eval()
    with torch.no_grad():
        logits = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            position_ids=batch["position_ids"],
        )["logits"]
    full = assistant_cross_entropy(logits, batch["labels"])
    prompt_only = batch["labels"].clone()
    prompt_only[:] = -100
    ignored = assistant_cross_entropy(logits, prompt_only)
    assert float(ignored) == 0.0
    assert float(full) > 0.0


def test_cpu_sft_training_loop_packed_and_unpacked(
    tokenizer: ByteTokenizer, tmp_path: Path
) -> None:
    examples = load_examples(SAMPLE_DATA, tokenizer, template="chatml")
    packed_model, packed_result = train_sft(
        examples,
        tokenizer,
        TrainConfig(epochs=2, batch_size=4, max_seq_len=192, pack=True, seed=0, log_every=1),
        output_dir=tmp_path / "packed",
    )
    unpacked_model, unpacked_result = train_sft(
        examples,
        tokenizer,
        TrainConfig(epochs=1, batch_size=4, max_seq_len=192, pack=False, seed=1, log_every=0),
    )
    assert packed_result.steps > 0
    assert unpacked_result.steps > 0
    assert math.isfinite(packed_result.final_loss)
    assert math.isfinite(unpacked_result.final_loss)
    packed_losses = [row["loss"] for row in packed_result.history if "loss" in row]
    assert packed_losses[0] > packed_losses[-1]
    loaded, loaded_tok, payload = load_checkpoint(tmp_path / "packed")
    assert payload["template"] == "chatml"
    assert loaded_tok.vocab_size == tokenizer.vocab_size
    report = evaluate_perplexity(loaded, examples, loaded_tok, max_seq_len=192)
    assert report.overall.tokens > 0
    assert math.isfinite(report.overall.perplexity)
    # keep the trained modules referenced so the assertions above are about real models
    assert packed_model.config.vocab_size == unpacked_model.config.vocab_size


def test_per_domain_perplexity_is_token_weighted(tokenizer: ByteTokenizer) -> None:
    examples = load_examples(SAMPLE_DATA, tokenizer, template="chatml")
    model = SFTTransformer(
        ModelConfig(vocab_size=tokenizer.vocab_size, max_seq_len=192, dropout=0.0)
    )
    report = evaluate_perplexity(model, examples, tokenizer, max_seq_len=192, batch_size=3)
    domains = {item.domain for item in report.domains}
    assert domains == {"code", "math", "reasoning", "general"}
    weighted_nll = sum(item.loss * item.tokens for item in report.domains)
    total_tokens = sum(item.tokens for item in report.domains)
    assert total_tokens == report.overall.tokens
    assert abs((weighted_nll / total_tokens) - report.overall.loss) < 1e-5
    for item in report.domains:
        assert item.tokens > 0
        assert abs(item.perplexity - math.exp(item.loss)) < 1e-4
    markdown = report.to_markdown()
    table = report.to_table()
    payload = report.to_json()
    assert "Domain" in markdown
    assert "overall" in table
    assert '"perplexity"' in payload
