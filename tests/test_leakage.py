import torch

from sft_forge.data import ConversationExample
from sft_forge.masking import IGNORE_INDEX, build_labels
from sft_forge.model import ModelConfig, SFTTransformer, assistant_cross_entropy
from sft_forge.packing import pack_examples, packed_batch_tensors
from sft_forge.templates import encode_conversation
from sft_forge.tokenizer import ByteTokenizer


def _conversation(tokenizer: ByteTokenizer, example_id: str, user: str, assistant: str):
    messages = [
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ]
    encoded = encode_conversation(messages, tokenizer, template="chatml")
    return ConversationExample(
        example_id=example_id,
        domain="general",
        messages=messages,
        encoded=encoded,
        labels=build_labels(encoded),
    )


def _tiny_model(tokenizer: ByteTokenizer, max_seq_len: int = 128) -> SFTTransformer:
    torch.manual_seed(0)
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=32,
        n_heads=4,
        n_layers=2,
        d_ff=64,
        max_seq_len=max_seq_len,
        dropout=0.0,
        pad_id=tokenizer.pad_id,
    )
    model = SFTTransformer(config)
    model.eval()
    return model


def _perturb_document_a(
    input_ids: torch.Tensor, document_ids: torch.Tensor, vocab: int
) -> torch.Tensor:
    perturbed = input_ids.clone()
    mask = document_ids == 0
    changed = perturbed[mask]
    replacement = torch.where(
        changed == 5, torch.full_like(changed, 6), torch.full_like(changed, 5)
    )
    replacement = replacement.clamp(min=1, max=vocab - 1)
    perturbed[mask] = replacement
    return perturbed


def test_perturbing_document_a_does_not_change_document_b_logits_or_gradients(
    tokenizer: ByteTokenizer,
) -> None:
    examples = [
        _conversation(tokenizer, "doc-a", "Alpha question", "Alpha answer"),
        _conversation(tokenizer, "doc-b", "Beta question", "Beta answer"),
    ]
    report = pack_examples(examples, max_seq_len=128, pad_id=tokenizer.pad_id, truncate=False)
    assert report.num_packed == 1
    batch = packed_batch_tensors(report.sequences)
    model = _tiny_model(tokenizer)

    def run(input_ids: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
        model.zero_grad(set_to_none=True)
        output = model(
            input_ids=input_ids,
            attention_mask=batch["attention_mask"],
            position_ids=batch["position_ids"],
            document_ids=batch["document_ids"],
        )
        labels_b = batch["labels"].clone()
        labels_b[batch["document_ids"] != 1] = IGNORE_INDEX
        loss = assistant_cross_entropy(output["logits"], labels_b)
        loss.backward()
        grads = {
            name: param.grad.detach().clone()
            for name, param in model.named_parameters()
            if param.grad is not None
        }
        return output["logits"].detach().clone(), grads, loss.detach().clone()

    logits, grads, loss = run(batch["input_ids"])
    perturbed_ids = _perturb_document_a(
        batch["input_ids"], batch["document_ids"], tokenizer.vocab_size
    )
    assert not torch.equal(perturbed_ids, batch["input_ids"])
    logits_after, grads_after, loss_after = run(perturbed_ids)

    doc_b = batch["document_ids"][0] == 1
    assert torch.equal(logits[0, doc_b], logits_after[0, doc_b])
    assert torch.equal(loss, loss_after)
    assert grads.keys() == grads_after.keys()
    for name in grads:
        assert torch.equal(grads[name], grads_after[name]), f"gradient leak in {name}"


def test_causal_mask_without_document_isolation_does_leak(tokenizer: ByteTokenizer) -> None:
    examples = [
        _conversation(tokenizer, "doc-a", "Alpha question", "Alpha answer"),
        _conversation(tokenizer, "doc-b", "Beta question", "Beta answer"),
    ]
    report = pack_examples(examples, max_seq_len=128, pad_id=tokenizer.pad_id, truncate=False)
    batch = packed_batch_tensors(report.sequences)
    model = _tiny_model(tokenizer)
    seq = batch["input_ids"].size(1)
    leaky = torch.zeros(1, 1, seq, seq)
    leaky = leaky.masked_fill(
        ~torch.tril(torch.ones(seq, seq, dtype=torch.bool)).unsqueeze(0).unsqueeze(0),
        torch.finfo(torch.float32).min,
    )
    with torch.no_grad():
        base = model(
            input_ids=batch["input_ids"],
            attention_mask=leaky,
            position_ids=batch["position_ids"],
        )["logits"]
        perturbed = model(
            input_ids=_perturb_document_a(
                batch["input_ids"], batch["document_ids"], tokenizer.vocab_size
            ),
            attention_mask=leaky,
            position_ids=batch["position_ids"],
        )["logits"]
    doc_b = batch["document_ids"][0] == 1
    assert not torch.equal(base[0, doc_b], perturbed[0, doc_b])


def test_document_b_logits_are_invariant_to_document_a_length(tokenizer: ByteTokenizer) -> None:
    short_a = _conversation(tokenizer, "short-a", "Hi", "Yo")
    long_a = _conversation(tokenizer, "long-a", "Hi there friend", "Yo, hello back")
    doc_b = _conversation(tokenizer, "doc-b", "Beta question", "Beta answer")
    model = _tiny_model(tokenizer, max_seq_len=160)

    def packed_b_logits(example_a: ConversationExample) -> torch.Tensor:
        report = pack_examples(
            [example_a, doc_b], max_seq_len=160, pad_id=tokenizer.pad_id, truncate=False
        )
        assert report.num_packed == 1
        sequence = report.sequences[0]
        batch = packed_batch_tensors(report.sequences)
        with torch.no_grad():
            logits = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                position_ids=batch["position_ids"],
                document_ids=batch["document_ids"],
            )["logits"]
        b_index = sequence.example_ids.index("doc-b")
        start = sum(sequence.lengths[:b_index])
        end = start + sequence.lengths[b_index]
        return logits[0, start:end]

    short_logits = packed_b_logits(short_a)
    long_logits = packed_b_logits(long_a)
    assert short_logits.shape == long_logits.shape
    assert torch.equal(short_logits, long_logits)
