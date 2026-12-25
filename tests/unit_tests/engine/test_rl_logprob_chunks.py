"""CPU checks for per-call packed RL log-probability chunking."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from torchturbo.adapters.rl import packed
from torchturbo.engine import TorchTurboEngine
from torchturbo.engine.rl_debug import ChunkedLogprobs


class SmallLogits(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.table = nn.Parameter(torch.arange(49, dtype=torch.float32).reshape(7, 7) / 32)

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        return SimpleNamespace(logits=self.table[input_ids])


def make_engine(sp_size: int) -> TorchTurboEngine:
    engine = object.__new__(TorchTurboEngine)
    engine.model = SmallLogits()
    engine.get_dp_info = lambda: {"dp_size": 1}
    # Exercise SP-local processing without a process group or collectives.
    engine.get_sp_info = lambda: {"sp_size": sp_size, "sp_group": None}
    return engine


def micro_batch(sp_size: int, length: int = 2051) -> dict:
    ids = torch.arange(length) % 7
    orig = {"input_ids": ids, "cu_seqlens": torch.tensor([0, 3, length])}
    padded = {"input_ids": nn.functional.pad(ids, (0, 1)).unsqueeze(0)}
    if sp_size > 1:
        padded["_input_ids_rolled"] = nn.functional.pad(ids.roll(-1), (0, 1))
        padded["_sp_pad_size"] = 1
    else:
        padded["_pad_length"] = 1
    return {"orig_mb": orig, "padded_mb": padded}


@pytest.mark.parametrize("sp_size", [1, 2])
def test_chunk_slices_outputs_and_gradients_are_per_call(monkeypatch, sp_size):
    engine = make_engine(sp_size)
    weight = engine.model.table
    initial = weight.detach().clone()
    events = []
    original = packed._gather_logprobs_entropy

    def record(logits, labels, temperature):
        events.append(("slice", len(logits)))
        return original(logits, labels, temperature)

    monkeypatch.setattr(packed, "_gather_logprobs_entropy", record)
    # Non-SP drops the padding and both sequence tails before gather.
    # SP processes every local row, including padding, before the shift.
    rows = 2049 if sp_size == 1 else 2052
    reference = None
    for size in (None, 512, 1024, 2048, None):
        engine.model.zero_grad(set_to_none=True)
        events.clear()
        outputs = []

        def loss_fn(*, logprobs, entropy, mb_input):
            outputs.extend((logprobs.detach(), entropy.detach()))
            return -logprobs.mean() + 0.02 * entropy.mean()

        processor = None
        if size is not None:
            processor = ChunkedLogprobs(
                engine, chunk_size=size, temperature=0.7, rows_hook=lambda n: events.append(("rows", n))
            )
        engine.forward_backward_batch(
            [micro_batch(sp_size)],
            process_fn=processor,
            loss_fn=loss_fn,
            loss_weight_fn=lambda mb: torch.tensor(float(mb["input_ids"].numel())),
            temperature=0.7,
        )

        chunk = size or 1024
        expected = [] if size is None else [("rows", rows)]
        expected.extend([("slice", chunk)] * (2048 // chunk))
        expected.append(("slice", rows - 2048))
        assert events == expected
        assert engine.model.table is weight
        torch.testing.assert_close(weight, initial, atol=0, rtol=0)
        assert weight.grad.abs().sum() > 0
        outputs.append(weight.grad.detach().clone())
        if reference is None:
            reference = outputs
        for actual, baseline in zip(outputs, reference, strict=True):
            torch.testing.assert_close(actual, baseline)


def test_rows_hook_alone_reports_every_gather_with_default_chunk(monkeypatch):
    engine = make_engine(1)
    rows = []
    slices = []
    original = packed._gather_logprobs_entropy

    def record(logits, labels, temperature):
        slices.append(len(logits))
        return original(logits, labels, temperature)

    monkeypatch.setattr(packed, "_gather_logprobs_entropy", record)
    engine.forward_backward_batch(
        [micro_batch(1), micro_batch(1, 11)],
        process_fn=ChunkedLogprobs(engine, rows_hook=rows.append),
        loss_fn=lambda logprobs, **kwargs: -logprobs.mean(),
        loss_weight_fn=lambda _: torch.tensor(1.0),
        forward_only=True,
    )
    assert rows == [2049, 9]
    assert slices == [1024, 1024, 1, 9]
    assert engine.model.table.grad is None


@pytest.mark.parametrize("size", [0, -1, 512.0, True, "1024", 4096])
def test_reject_unsupported_chunk_before_weight_or_forward(size):
    engine = make_engine(1)
    with pytest.raises(ValueError, match="chunk_size"):
        ChunkedLogprobs(engine, chunk_size=size)


def test_reject_invalid_hook_before_weight_or_forward():
    with pytest.raises(TypeError, match="rows_hook"):
        ChunkedLogprobs(make_engine(1), rows_hook=False)


def test_default_uses_original_compute_signature():
    engine = make_engine(1)
    compute = engine._compute_logrobs_and_entropy

    def legacy_compute(logits, ctx, temperature, grad_scaler):
        return compute(logits, ctx, temperature, grad_scaler)

    engine._compute_logrobs_and_entropy = legacy_compute
    engine.forward_backward_batch(
        [micro_batch(1, 11)],
        process_fn=None,
        loss_fn=lambda logprobs, **kwargs: -logprobs.mean(),
        loss_weight_fn=lambda _: torch.tensor(1.0),
    )
    assert engine.model.table.grad.abs().sum() > 0


@pytest.mark.parametrize(
    "options",
    [{"logprob_chunk_size": 512}, {"logprob_rows_hook": lambda n: None}],
)
def test_engine_signature_excludes_debug_options(options):
    engine = make_engine(1)
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        engine.forward_backward_batch(
            [micro_batch(1)], lambda *_: None, None, None, **options
        )


def test_custom_processor_keeps_positional_auxiliary_loss_and_weights():
    engine = make_engine(1)
    batches = [micro_batch(1, 8), micro_batch(1, 11)]
    weights = iter([torch.tensor(1.0), torch.tensor(3.0)])
    inputs = [mb["padded_mb"]["input_ids"] for mb in batches]
    table = engine.model.table
    policy = (table[inputs[0]].mean() + 3 * table[inputs[1]].mean()) / 4
    auxiliary = sum(table[ids].square().mean() for ids in inputs)
    (expected,) = torch.autograd.grad(policy + auxiliary, table)

    engine.forward_backward_batch(
        batches,
        lambda logits, ctx, loss_fn: loss_fn(logits),
        torch.mean,
        lambda _: next(weights),
        1.0,
        False,
        None,
        lambda outputs, ctx, multiplier: outputs.logits.square().mean() * multiplier,
    )
    torch.testing.assert_close(table.grad, expected)
