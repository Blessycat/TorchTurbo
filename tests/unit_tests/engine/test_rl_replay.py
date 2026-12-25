"""Isolated checks for frozen packed-batch diagnostics."""

import gc
import hashlib
import json
import random
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from torchturbo.engine import TorchTurboEngine
from torchturbo.engine.rl_replay import PackedReplay, _fingerprint


class _Engine:
    """Exercise the same callback contract without any model or process setup."""

    def __init__(self):
        self.model = nn.Linear(2, 1, bias=False)
        nn.init.ones_(self.model.weight)
        self.model.register_buffer("calls", torch.tensor(0), persistent=False)
        self.seen = []
        self.action = None

    def forward_backward_batch(
        self,
        mb_list,
        *,
        process_fn,
        loss_fn,
        loss_weight_fn,
        temperature,
        device,
    ):
        assert process_fn.engine is self
        assert process_fn.temperature == temperature
        assert temperature == 0.9
        assert device == torch.device("cpu")
        assert self.model.weight.grad is None
        self.seen.append(
            (process_fn.chunk_size, random.random(), np.random.rand(), torch.rand(()).item())
        )
        weights = [loss_weight_fn(mb["orig_mb"]) for mb in mb_list]
        for item, weight in zip(mb_list, weights, strict=True):
            original = item["orig_mb"]
            original["_input_ids_rolled"] = item["padded_mb"]["_input_ids_rolled"]
            self.model.calls.add_(1)
            inputs = original["inputs"]
            if self.action == "flip":
                inputs = inputs.flip(-1)
            process_fn.rows_hook(len(inputs))
            predictions = self.model(inputs) * self.model.calls.item()
            loss = loss_fn(logprobs=predictions, entropy=None, mb_input=original)
            (loss * (weight / sum(weights))).backward()
            inputs.fill_(99)
        if self.action == "fail":
            self.model.eval()
            raise RuntimeError("backward failed")
        if self.action == "mutate":
            with torch.no_grad():
                self.model.weight.add_(1)
        if self.action == "mutate_data":
            self.model.weight.data.add_(1)
        if self.action == "nan":
            self.model.weight.grad.fill_(float("nan"))


def _make_session(*, grad=None, **kwargs):
    engine = _Engine()
    engine.model.weight.grad = grad
    batch = [
        {
            "orig_mb": {"inputs": torch.tensor([[1.0, 2.0]] * n)},
            "padded_mb": {"_input_ids_rolled": torch.ones(n)},
        }
        for n in (1, 3)
    ]

    def loss_fn(logprobs, entropy, mb_input):
        assert entropy is None
        assert len(logprobs) == len(mb_input["_input_ids_rolled"])
        return logprobs.mean() + (engine.action == "loss")

    session = PackedReplay(
        engine,
        batch,
        loss_fn=loss_fn,
        loss_weight_fn=lambda mb: torch.tensor(float(len(mb["inputs"]))),
        temperature=0.9,
        device=torch.device("cpu"),
        **kwargs,
    )
    return engine, batch, session


def test_frozen_inputs_weighted_loss_and_rng():
    engine, batch, session = _make_session()
    batch[0]["orig_mb"]["inputs"].zero_()
    weight = engine.model.weight
    original_grad = weight.grad = torch.tensor([[8.0, 5.0]])
    original_buffer = engine.model.calls

    for size in (1024, 512, 2048, 1024):
        random.random()
        np.random.rand()
        torch.rand(1)
        before = random.getstate(), np.random.get_state(), torch.get_rng_state()
        result = session.run(size)
        json.dumps(result, allow_nan=False)
        assert result["rows"] == [1, 3]
        assert result["loss"] == pytest.approx(5.25)
        assert result["grad_norm"] == pytest.approx(1.75 * 5**0.5)
        assert result["elapsed_s"] > 0
        assert result["restore_s"] > 0
        assert result["matched"] and result["restored"]
        assert random.getstate() == before[0]
        np.testing.assert_equal(np.random.get_state(), before[1])
        assert torch.equal(torch.get_rng_state(), before[2])
        assert engine.model.calls is original_buffer and original_buffer.item() == 0
        assert weight.grad is original_grad
        assert weight.grad.tolist() == [[8.0, 5.0]]
        assert "_input_ids_rolled" not in batch[0]["orig_mb"]
        assert batch[0]["orig_mb"]["inputs"].tolist() == [[0.0, 0.0]]

    assert [entry[0] for entry in engine.seen] == [1024, 512, 2048, 1024]
    assert len({entry[1:] for entry in engine.seen}) == 1


@pytest.mark.parametrize("action", ["flip", "loss"])
def test_mismatch_rejects_reuse_even_with_same_gradient_norm(action):
    engine, _, session = _make_session()
    baseline = session.run(1024)
    engine.action = action
    candidate = session.run(512)
    assert candidate["grad_norm"] == baseline["grad_norm"]
    if action == "flip":
        assert candidate["loss"] == baseline["loss"]
    assert not candidate["matched"] and candidate["restored"]
    assert session.passes == 1
    with pytest.raises(RuntimeError, match="Discard"):
        session.check_state()
    with pytest.raises(RuntimeError):
        session.run(1024)


@pytest.mark.parametrize("action", ["fail", "mutate", "nan"])
def test_failed_round_cleans_up_and_refuses_reuse(action):
    engine, _, session = _make_session()
    session.run(1024)
    engine.action = action
    rng = torch.get_rng_state()
    with pytest.raises(RuntimeError):
        session.run(2048)
    assert torch.equal(torch.get_rng_state(), rng)
    assert engine.model.weight.grad is None
    assert engine.model.training
    assert engine.model.calls.item() == 0
    assert session.passes == 1
    with pytest.raises(RuntimeError, match="Discard"):
        session.check_state()
    with pytest.raises(RuntimeError):
        session.run(1024)
    assert len(engine.seen) == 2


def test_rounds_share_the_first_reference_and_restore_original_gradient() -> None:
    grad = torch.tensor([[3.0, 2.0]])
    engine, batch, session = _make_session(grad=grad)
    assert not session.closed and session.passes == 0
    assert session.check_state() is None
    session.run(1024)
    reference = session._reference
    batch.clear()
    for size in (512, 1024, 1024, 2048, 1024):
        session.check_state()
        assert session.run(size)["matched"]
        assert session._reference is reference
        assert engine.model.weight.grad is grad
        assert grad.tolist() == [[3.0, 2.0]]
    assert session.passes == 6
    engine.action = "flip"
    assert not session.run(1024)["matched"]
    assert session.passes == 6


@pytest.mark.parametrize("change", ["reload", "weight", "buffer", "mode", "removed"])
def test_check_rejects_drift_before_next_round(change: str) -> None:
    engine, _, session = _make_session()
    session.run(1024)
    model = engine.model
    if change == "reload":
        model.load_state_dict(model.state_dict())
    elif change == "weight":
        model.weight = nn.Parameter(model.weight.detach())
    elif change == "buffer":
        model.calls = model.calls.detach()
    elif change == "mode":
        model.eval()
    else:
        engine.model = None
    with pytest.raises(RuntimeError, match="Model changed"):
        session.check_state()
    engine.model = model
    model.train()
    with pytest.raises(RuntimeError, match="Discard"):
        session.run(1024)
    assert session.passes == len(engine.seen) == 1


@pytest.mark.parametrize("change", ["write", "version", "replace", "clear", "new"])
def test_original_gradient_drift_invalidates_session(change: str) -> None:
    grad = torch.tensor([[3.0, 2.0]])
    engine, _, session = _make_session(grad=None if change == "new" else grad)
    session.run(1024)
    weight = engine.model.weight
    if change == "write":
        grad.data.add_(1)
    elif change == "version":
        grad.add_(0)
    elif change == "replace":
        weight.grad = grad.detach()
    elif change == "clear":
        weight.grad = None
    else:
        weight.grad = grad
    with pytest.raises(RuntimeError, match="Gradient"):
        session.run(512)
    with pytest.raises(RuntimeError, match="Discard"):
        session.check_state()
    assert session.passes == len(engine.seen) == 1


def test_existing_gradient_checked_before_first_request() -> None:
    grad = torch.ones(1, 2)
    engine, _, session = _make_session(grad=grad)
    grad.zero_()
    with pytest.raises(RuntimeError, match="Gradient"):
        session.check_state()
    assert session.passes == len(engine.seen) == 0


def test_external_gradient_mutation_during_backward_is_detected() -> None:
    grad = torch.ones(1, 2)
    engine, _, session = _make_session(grad=grad)

    def mutate_saved_gradient(incoming: torch.Tensor) -> None:
        grad.data.zero_()

    engine.model.weight.register_hook(mutate_saved_gradient)
    with pytest.raises(RuntimeError, match="Gradient"):
        session.run(1024)
    assert engine.model.weight.grad is grad
    assert session.passes == 0
    with pytest.raises(RuntimeError, match="Discard"):
        session.check_state()


def test_close_during_backward_preserves_cleanup() -> None:
    grad = torch.ones(1, 2)
    engine, _, session = _make_session(grad=grad)
    buffer = engine.model.calls
    handle = engine.model.weight.register_hook(lambda _: session.close())
    try:
        with pytest.raises(RuntimeError, match="Cannot close"):
            session.run(1024)
    finally:
        handle.remove()
    assert session.passes == 0
    assert engine.model.weight.grad is grad
    assert engine.model.calls is buffer
    with pytest.raises(RuntimeError, match="Discard"):
        session.check_state()
    session.close()
    assert session.closed


@pytest.mark.parametrize("fail", [False, True])
def test_close_releases_session_ownership_and_refuses_reuse(fail: bool) -> None:
    engine, _, session = _make_session(grad=torch.ones(1, 2))
    session.run(1024)
    if fail:
        engine.action = "fail"
        with pytest.raises(RuntimeError, match="backward failed"):
            session.run(512)
    refs = [
        weakref.ref(engine),
        weakref.ref(engine.model.weight),
        weakref.ref(engine.model.weight.grad),
        weakref.ref(session._batch[0]["orig_mb"]["inputs"]),
        weakref.ref(session._reference[2][0]),
        weakref.ref(session._loss_fn),
        weakref.ref(session._weight_fn),
    ]
    del engine
    session.close()
    session.close()
    gc.collect()
    assert all(ref() is None for ref in refs)
    assert session.closed and session.passes == 1
    with pytest.raises(RuntimeError, match="closed"):
        session.check_state()
    with pytest.raises(RuntimeError, match="closed"):
        session.run(1024)


def test_final_backward_data_write_bypasses_version_but_invalidates_replay():
    engine, _, session = _make_session()
    session.run(1024)
    session.run(512)
    version = engine.model.weight._version
    engine.action = "mutate_data"
    with pytest.raises(RuntimeError, match="Model changed during replay"):
        session.run(1024)
    assert engine.model.weight._version == version
    assert engine.model.weight.grad is None
    assert engine.model.calls.item() == 0
    with pytest.raises(RuntimeError, match="Discard"):
        session.run(1024)
    assert len(engine.seen) == 3


@pytest.mark.parametrize("target", ["weight", "buffer"])
def test_untracked_data_write_is_rejected_before_forward(target):
    engine, _, session = _make_session()
    session.run(1024)
    tensor = engine.model.weight if target == "weight" else engine.model.calls
    version = tensor._version
    tensor.data.add_(1)
    assert tensor._version == version
    with pytest.raises(RuntimeError, match="Model changed between replays"):
        session.run(512)
    with pytest.raises(RuntimeError, match="Discard"):
        session.run(1024)
    assert len(engine.seen) == 1


def test_external_parameter_drift_is_rejected_before_forward():
    engine, _, session = _make_session()
    session.run(1024)
    with torch.no_grad():
        engine.model.weight.add_(1)
    with pytest.raises(RuntimeError):
        session.run(512)
    assert len(engine.seen) == 1


def test_snapshot_limit_and_required_baseline():
    with pytest.raises(ValueError, match="max_snapshot_bytes"):
        _make_session(max_snapshot_bytes=1)
    engine, _, session = _make_session()
    with pytest.raises(ValueError, match="1024"):
        session.run(512)
    assert not engine.seen


def test_engine_replay_preserves_dropout_state_and_packed_aliases():
    class PackedLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(7, 7)
            self.dropout = nn.Dropout(p=0.25)

        def forward(self, input_ids):
            return SimpleNamespace(logits=self.dropout(self.embed(input_ids)))

    engine = object.__new__(TorchTurboEngine)
    engine.model = PackedLM()
    engine.get_dp_info = lambda: {"dp_size": 1}
    engine.get_sp_info = lambda: {"sp_size": 1}
    ids = torch.arange(1031) % 7
    container = SimpleNamespace(data={"ids": ids}, seqlens={}, metadata={})
    original = {
        "input_ids": ids,
        "cu_seqlens": torch.tensor([0, 7, 1031]),
        "_packed_batch": container,
    }
    padded = {"input_ids": ids[None], "_input_ids_rolled": ids.roll(-1)}
    calls = []

    def loss_fn(logprobs, entropy, mb_input):
        assert mb_input["_packed_batch"].data["ids"] is mb_input["input_ids"]
        assert torch.equal(mb_input["_input_ids_rolled"], ids.roll(-1))
        calls.append(logprobs.detach().clone())
        return -logprobs.mean() - 0.01 * entropy.mean()

    replay = PackedReplay(
        engine,
        [{"orig_mb": original, "padded_mb": padded}],
        loss_fn=loss_fn,
        loss_weight_fn=lambda _: torch.tensor(1.0),
    )
    rng = torch.get_rng_state()
    for size in (1024, 512, 2048, 1024):
        result = replay.run(size)
        assert result["rows"] == [1029]
        assert result["matched"] and result["restored"]
        assert result["grad_norm"] > 0
        assert engine.model.embed.weight.grad is None
        assert torch.equal(torch.get_rng_state(), rng)
        assert "_input_ids_rolled" not in original
        torch.testing.assert_close(calls[0], calls[-1])
    assert len(calls) == 4


def test_fingerprint_handles_strided_bfloat16_across_blocks_and_empty_tensors():
    matrix = torch.arange(1025 * 515).to(torch.bfloat16).view(1025, 515).T
    for value in (matrix, matrix[0, :1], matrix[:0], matrix[0, 0]):
        expected = value.clone(memory_format=torch.contiguous_format)
        raw = expected.reshape(-1).view(torch.uint8).numpy().tobytes()
        assert _fingerprint(value) == hashlib.sha256(raw).digest()
    assert matrix.untyped_storage().resizable()
