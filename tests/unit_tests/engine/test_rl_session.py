"""CPU checks for the optional resident training path."""

import pytest
import torch
from torch import nn

from torchturbo.engine.rl_session import ResidentShards


class TrainingEngine:
    def __init__(self):
        self.model = nn.Linear(2, 1, bias=False)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.1, momentum=0.5)

    def forward_backward_batch(self, mb_list):
        self.optimizer.zero_grad()
        self.model(torch.cat(mb_list)).sum().backward()


def test_revision_switch_keeps_parameter_and_optimizer_state():
    engine = TrainingEngine()
    other = TrainingEngine()
    guard = ResidentShards(engine, device=torch.device("cpu"))
    original = engine.model.weight.detach().clone()
    initial = guard.check()
    observations = []

    def first(batch):
        observations.append(("v1", len(batch)))

    def second(batch):
        observations.append(("v2", len(batch)))
        batch[:] = [torch.cat(batch)]

    for revision in (first, second):
        with guard.before_forward_backward(revision):
            other.forward_backward_batch([torch.ones(1, 2)])
            engine.forward_backward_batch(mb_list=[torch.ones(1, 2)] * 2)
            engine.optimizer.step()
        assert guard.check() == initial
        assert "forward_backward_batch" not in vars(engine)
    assert observations == [("v1", 2), ("v2", 2)]
    # Two updates, gradients of 2 and a second momentum buffer of 3.
    torch.testing.assert_close(engine.model.weight, original - 0.5)
    assert initial["shard_bytes"] == original.nbytes
    assert initial["host"] == 1


def test_exception_restores_dispatch_and_nested_callback_is_rejected():
    engine = TrainingEngine()
    guard = ResidentShards(engine, device=torch.device("cpu"))

    def fail(batch):
        raise ValueError("invalid batch")

    with pytest.raises(ValueError, match="invalid batch"), guard.before_forward_backward(fail):
        with pytest.raises(RuntimeError, match="override"), guard.before_forward_backward(fail):
            pytest.fail("unexpected nested override")
        engine.forward_backward_batch([])
    assert "forward_backward_batch" not in vars(engine)
    engine.forward_backward_batch([torch.ones(1, 2)])


@pytest.mark.parametrize("replace_object", [True, False])
def test_rebinding_or_moving_weights_is_detected(replace_object):
    engine = TrainingEngine()
    guard = ResidentShards(engine, device=torch.device("cpu"))
    if replace_object:
        engine.model.weight = nn.Parameter(engine.model.weight.detach())
    else:
        with torch.no_grad():
            engine.model.weight.set_(engine.model.weight.clone())
    with pytest.raises(RuntimeError, match="storage changed"):
        guard.check()


def test_shared_storage_counted_once():
    engine = TrainingEngine()
    engine.model.alias = nn.Parameter(engine.model.weight.detach())
    info = ResidentShards(engine, device=torch.device("cpu")).check()
    assert info["count"] == 2
    assert info["shard_bytes"] == engine.model.weight.nbytes
