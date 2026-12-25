"""Local shard, memory admission and device timing tests for packed replay."""

from __future__ import annotations

import os
import sys
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor, Partial, Replicate, Shard

from torchturbo.engine import _replay_state as state
from torchturbo.engine import rl_replay as replay
from torchturbo.engine.rl_replay import (
    PackedReplay,
    local_model_residency,
    replay_snapshot_bytes,
)


class _Engine:
    def __init__(self):
        self.model = nn.Linear(2, 5, bias=False)
        nn.init.ones_(self.model.weight)
        self.before = None
        self.after = None

    def forward_backward_batch(self, batch, *, loss_fn, process_fn, **kwargs):
        if self.before:
            self.before()
        inputs = batch[0]["inputs"]
        process_fn.rows_hook(len(inputs))
        loss_fn(logprobs=self.model(inputs)).backward()
        if self.after:
            self.after()


def _batch():
    return [{"inputs": torch.tensor([[1.0, 2.0]])}]


def _session(engine, **kwargs):
    return PackedReplay(
        engine, _batch(), loss_fn=lambda logprobs: logprobs.sum(),
        loss_weight_fn=lambda _: torch.tensor(1.0), **kwargs,
    )


def test_snapshot_budget_and_rebound_storage(monkeypatch):
    engine = _Engine()
    model = engine.model
    model.register_buffer("prefix", model.weight.detach()[:1])
    model.register_buffer("suffix", model.weight.detach()[1:])
    info = local_model_residency(model)
    assert info["device"] == "cpu"
    assert info["local_parameter_bytes"] == info["local_parameter_storage_bytes"] == 40
    assert info["local_buffer_bytes"] == info["local_buffer_storage_bytes"] == 40
    assert info["local_gradient_bytes"] == 40
    assert info["dtensor_parameters"] == 0
    # Separate storage estimates for the two buffer views are conservative.
    cost = replay_snapshot_bytes(model, _batch())
    assert cost == 2 * 8 + 2 * 40 + 40
    with monkeypatch.context() as patch:
        patch.setattr(replay, "deepcopy", lambda _: pytest.fail("copied before admission"))
        with pytest.raises(ValueError, match="max_snapshot_bytes"):
            _session(engine, max_snapshot_bytes=cost - 1)
    session = _session(engine, max_snapshot_bytes=cost)
    assert session.residency == {**info, "snapshot_bytes": cost}
    session.residency.clear()
    assert session.pending_snapshot_bytes == cost - 8
    session.run(1024)
    assert session.pending_snapshot_bytes == cost - 8 - 40
    model.weight.data = model.weight.detach().clone()
    rebound = local_model_residency(model)
    assert rebound["schema_id"] == info["schema_id"]
    assert rebound["storage_id"] != info["storage_id"]
    with pytest.raises(RuntimeError, match="Model changed"):
        session.check_state()
    session.close()
    assert session.pending_snapshot_bytes == 0


def test_removed_alias_invalidates_model():
    engine = _Engine()
    engine.model.alias = engine.model.weight
    session = _session(engine)
    del engine.model.alias
    with pytest.raises(RuntimeError, match="Model changed"):
        session.check_state()


def test_wrong_device_and_input_tensors_rejected():
    engine = _Engine()
    with pytest.raises(ValueError, match="indexed NPU"):
        _session(engine, device=torch.device("cuda:0"))
    with pytest.raises(ValueError, match="dense tensors on cpu"):
        replay_snapshot_bytes(engine.model, [{"x": torch.empty(1, device="meta")}])
    attached = torch.ones(1, requires_grad=True)
    attached.grad = torch.ones(2048)[:1]
    with pytest.raises(ValueError, match="without attached gradients"):
        replay_snapshot_bytes(engine.model, [{"x": attached}])
    engine.model.register_buffer("off_device", torch.empty(1, device="meta"))
    with pytest.raises(ValueError, match="dense tensors on cpu"):
        _session(engine)


def _simulate_npu(monkeypatch):
    # Only replace device selection and location validation. The snapshot,
    # comparison, RNG, budget and timing paths execute in full on CPU storage.
    device = SimpleNamespace(type="npu", index=3)
    local = state.local_tensor
    monkeypatch.setattr(state, "local_tensor", lambda t, _: local(t, torch.device("cpu")))
    monkeypatch.setattr(state, "replay_device", lambda _: device)
    monkeypatch.setattr(replay, "replay_device", lambda _: device)
    events = []
    rng = torch.tensor([7], dtype=torch.uint8)

    def get(target):
        assert target is device
        events.append("get")
        return rng

    def restore(saved, target):
        assert target is device
        events.append("restore")
        rng.copy_(saved)

    def sync(target):
        assert target is device
        events.append("sync")

    npu = SimpleNamespace(get_rng_state=get, set_rng_state=restore, synchronize=sync)
    monkeypatch.setattr(torch, "get_device_module", lambda _: npu)
    monkeypatch.setattr(torch.Tensor, "cpu", lambda _: pytest.fail("unexpected host copy"))
    monkeypatch.setattr(state, "_fingerprint", lambda _: pytest.fail("CPU fingerprint"))
    return device, events, rng


@pytest.mark.parametrize("fail", [False, True])
def test_npu_boundaries_and_original_rng_on_error(monkeypatch, fail):
    engine = _Engine()
    weight = engine.model.weight
    weight.grad = torch.zeros_like(weight)
    engine.model.register_buffer("calls", torch.tensor(0))
    device, events, rng = _simulate_npu(monkeypatch)
    # Two batch copies, working buffer, gradient reference, exact content
    # copies of the parameter, original gradient and buffer.
    cost = 2 * 8 + 8 + 40 + 40 + 40 + 8
    assert replay_snapshot_bytes(engine.model, _batch(), device) == cost
    with pytest.raises(ValueError, match="max_snapshot_bytes"):
        _session(engine, device=device, max_snapshot_bytes=cost - 1)
    assert not events
    session = _session(engine, device=device, max_snapshot_bytes=cost)
    assert session.pending_snapshot_bytes == 8 + 8 + 40

    def before():
        assert rng.item() == 7
        events.append("forward")
        rng.add_(1)
        engine.model.calls.add_(1)
        if fail:
            raise RuntimeError("injected failure")

    engine.before = before
    monkeypatch.setattr(
        replay, "time",
        SimpleNamespace(perf_counter=lambda: events.append("clock") or len(events)),
    )
    for size in (1024, 512):
        events.clear()
        rng.fill_(91)
        if fail:
            with pytest.raises(RuntimeError, match="injected failure"):
                session.run(size)
        else:
            result = session.run(size)
            assert result["matched"] and result["elapsed_s"] == 3
            assert session.pending_snapshot_bytes == 8 + 8
        assert events[:7] == ["get", "restore", "sync", "clock", "forward", "sync", "clock"]
        tail = ["clock", "restore", "sync"]
        if not fail and size == 1024:
            tail.insert(0, "sync")  # Finish the reference clone before timing restore.
        assert events[7:7 + len(tail)] == tail
        assert rng.item() == 91
        assert engine.model.calls.item() == 0
        assert torch.count_nonzero(weight.grad) == 0
        if fail:
            with pytest.raises(RuntimeError, match="Discard"):
                session.check_state()
            return
    # Byte comparison detects +0 -> -0 despite numerical equality.
    weight.grad.data.neg_()
    with pytest.raises(RuntimeError, match="Gradient"):
        session.run(1024)


def test_npu_content_check_and_late_gradient_guard(monkeypatch):
    engine = _Engine()
    device, _, _ = _simulate_npu(monkeypatch)
    session = _session(engine, device=device)
    engine.model.weight.grad = torch.zeros_like(engine.model.weight)
    with pytest.raises(RuntimeError, match="Gradient"):
        session.run(1024)
    session = _session(engine, device=device)
    engine.model.weight.data.add_(1)
    with pytest.raises(RuntimeError, match="Model changed"):
        session.check_state()


def _fsdp_worker(rank, store):
    os.environ["GLOO_SOCKET_IFNAME"] = "lo0" if sys.platform == "darwin" else "lo"
    dist.init_process_group(
        "gloo", init_method=store, rank=rank, world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("dp",))
        engine = _Engine()
        model = fully_shard(engine.model, mesh=mesh)
        param = model.weight
        rows = 3 - rank
        local = torch.zeros(rows)
        buf = DTensor.from_local(
            local, mesh, (Shard(0),), shape=torch.Size([5]), stride=(1,)
        )
        model.register_buffer("calls", buf, persistent=False)
        model.register_buffer("alias", buf)
        model.register_buffer("first", local[:1])
        original = torch.ones_like(param)
        param.grad = original

        def before():
            assert model.calls is model.alias and model.calls is not buf
            assert model.calls.device_mesh is mesh
            model.calls.to_local().add_(1)
            assert model.first.item() == 1

        engine.before = before
        with pytest.MonkeyPatch.context() as patch:
            def no_full(*args, **kwargs):
                raise AssertionError("replay must not materialize full tensors")

            patch.setattr(DTensor, "full_tensor", no_full)
            patch.setattr(DTensor, "redistribute", no_full)
            info = local_model_residency(model)
            assert info["local_parameter_bytes"] == info["local_gradient_bytes"] == rows * 8
            assert info["local_buffer_bytes"] == (rows + 1) * 4
            assert info["local_buffer_storage_bytes"] == rows * 4
            assert info["dtensor_parameters"] == 1
            schemas = [None, None]
            dist.all_gather_object(schemas, info["schema_id"])
            assert schemas[0] == schemas[1]
            session = _session(engine)
            for size in (1024, 512, 1024):
                result = session.run(size)
                assert result["matched"]
                assert result["grad_norm"] == pytest.approx((5 * rows) ** 0.5)
                assert param.grad is original
                assert model.calls is buf and model.alias is buf and model.first.item() == 0
                assert info == local_model_residency(model)
                ref = session._reference[2][0]
                assert type(ref) is torch.Tensor and ref.shape == (rows, 2)
            engine.after = lambda: param.grad.to_local().neg_()
            assert not session.run(512)["matched"]
            assert param.grad is original
            session.close()

            engine.after = None
            session = _session(engine)
            param.to_local().data.add_(1)
            with pytest.raises(RuntimeError, match="Model changed"):
                session.check_state()
            session.close()

            param.grad = DTensor.from_local(torch.ones(5, 2), mesh, (Replicate(),))
            with pytest.raises(ValueError, match="gradient"):
                _session(engine)
            param.grad = None
            model.register_buffer("partial", DTensor.from_local(local, mesh, (Partial(),)))
            with pytest.raises(ValueError, match="Shard and Replicate"):
                _session(engine)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_uneven_fsdp2_shards_and_shared_dtensor_buffers(tmp_path):
    mp.spawn(_fsdp_worker, args=((tmp_path / "store").as_uri(),), nprocs=2)
