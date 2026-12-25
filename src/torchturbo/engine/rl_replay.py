"""Opt-in, rank-local replay of one packed RL batch on a diagnostic CPU or NPU model."""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable
from copy import deepcopy
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from ._replay_state import (
    _fingerprint as _fingerprint,
    capture,
    copy_buffers,
    local_gradient,
    local_model_residency,
    model_tensors,
    replay_device,
    replay_snapshot_bytes as replay_snapshot_bytes,
    snapshot_costs,
    unchanged,
)

from .rl_debug import ChunkedLogprobs

if TYPE_CHECKING:
    from .core import TorchTurboEngine


def _rng_state(device: torch.device) -> tuple:
    state = random.getstate(), np.random.get_state(), torch.get_rng_state()
    if device.type == "npu":
        return (*state, torch.get_device_module(device).get_rng_state(device).clone())
    return state


def _set_rng(state: tuple, device: torch.device) -> None:
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    if device.type == "npu":
        torch.get_device_module(device).set_rng_state(state[3], device)


def _synchronize(device: torch.device) -> None:
    if device.type == "npu":
        torch.get_device_module(device).synchronize(device)


class PackedReplay:
    """Compare packed forward/backward calls to an initial 1024-row reference.

    Use a dedicated, single-threaded diagnostic session on each rank.
    Callbacks must be pure and the model must keep mutable state in registered
    buffers. Check versions and content before and after each run. Discard
    the diagnostic model on a weight change. A failed or mismatched session
    cannot be reused. Keep one session across requests and close it when done.

    The byte limit covers tensor snapshots, including both frozen and working
    input copies. It is not a limit on forward activations or process memory.
    On NPU, pass the indexed current device and pre-place all inputs, buffers,
    parameters and any original gradients there. Budget an extra device-local
    copy for exact content checks. DTensor norms and checks are rank-local.
    """

    def __init__(
        self,
        engine: TorchTurboEngine,
        mb_list: list[dict[str, Any]],
        *,
        loss_fn: Callable[..., torch.Tensor],
        loss_weight_fn: Callable[[dict[str, Any]], torch.Tensor],
        temperature: float = 1.0,
        device: torch.device | None = None,
        rtol: float = 1e-5,
        atol: float = 1e-6,
        max_snapshot_bytes: int = 512 * 1024**2,
    ) -> None:
        if engine.model is None or not mb_list:
            raise ValueError("PackedReplay needs a model and a nonempty packed batch")
        if not all(math.isfinite(t) and t >= 0 for t in (atol, rtol)):
            raise ValueError("Tolerances must be finite and nonnegative")

        self._engine = engine
        self._params = list(engine.model.parameters())
        self._device = replay_device(device)
        self._residency = local_model_residency(engine.model, self._device)
        setup, self._working, self._gradient_budget = snapshot_costs(
            engine.model, mb_list, self._device
        )
        required = setup + self._working + self._gradient_budget
        self._residency["snapshot_bytes"] = required
        if type(max_snapshot_bytes) is not int or required > max_snapshot_bytes:
            raise ValueError("Replay exceeds max_snapshot_bytes")

        self._batch = deepcopy(mb_list)
        self._loss_fn = loss_fn
        self._weight_fn = loss_weight_fn
        self._temperature = temperature
        self._rtol, self._atol = rtol, atol
        self._rng = _rng_state(self._device)
        self._modules = self._module_state()
        self._state = capture(model_tensors(engine.model), self._device)
        self._grad_state = capture(self._gradients(), self._device)
        # CPU permits caller setup until the first check or run. NPU snapshots
        # must be known up front, before the memory admission decision.
        if not self._grad_state and self._device.type == "cpu":
            self._grad_state = None
        _synchronize(self._device)
        self._reference = None
        self._failed = False
        self._running = False
        self._closed = False
        self._passes = 0

    @property
    def residency(self) -> dict[str, int | str]:
        """Return the original local storage and snapshot manifest."""
        return self._residency.copy()

    @property
    def pending_snapshot_bytes(self) -> int:
        """Upper bound on additional snapshot allocations for the next pass."""
        if self._closed:
            return 0
        return self._working + (self._gradient_budget if self._reference is None else 0)

    @property
    def closed(self) -> bool:
        """Whether this session has released its resources."""
        return self._closed

    @property
    def passes(self) -> int:
        """Number of matched and restored replays, including the reference."""
        return self._passes

    def close(self) -> None:
        """Release the engine, callbacks and snapshots, even after a failure."""
        if self._closed:
            return
        if self._running:
            raise RuntimeError("Cannot close PackedReplay during replay")
        self._closed = True
        del self._engine, self._params, self._batch, self._loss_fn, self._weight_fn
        del self._rng, self._modules, self._state, self._grad_state, self._reference

    def _module_state(self) -> list[tuple]:
        # named_parameters/buffers deduplicate tensors. Check alias bindings
        # too, without retaining a second snapshot of shared weights.
        return [
            (
                id(m), m.training,
                tuple((name, id(p)) for name, p in m._parameters.items()),
                tuple((name, id(b)) for name, b in m._buffers.items()),
            )
            for m in self._engine.model.modules()
        ]

    def _gradients(self) -> dict[int, torch.Tensor]:
        return {
            i: p.grad for i, p in enumerate(self._params) if p.grad is not None
        }

    def _begin(self) -> None:
        if self._closed:
            raise RuntimeError("PackedReplay is closed")
        if self._failed:
            raise RuntimeError("Discard this failed PackedReplay session")
        # Any exception leaves the session unusable.
        self._failed = True

    def _verify_state(self, when: str) -> None:
        replay_device(self._device)
        model = self._engine.model
        if (
            model is None
            or self._modules != self._module_state()
            or not unchanged(model_tensors(model), self._state, self._device)
        ):
            raise RuntimeError(f"Model changed {when}")
        grads = self._gradients()
        if self._grad_state is None:
            self._grad_state = capture(grads, self._device)
        elif not unchanged(grads, self._grad_state, self._device):
            raise RuntimeError(f"Gradients changed {when}")

    def check_state(self) -> None:
        """Validate model and original gradients without running a replay."""
        self._begin()
        self._verify_state("between replays")
        self._failed = False

    def _measure(self, size: int) -> tuple:
        batch = deepcopy(self._batch)
        rows, losses, scaled_losses = [], [], []
        handles = []

        def record_loss(**kwargs: Any) -> torch.Tensor:
            loss = self._loss_fn(**kwargs)
            value = loss.detach().item()
            losses.append(value)
            # Capture the engine's actual scale, including any DP reduction,
            # without evaluating weights twice or adding a collective.
            def record_scaled_loss(scale: torch.Tensor) -> None:
                scaled_losses.append(value * scale.item())

            handles.append(loss.register_hook(record_scaled_loss))
            return loss

        _synchronize(self._device)
        start = time.perf_counter()
        try:
            self._engine.forward_backward_batch(
                batch,
                process_fn=ChunkedLogprobs(
                    self._engine, chunk_size=size, temperature=self._temperature, rows_hook=rows.append
                ),
                loss_fn=record_loss,
                loss_weight_fn=self._weight_fn,
                temperature=self._temperature,
                device=self._device,
            )
        finally:
            try:
                _synchronize(self._device)
                elapsed = time.perf_counter() - start
            finally:
                for handle in handles:
                    handle.remove()

        if not len(rows) == len(losses) == len(scaled_losses) == len(self._batch):
            raise RuntimeError("Incomplete packed forward/backward replay")
        if any(type(n) is not int or n <= 0 for n in rows):
            raise RuntimeError("Invalid packed row count")
        return rows, losses, math.fsum(scaled_losses), elapsed

    def _compare(
        self, rows: list[int], losses: list[float], loss: float
    ) -> tuple[float, bool]:
        grads = [local_gradient(p, self._device) for p in self._params]
        dtype = torch.float64 if self._device.type == "cpu" else torch.float32
        norms = []
        for grad in grads:
            if grad is not None:
                norm = torch.linalg.vector_norm(grad, dtype=dtype).item() if grad.numel() else 0.0
                norms.append(norm)
        norm = math.hypot(*norms)
        metrics = [*losses, loss, norm]
        if not norms or not all(math.isfinite(v) for v in metrics):
            raise RuntimeError("Missing gradients or non-finite replay metrics")

        if self._reference is None:
            if sum(g.nbytes for g in grads if g is not None) > self._gradient_budget:
                raise RuntimeError("Gradient reference exceeds the snapshot budget")
            snapshots = [
                None if g is None else g.detach().clone(memory_format=torch.contiguous_format)
                for g in grads
            ]
            _synchronize(self._device)
            self._reference = (rows.copy(), metrics, snapshots)
            return norm, True

        ref_rows, ref_metrics, ref_grads = self._reference
        matched = rows == ref_rows and all(
            abs(value - ref) <= self._atol + self._rtol * abs(ref)
            for value, ref in zip(metrics, ref_metrics, strict=True)
        )
        for grad, ref in zip(grads, ref_grads, strict=True):
            if grad is None or ref is None:
                matched &= grad is ref
            else:
                matched &= torch.allclose(grad, ref, atol=self._atol, rtol=self._rtol)
        return norm, matched

    def run(self, size: int) -> dict[str, Any]:
        """Run one replay and report local scaled loss and gradient norm.

        elapsed_s covers the engine call. restore_s covers cleanup and the
        final model check. Both exclude preparation and gradient comparison.
        """
        self._begin()
        if type(size) is not int or size not in (512, 1024, 2048):
            raise ValueError("Expected chunk size 512, 1024 or 2048")
        if self._reference is None and size != 1024:
            raise ValueError("Replay must start with a 1024-row reference")
        self._verify_state("between replays")

        rng = _rng_state(self._device)
        grads = [p.grad for p in self._params]
        modules = [(m, m.training, m._buffers) for m in self._engine.model.modules()]
        self._running = True
        try:
            _set_rng(self._rng, self._device)
            for p in self._params:
                p.grad = None
            # Isolate even non-persistent buffers and preserve shared views.
            copies = copy_buffers([buffers for _, _, buffers in modules], self._device)
            for (m, _, _), buffers in zip(modules, copies, strict=True):
                m._buffers = buffers
            rows, losses, loss, elapsed = self._measure(size)
            norm, matched = self._compare(rows, losses, loss)
        finally:
            restore_start = time.perf_counter()
            try:
                for m, training, buffers in modules:
                    m.training = training
                    m._buffers = buffers
                for p, grad in zip(self._params, grads, strict=True):
                    p.grad = grad
            finally:
                self._running = False
                _set_rng(rng, self._device)
            self._verify_state("during replay. Discard the diagnostic model.")
            _synchronize(self._device)

        restore_s = time.perf_counter() - restore_start
        self._failed = not matched
        if matched:
            self._passes += 1
        return {
            "rows": rows,
            "loss": loss,
            "grad_norm": norm,
            "elapsed_s": elapsed,
            "restore_s": restore_s,
            "matched": matched,
            "restored": True,
        }
