"""Rank-local debugging for consecutive training steps on a prepared engine."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import wraps
from typing import TYPE_CHECKING, Any

import torch

from ._replay_state import _layout, _storage, local_tensor, replay_device

if TYPE_CHECKING:
    from .core import TorchTurboEngine


class ResidentShards:
    """Track parameter storage across optimizer steps without saving weights.

    A rank owns one instance. Check at quiescent, resharded step boundaries.
    Parameter values and version counters may advance. Object, placement and
    storage identities must stay fixed. This does not check optimizer storage.
    """

    def __init__(self, engine: TorchTurboEngine, *, device: torch.device) -> None:
        self._engine = engine
        self._device = replay_device(device)
        self._initial = self._snapshot()

    def _snapshot(self) -> dict[str, int | str]:
        model = self._engine.model
        if model is None:
            raise RuntimeError("Prepare the model before starting a resident session")
        identity = hashlib.sha256()
        allocations = {}
        count = 0
        for name, param in model.named_parameters():
            try:
                shard = local_tensor(param, self._device)
            except ValueError as exc:
                raise RuntimeError(f"Invalid local shard for {name} on {self._device}") from exc
            storage = shard.untyped_storage()
            allocations[storage.data_ptr()] = storage.nbytes()
            key = (name, id(param), param.dtype, param.shape, _layout(param), _storage(shard))
            identity.update(repr(key).encode())
            count += 1
        if not count:
            raise RuntimeError("Expected a model with parameters")
        return {
            "count": count,
            "shard_bytes": sum(allocations.values()),
            "storage": identity.hexdigest(),
            "host": count if self._device.type == "cpu" else 0,
        }

    def check(self) -> dict[str, int | str]:
        """Return local evidence or fail if a parameter moved or was replaced."""
        current = self._snapshot()
        if current != self._initial:
            raise RuntimeError("Resident parameter storage changed")
        return current

    @contextmanager
    def before_forward_backward(
        self, callback: Callable[[list[Any]], None]
    ) -> Iterator[None]:
        """Run a trusted callback before each packed batch in this scope.

        Call only between steps on an exclusively owned engine. The callback
        receives the actual batch before the first model invocation. The
        caller coordinates revisions across ranks and owns optimizer steps.
        """
        engine = self._engine
        if "forward_backward_batch" in vars(engine):
            raise RuntimeError("This engine already has a per-instance batch override")
        original = engine.forward_backward_batch

        @wraps(original)
        def run(mb_list: list[Any], *args: Any, **kwargs: Any) -> None:
            callback(mb_list)
            return original(mb_list, *args, **kwargs)

        engine.forward_backward_batch = run
        try:
            yield
        finally:
            del engine.forward_backward_batch
