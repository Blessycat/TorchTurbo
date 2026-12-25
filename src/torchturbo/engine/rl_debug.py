"""Optional packed RL log-probability diagnostics for the process_fn hook."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from torchturbo.adapters.rl.packed import gather_logprobs_entropy, shifted_packed_tensor
from torchturbo.adapters.rl.sp import gather_entropy_and_shift, gather_logprobs_and_shift

if TYPE_CHECKING:
    from .core import TorchTurboEngine


@dataclass(frozen=True, slots=True)
class ChunkedLogprobs:
    """Use as process_fn for a single packed forward/backward call.

    Pass the loss temperature here because the engine hands custom processors
    raw logits. The optional hook observes local row counts before chunking.
    """

    engine: TorchTurboEngine
    chunk_size: int = 1024
    temperature: float = 1.0
    rows_hook: Callable[[int], None] | None = None

    def __post_init__(self) -> None:
        if type(self.chunk_size) is not int or self.chunk_size not in (512, 1024, 2048):
            raise ValueError("chunk_size must be an integer: 512, 1024 or 2048")
        if self.rows_hook is not None and not callable(self.rows_hook):
            raise TypeError("rows_hook must be callable")

    def __call__(
        self,
        logits: torch.Tensor,
        ctx: dict[str, Any],
        loss_fn: Callable[..., torch.Tensor],
    ) -> torch.Tensor:
        mb_input = ctx["mb_input"]
        cu_seqlens = mb_input.get("cu_seqlens")
        sp_info = self.engine.get_sp_info()
        sequence_parallel = sp_info.get("sp_size", 1) > 1

        # SP aligns sequence boundaries after gathering the local results.
        if sequence_parallel:
            labels = mb_input["_input_ids_rolled"]
        else:
            inputs = ctx["model_inputs"]["input_ids"].squeeze(0)
            if ctx["pad_length"] > 0:
                logits = logits[: -ctx["pad_length"]]
                inputs = inputs[: -ctx["pad_length"]]
            logits = shifted_packed_tensor(logits, cu_seqlens, 0, 1)
            labels = shifted_packed_tensor(inputs, cu_seqlens, 1, 0)

        if self.rows_hook is not None:
            self.rows_hook(logits.shape[0])
        logprobs, entropy = gather_logprobs_entropy(
            logits, labels, self.temperature, chunk_size=self.chunk_size
        )
        if sequence_parallel:
            pad = ctx["sp_pad_size"]
            logprobs = gather_logprobs_and_shift(logprobs, pad, cu_seqlens, sp_info)
            entropy = gather_entropy_and_shift(entropy, pad, cu_seqlens, sp_info)
        return loss_fn(logprobs=logprobs, entropy=entropy, mb_input=mb_input)
