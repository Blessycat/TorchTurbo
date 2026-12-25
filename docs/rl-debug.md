# Debugging packed RL training

These modules are opt-in. The normal engine and its model setup are unchanged.

## Switch a batch callback between training steps

Use one `ResidentShards` per prepared rank. The example assumes an existing
synchronous training loop and a trusted, rank-coordinated sequence of
callbacks. Each callback receives the packed micro-batches before forward.
Exit the scope before selecting the next callback.

```python
from torchturbo.engine.rl_session import ResidentShards

shards = ResidentShards(engine, device=device)
for callback, packed_batches in revisions:
    with shards.before_forward_backward(callback):
        for batch in packed_batches:
            optimizer.zero_grad(set_to_none=True)
            engine.forward_backward_batch(
                batch,
                process_fn=None,
                loss_fn=loss_fn,
                loss_weight_fn=loss_weight_fn,
                device=device,
            )
            optimizer.step()
            evidence = shards.check()
```

The context wraps just that engine instance and restores its normal method
on exit, including exceptions. Use a single owner and enter at a quiescent
step boundary. The caller handles code review, distribution, rank agreement,
sampling, weight synchronization and the optimizer. All ranks must agree on
the next revision before the next collective.

Checks inspect rank-local parameter identity, layout and storage on CPU or
the current indexed NPU. They permit in-place optimizer updates. Call them
when sharded parameters are back in their resting layout. A check observes
that boundary only. It cannot detect a transient move between checks. The
storage identifier is local to the worker process. No weights are copied.

## Optional diagnostics

- Pass `ChunkedLogprobs(engine, chunk_size=512, temperature=temperature,
  rows_hook=rows.append)` from `torchturbo.engine.rl_debug` as `process_fn`
  for a single call. The supported chunk sizes are 512, 1024 and 2048.
- `torchturbo.engine.rl_replay.PackedReplay` compares a frozen packed batch
  against a single initial 1024-row reference. Use a separate diagnostic
  model, reserve snapshot memory, and call `close()` when done. A failed
  replay invalidates that session.

Live training never starts a replay or schedules a baseline measurement.
