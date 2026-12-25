"""Local tensor checks for packed replay. No training collectives."""

from __future__ import annotations

import hashlib
from copy import deepcopy
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset


def replay_device(device: torch.device | None) -> torch.device:
    if device is None or torch.device(device).type == "cpu":
        return torch.device("cpu")
    device = torch.device(device)
    if device.type != "npu" or device.index is None:
        raise ValueError("PackedReplay requires CPU or an explicitly indexed NPU")
    if torch.get_device_module(device).current_device() != device.index:
        raise ValueError("PackedReplay requires the current rank's NPU")
    return device


def _layout(tensor: torch.Tensor) -> tuple:
    if not isinstance(tensor, DTensor):
        return ()
    mesh = tensor.device_mesh
    return mesh.device_type, mesh.mesh_dim_names, mesh.mesh.tolist(), tensor.placements


@torch.no_grad()
def local_tensor(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Return a settled local shard without any redistribution or staging."""
    if isinstance(tensor, DTensor):
        mesh = tensor.device_mesh
        if mesh.device_type != device.type or mesh.get_coordinate() is None:
            raise ValueError("DTensor mesh must include this rank and match the device")
        if not all(type(p) in (Shard, Replicate) for p in tensor.placements):
            raise ValueError("Replay supports only Shard and Replicate placements")
        expected, _ = compute_local_shape_and_global_offset(
            tensor.shape, mesh, tensor.placements
        )
        tensor = tensor.to_local()
        if tensor.shape != expected:
            raise ValueError("DTensor local shape does not match its placement")
    if (
        type(tensor) not in (torch.Tensor, nn.Parameter)
        or tensor.device != device
        or tensor.layout != torch.strided
        or tensor.is_quantized
    ):
        raise ValueError(f"PackedReplay requires plain dense tensors on {device}")
    return tensor


def local_gradient(param: nn.Parameter, device: torch.device) -> torch.Tensor | None:
    grad = param.grad
    if grad is None:
        return None
    if _layout(grad) != _layout(param) or grad.dtype != param.dtype:
        raise ValueError("Replay gradient must match its parameter's layout and dtype")
    return local_tensor(grad, device)


def _storage(tensor: torch.Tensor) -> tuple:
    storage = tensor.untyped_storage()
    return (
        tensor.device, storage.data_ptr(), storage.nbytes(), tensor.storage_offset(),
        tensor.shape, tensor.stride(),
    )


def model_tensors(model: nn.Module) -> dict:
    return {
        **{("parameter", name): p for name, p in model.named_parameters()},
        **{("buffer", name): b for name, b in model.named_buffers()},
    }


def local_model_residency(
    model: nn.Module, device: torch.device | None = None
) -> dict[str, int | str]:
    """Describe actual rank-local storage without copying model contents.

    Logical bytes count distinct tensors. Storage bytes deduplicate shared
    allocations per category and include padding. The schema describes the
    global layout. The storage ID is process-local and is not a weight hash.
    """
    device = replay_device(device)
    schema, identity = hashlib.sha256(), hashlib.sha256()
    logical = {"parameter": 0, "buffer": 0}
    storage = {"parameter": {}, "buffer": {}}
    num_dtensor = grad_bytes = 0
    for (kind, name), tensor in model_tensors(model).items():
        local = local_tensor(tensor, device)
        logical[kind] += local.nbytes
        backing = local.untyped_storage()
        storage[kind][backing.data_ptr()] = backing.nbytes()
        if kind == "parameter":
            num_dtensor += isinstance(tensor, DTensor)
            if tensor.requires_grad:
                grad_bytes += local.nbytes
        spec = (
            kind, name, tensor.shape, tensor.stride(), tensor.dtype,
            tensor.requires_grad, _layout(tensor),
        )
        schema.update(repr(spec).encode())
        identity.update(repr((kind, name, id(tensor), _storage(local))).encode())
    return {
        "device": str(device),
        "local_parameter_bytes": logical["parameter"],
        "local_buffer_bytes": logical["buffer"],
        "local_gradient_bytes": grad_bytes,
        "local_parameter_storage_bytes": sum(storage["parameter"].values()),
        "local_buffer_storage_bytes": sum(storage["buffer"].values()),
        "dtensor_parameters": num_dtensor,
        "schema_id": schema.hexdigest(),
        "storage_id": identity.hexdigest(),
    }


def _copy_bytes(tensor: torch.Tensor) -> int:
    # Tensor deepcopy also walks .grad. Packed inputs and mutable buffers
    # must be standalone values so the preflight accounts for all copies.
    if not tensor.is_leaf or tensor.grad is not None:
        raise ValueError("Replay requires leaf inputs and buffers without attached gradients")
    return tensor.untyped_storage().nbytes()


def _batch_bytes(value: Any, device: torch.device) -> int:
    if isinstance(value, torch.Tensor):
        if isinstance(value, DTensor):
            raise ValueError("Packed inputs must already be local tensors")
        return _copy_bytes(local_tensor(value, device))
    if isinstance(value, dict):
        total = 0
        for key, item in value.items():
            if key == "_packed_batch" and not isinstance(item, dict):
                # The adapter's packed container holds tensors and sequence metadata.
                item = (item.data, item.seqlens, item.metadata)
            total += _batch_bytes(item, device)
        return total
    if isinstance(value, (list, tuple)):
        return sum(_batch_bytes(item, device) for item in value)
    if value is None or isinstance(value, (int, float, str, bytes)):
        return 0
    raise ValueError(f"Unsupported packed input type: {type(value).__name__}")


def snapshot_costs(
    model: nn.Module,
    mb_list: list[dict[str, Any]],
    device: torch.device | None = None,
) -> tuple[int, int, int]:
    """Return setup, per-pass and first-reference tensor bytes."""
    device = replay_device(device)
    setup = working = _batch_bytes(mb_list, device)
    reference = 0
    for (kind, _), tensor in model_tensors(model).items():
        local = local_tensor(tensor, device)
        if device.type == "npu":
            setup += local.nbytes  # Exact local content check.
        if kind == "buffer":
            working += _copy_bytes(local)
        else:
            if tensor.requires_grad:
                # Keep the legacy limit on plain CPU views. For DTensors
                # the reference is a compact local clone, excluding padding.
                size = local.nbytes
                if device.type == "cpu" and not isinstance(tensor, DTensor):
                    size = max(size, local.untyped_storage().nbytes())
                reference += size
            grad = local_gradient(tensor, device)
            if grad is not None and device.type == "npu":
                setup += grad.nbytes
    return setup, working, reference


def replay_snapshot_bytes(
    model: nn.Module,
    mb_list: list[dict[str, Any]],
    device: torch.device | None = None,
) -> int:
    """Bound tensor snapshots before allocating. Excludes runtime workspaces."""
    return sum(snapshot_costs(model, mb_list, device))


def copy_buffers(buffers: list[dict], device: torch.device) -> list[dict]:
    """Isolate shared views and rebuild DTensors from local copies only."""
    memo = {}
    for group in buffers:
        for buf in group.values():
            if not isinstance(buf, DTensor) or id(buf) in memo:
                continue
            local = deepcopy(local_tensor(buf, device), memo)
            memo[id(buf)] = DTensor.from_local(
                local, buf.device_mesh, buf.placements, run_check=False,
                shape=buf.shape, stride=buf.stride(),
            )
    return deepcopy(buffers, memo)


def _raw(tensor: torch.Tensor) -> torch.Tensor:
    # Reinterpret each element as bytes, including scalar and bfloat16 values.
    return tensor.detach().unsqueeze(-1).view(torch.uint8)


def _fingerprint(tensor: torch.Tensor) -> bytes:
    """Hash logical CPU contents without a full contiguous copy."""
    # DLPack shares storage without changing the tensor's resizability.
    data = np.from_dlpack(_raw(tensor))
    digest = hashlib.sha256()
    with np.nditer(
        data,
        flags=["external_loop", "buffered", "zerosize_ok"],
        op_flags=["readonly", "contig"],
        order="C",
        buffersize=1024**2,
    ) as blocks:
        for block in blocks:
            digest.update(block)
    return digest.digest()


def _identity(tensor: torch.Tensor, local: torch.Tensor) -> tuple:
    return (
        id(tensor), tensor._version, local._version, _storage(local),
        tensor.requires_grad, tensor.shape, tensor.dtype, tensor.stride(),
        _layout(tensor),
    )


def capture(tensors: dict, device: torch.device) -> dict:
    """Capture once. Device snapshots stay on the rank's own device."""
    result = {}
    for key, tensor in tensors.items():
        local = local_tensor(tensor, device)
        if device.type == "cpu":
            content = _fingerprint(local)
        else:
            content = _raw(local).clone(memory_format=torch.contiguous_format)
        result[key] = _identity(tensor, local), content
    return result


def unchanged(tensors: dict, saved: dict, device: torch.device) -> bool:
    if tensors.keys() != saved.keys():
        return False
    for key, tensor in tensors.items():
        local = local_tensor(tensor, device)
        identity, content = saved[key]
        if _identity(tensor, local) != identity:
            return False
        if device.type == "cpu":
            if _fingerprint(local) != content:
                return False
        elif not torch.equal(_raw(local), content):
            return False
    return True
