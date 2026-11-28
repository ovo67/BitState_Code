"""Groupwise symmetric weight-only PTQ with compact checkpoint storage.

All matrices (including embeddings) are quantized. Small vectors and other
floating buffers are stored in FP16; nonfloating buffers retain their dtype.
The reference evaluator dequantizes on load and does not claim integer-kernel
speedups or lower runtime memory use.
"""

import math

import torch


SUPPORTED_BITS = (1, 4, 8, 16)


def _pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    flat = codes.to(torch.uint8).flatten()
    if bits == 8:
        return flat.clone()
    per_byte = 8 // bits
    pad = (-flat.numel()) % per_byte
    if pad:
        flat = torch.cat((flat, flat.new_zeros(pad)))
    chunks = flat.view(-1, per_byte)
    packed = torch.zeros(chunks.shape[0], dtype=torch.uint8)
    for position in range(per_byte):
        packed |= chunks[:, position] << (position * bits)
    return packed


def _unpack_codes(packed: torch.Tensor, bits: int, count: int) -> torch.Tensor:
    if bits == 8:
        return packed[:count].to(torch.int16)
    per_byte = 8 // bits
    pieces = [((packed >> (position * bits)) & ((1 << bits) - 1))
              for position in range(per_byte)]
    return torch.stack(pieces, dim=1).flatten()[:count].to(torch.int16)


def quantize_tensor(weight: torch.Tensor, bits: int, group_size: int = 128) -> dict:
    if bits not in SUPPORTED_BITS:
        raise ValueError(f"weight bits must be one of {SUPPORTED_BITS}")
    if weight.ndim < 2 or not weight.is_floating_point():
        raise ValueError("quantize_tensor expects a floating matrix")
    if group_size < 1:
        raise ValueError("group_size must be positive")
    shape = tuple(weight.shape)
    if bits == 16:
        return {"kind": "fp16", "shape": shape, "data": weight.detach().cpu().half()}
    # Groups follow the last dimension, independently for each leading row.
    matrix = weight.detach().float().cpu().reshape(-1, shape[-1])
    columns = matrix.shape[1]
    groups = math.ceil(columns / group_size)
    padded = torch.zeros(matrix.shape[0], groups * group_size, dtype=torch.float32)
    padded[:, :columns] = matrix
    values = padded.view(matrix.shape[0], groups, group_size)
    if bits == 1:
        counts = torch.full((groups,), group_size, dtype=torch.float32)
        counts[-1] = columns - (groups - 1) * group_size
        scales = (values.abs().sum(dim=-1) / counts).clamp_min(1e-8)
        codes = (values >= 0).to(torch.uint8)
    else:
        maximum = (1 << (bits - 1)) - 1
        scales = (values.abs().amax(dim=-1) / maximum).clamp_min(1e-8)
        signed = (values / scales[..., None]).round().clamp(-maximum, maximum)
        codes = (signed + maximum).to(torch.uint8)
    return {
        "kind": "groupwise_symmetric", "bits": bits, "shape": shape,
        "group_size": group_size, "scales": scales.half(),
        "packed": _pack_codes(codes, bits),
    }


def dequantize_tensor(record: dict) -> torch.Tensor:
    if record["kind"] == "fp16":
        return record["data"].float()
    if record["kind"] != "groupwise_symmetric":
        raise ValueError("unrecognized quantized tensor record")
    shape = tuple(record["shape"])
    bits = record["bits"]
    group_size = record["group_size"]
    rows = math.prod(shape[:-1])
    groups = math.ceil(shape[-1] / group_size)
    count = rows * groups * group_size
    codes = _unpack_codes(record["packed"], bits, count).view(rows, groups, group_size)
    signed = codes * 2 - 1 if bits == 1 else codes - ((1 << (bits - 1)) - 1)
    values = signed.float() * record["scales"].float()[..., None]
    return values.view(rows, groups * group_size)[:, :shape[-1]].reshape(shape)


def quantize_state_dict(state: dict, bits: int, group_size: int = 128) -> dict:
    result = {}
    seen_storage = {}
    for name, value in state.items():
        tensor = value.detach().cpu()
        storage = (tensor.untyped_storage().data_ptr(), tensor.storage_offset(), tuple(tensor.shape),
                   tuple(tensor.stride()))
        if storage in seen_storage:
            result[name] = {"kind": "alias", "target": seen_storage[storage]}
        elif tensor.is_floating_point() and tensor.ndim >= 2:
            seen_storage[storage] = name
            result[name] = quantize_tensor(tensor, bits, group_size)
        else:
            seen_storage[storage] = name
            result[name] = {"kind": "plain", "data": (
                tensor.half() if tensor.is_floating_point() else tensor.clone()
            )}
    return result


def dequantize_state_dict(state: dict) -> dict:
    result = {}
    for name, record in state.items():
        kind = record["kind"]
        if kind == "alias":
            result[name] = result[record["target"]]
        elif kind == "plain":
            result[name] = record["data"].float() if record["data"].is_floating_point() else record["data"]
        else:
            result[name] = dequantize_tensor(record)
    return result


def payload_bytes(state: dict) -> int:
    """Tensor payload bytes, excluding Python/torch serialization metadata."""
    return sum(value.numel() * value.element_size()
               for record in state.values()
               for value in record.values() if isinstance(value, torch.Tensor))
