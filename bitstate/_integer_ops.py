"""Exact integer products for BitState's binary weights and signed states."""

import torch
from torch import Tensor

from ._triton import triton_bipolar_matmul, triton_signed_integer_bipolar_matmul


def batched_operands(left, right):
    if left.ndim < 2 or right.ndim < 2 or left.shape[-1] != right.shape[-2]:
        raise ValueError("Incompatible matrix shapes")
    if left.device != right.device or right.dtype != torch.bool:
        raise ValueError("Operands must share a device and the weights must be boolean")
    batch = torch.broadcast_shapes(left.shape[:-2], right.shape[:-2])
    rows, contraction = left.shape[-2:]
    columns = right.shape[-1]
    left = left.expand(*batch, rows, contraction).reshape(-1, rows, contraction)
    right = right.expand(*batch, contraction, columns).reshape(-1, contraction, columns)
    return left, right, (*batch, rows, columns)


def bipolar_binary_matmul(left: Tensor, right: Tensor) -> Tensor:
    """Product of boolean matrices interpreted as {-1, +1}."""
    if left.dtype != torch.bool:
        raise ValueError("Binary inputs must be boolean")
    left_batched, right_batched, shape = batched_operands(left, right)
    result = triton_bipolar_matmul(left_batched, right_batched)
    if result is not None:
        return result.reshape(shape)
    return signed_integer_bipolar_matmul(2 * left.to(torch.int32) - 1, right)


def signed_integer_bipolar_matmul(left: Tensor, right: Tensor) -> Tensor:
    """Product of signed [-127, 127] activations and bipolar boolean weights."""
    if left.dtype != torch.int32:
        raise ValueError("Signed state inputs must be int32")
    left, right, shape = batched_operands(left, right)
    result = triton_signed_integer_bipolar_matmul(left, right)
    if result is None:
        states = left.clamp(-127, 127)
        weights = 2 * right.to(torch.int32) - 1
        if left.device.type == "cpu":
            result = states @ weights
        else:
            # Keep the integer fallback's broadcast temporary bounded by column tiles.
            result = torch.cat([
                (states.unsqueeze(-1) * tile[:, None]).sum(dim=-2, dtype=torch.int32)
                for tile in weights.split(16, dim=-1)
            ], dim=-1)
    return result.reshape(shape)
