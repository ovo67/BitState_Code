"""CUDA integer kernels for BitState matrix products.

This module is deliberately optional.  CUDA builds distributed with modern
PyTorch normally include Triton; callers retain a pure-PyTorch integer
fallback when it is unavailable.  The kernel loads boolean values as int8 and
uses an int32 accumulator, so no floating-point instruction is part of the
binary model forward.
"""

from typing import Optional

import torch
from torch import Tensor

try:  # pragma: no cover - availability depends on the PyTorch installation.
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
except ImportError:  # pragma: no cover
    triton = None
    tl = None
    libdevice = None


if triton is not None:

    @triton.jit
    def _signed_integer_bipolar_matmul_kernel(
        left_pointer,
        right_pointer,
        output_pointer,
        rows,
        columns,
        contraction: tl.constexpr,
        left_batch_stride,
        left_row_stride,
        left_contraction_stride,
        right_batch_stride,
        right_contraction_stride,
        right_column_stride,
        output_batch_stride,
        output_row_stride,
        output_column_stride,
        BLOCK_ROWS: tl.constexpr,
        BLOCK_COLUMNS: tl.constexpr,
        BLOCK_CONTRACTION: tl.constexpr,
    ):
        """Clipped signed-int activations times bipolar boolean weights."""
        batch_index = tl.program_id(0)
        row_block = tl.program_id(1)
        column_block = tl.program_id(2)
        row_offsets = row_block * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        column_offsets = (
            column_block * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
        )
        contraction_offsets = tl.arange(0, BLOCK_CONTRACTION)
        accumulator = tl.zeros((BLOCK_ROWS, BLOCK_COLUMNS), dtype=tl.int32)

        for start in range(0, tl.cdiv(contraction, BLOCK_CONTRACTION)):
            current = start * BLOCK_CONTRACTION + contraction_offsets
            left_mask = (
                (row_offsets[:, None] < rows)
                & (current[None, :] < contraction)
            )
            right_mask = (
                (current[:, None] < contraction)
                & (column_offsets[None, :] < columns)
            )
            left_offsets = (
                batch_index * left_batch_stride
                + row_offsets[:, None] * left_row_stride
                + current[None, :] * left_contraction_stride
            )
            right_offsets = (
                batch_index * right_batch_stride
                + current[:, None] * right_contraction_stride
                + column_offsets[None, :] * right_column_stride
            )
            left_values = tl.load(
                left_pointer + left_offsets, mask=left_mask, other=0,
            ).to(tl.int32)
            left_values = tl.minimum(
                tl.maximum(left_values, -127), 127,
            )
            right_bits = tl.load(
                right_pointer + right_offsets, mask=right_mask, other=0,
            ).to(tl.int8)
            right_values = tl.where(right_mask, 2 * right_bits - 1, 0).to(tl.int8)
            accumulator += tl.dot(left_values.to(tl.int8), right_values)

        output_offsets = (
            batch_index * output_batch_stride
            + row_offsets[:, None] * output_row_stride
            + column_offsets[None, :] * output_column_stride
        )
        tl.store(
            output_pointer + output_offsets,
            accumulator,
            mask=(row_offsets[:, None] < rows)
            & (column_offsets[None, :] < columns),
        )

    @triton.jit
    def _bipolar_binary_matmul_kernel(
        left_pointer,
        right_pointer,
        output_pointer,
        rows,
        columns,
        contraction: tl.constexpr,
        left_batch_stride,
        left_row_stride,
        left_contraction_stride,
        right_batch_stride,
        right_contraction_stride,
        right_column_stride,
        output_batch_stride,
        output_row_stride,
        output_column_stride,
        BLOCK_ROWS: tl.constexpr,
        BLOCK_COLUMNS: tl.constexpr,
        BLOCK_CONTRACTION: tl.constexpr,
    ):
        """XNOR/popcount bipolar product without separate row/column sums."""
        batch_index = tl.program_id(0)
        row_block = tl.program_id(1)
        column_block = tl.program_id(2)
        row_offsets = row_block * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        column_offsets = (
            column_block * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
        )
        contraction_offsets = tl.arange(0, BLOCK_CONTRACTION)
        matches = tl.zeros((BLOCK_ROWS, BLOCK_COLUMNS), dtype=tl.int32)

        for start in range(0, tl.cdiv(contraction, BLOCK_CONTRACTION)):
            current = start * BLOCK_CONTRACTION + contraction_offsets
            left_offsets = (
                batch_index * left_batch_stride
                + row_offsets[:, None] * left_row_stride
                + current[None, :] * left_contraction_stride
            )
            right_offsets = (
                batch_index * right_batch_stride
                + current[:, None] * right_contraction_stride
                + column_offsets[None, :] * right_column_stride
            )
            left_values = tl.load(
                left_pointer + left_offsets,
                mask=(row_offsets[:, None] < rows)
                & (current[None, :] < contraction),
                other=0,
            ).to(tl.int32)
            right_values = tl.load(
                right_pointer + right_offsets,
                mask=(current[:, None] < contraction)
                & (column_offsets[None, :] < columns),
                other=0,
            ).to(tl.int32)
            bit_weights = (1 << contraction_offsets).to(tl.int32)
            left_packed = tl.sum(
                left_values * bit_weights[None, :], axis=1
            )
            right_packed = tl.sum(
                right_values * bit_weights[:, None], axis=0
            )
            valid_bit_mask = tl.sum(
                (current < contraction).to(tl.int32) * bit_weights,
                axis=0,
            )
            matches += libdevice.popc(
                (~(left_packed[:, None] ^ right_packed[None, :]))
                & valid_bit_mask
            )

        output_offsets = (
            batch_index * output_batch_stride
            + row_offsets[:, None] * output_row_stride
            + column_offsets[None, :] * output_column_stride
        )
        tl.store(
            output_pointer + output_offsets,
            2 * matches - contraction,
            mask=(row_offsets[:, None] < rows)
            & (column_offsets[None, :] < columns),
        )


def triton_bipolar_matmul(left: Tensor, right: Tensor) -> Optional[Tensor]:
    """Return a fused batched bipolar product, or ``None`` without Triton."""
    if triton is None or left.device.type != "cuda":
        return None
    if left.ndim != 3 or right.ndim != 3:
        raise ValueError("Triton bipolar matmul expects rank-three inputs")
    if left.shape[0] != right.shape[0] or left.shape[2] != right.shape[1]:
        raise ValueError("Triton bipolar matmul received incompatible shapes")
    batch, rows, contraction = left.shape
    columns = right.shape[2]
    output = torch.empty(
        (batch, rows, columns), dtype=torch.int32, device=left.device
    )
    block_rows = 32
    block_columns = 32
    block_contraction = 32
    grid = (
        batch,
        triton.cdiv(rows, block_rows),
        triton.cdiv(columns, block_columns),
    )
    _bipolar_binary_matmul_kernel[grid](
        left,
        right,
        output,
        rows,
        columns,
        contraction,
        left.stride(0),
        left.stride(1),
        left.stride(2),
        right.stride(0),
        right.stride(1),
        right.stride(2),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        BLOCK_ROWS=block_rows,
        BLOCK_COLUMNS=block_columns,
        BLOCK_CONTRACTION=block_contraction,
        num_warps=4,
    )
    return output


def triton_signed_integer_bipolar_matmul(
    left: Tensor, right: Tensor,
) -> Optional[Tensor]:
    """Return integer x bipolar product, or ``None``."""
    if triton is None or left.device.type != "cuda":
        return None
    if left.ndim != 3 or right.ndim != 3:
        raise ValueError("Triton signed integer matmul expects rank-three inputs")
    if left.shape[0] != right.shape[0] or left.shape[2] != right.shape[1]:
        raise ValueError("Triton signed integer matmul received incompatible shapes")
    if left.dtype != torch.int32:
        raise ValueError("Triton signed integer matmul received invalid left dtype")
    if right.dtype != torch.bool:
        raise ValueError("Triton signed integer matmul received invalid weight dtype")
    batch, rows, contraction = left.shape
    columns = right.shape[2]
    output = torch.empty(
        (batch, rows, columns), dtype=torch.int32, device=left.device,
    )
    block_rows = 16
    block_columns = 32
    block_contraction = 32
    grid = (
        batch,
        triton.cdiv(rows, block_rows),
        triton.cdiv(columns, block_columns),
    )
    _signed_integer_bipolar_matmul_kernel[grid](
        left,
        right,
        output,
        rows,
        columns,
        contraction,
        left.stride(0),
        left.stride(1),
        left.stride(2),
        right.stride(0),
        right.stride(1),
        right.stride(2),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        BLOCK_ROWS=block_rows,
        BLOCK_COLUMNS=block_columns,
        BLOCK_CONTRACTION=block_contraction,
        num_warps=4,
    )
    return output
