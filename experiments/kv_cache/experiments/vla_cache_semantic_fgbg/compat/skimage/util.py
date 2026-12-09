"""Exact non-overlapping block view used by official VLA-Cache patchify.

The Jetson image lacks scikit-image. The upstream VLA-Cache source only uses
``skimage.util.view_as_blocks`` to divide divisible RGB images into fixed
14x14 patches. This implementation preserves the upstream function's output
axis order and values; it refuses non-divisible shapes exactly as expected.
"""
from __future__ import annotations

import numpy as np


def view_as_blocks(arr_in, block_shape):
    arr = np.asarray(arr_in)
    block_shape = tuple(int(x) for x in block_shape)
    if arr.ndim != len(block_shape):
        raise ValueError("`block_shape` must have the same length as `arr_in.ndim`.")
    if any(n <= 0 for n in block_shape):
        raise ValueError("`block_shape` entries must be positive.")
    if any(size % block for size, block in zip(arr.shape, block_shape)):
        raise ValueError("`block_shape` is not compatible with input array size")
    grid_shape = tuple(size // block for size, block in zip(arr.shape, block_shape))
    interleaved = tuple(x for pair in zip(grid_shape, block_shape) for x in pair)
    reshaped = arr.reshape(interleaved)
    axes = tuple(range(0, 2 * arr.ndim, 2)) + tuple(range(1, 2 * arr.ndim, 2))
    return reshaped.transpose(axes)
