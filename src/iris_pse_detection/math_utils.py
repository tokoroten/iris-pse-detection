# Copyright (c) 2026 iris_pse_detection contributors
# SPDX-License-Identifier: MIT
#
# Based on IRIS by Electronic Arts Inc.
# https://github.com/electronicarts/IRIS

"""Order statistics used by pattern detection (port of C++ ``MathUtils.h``).

The C++ helpers use ``std::nth_element``; the values they return are order
statistics, so a sort gives the same results.
"""

import numpy as np

F32 = np.float32


def partitions_first_and_max(values: np.ndarray | list, p: int) -> list[np.float32]:
    """``MathUtils::getPartitionsFirstElementsandMax``.

    Returns ``p + 1`` values: the first element of each of ``p`` equal
    partitions of the sorted values, then the element at
    ``partition_size * p - 1``. That last one is the maximum only when the
    size is a multiple of ``p``, exactly as in C++.
    """
    out = [F32(0)] * (p + 1)
    flat = np.asarray(values, dtype=np.float32).ravel()
    if flat.size == 0 or p <= 0:
        return out
    size = flat.size // p
    if size == 0:
        return out
    ordered = np.sort(flat)
    for i in range(p):
        out[i] = ordered[size * i]
    out[p] = ordered[size * p - 1]
    return out


def median(values: np.ndarray | list) -> np.float32:
    """``MathUtils::getMedian``: the element at index ``n / 2`` once sorted."""
    flat = np.asarray(values, dtype=np.float32).ravel()
    k = flat.size // 2
    return np.partition(flat, k)[k]


def remove_zeros(values: np.ndarray) -> np.ndarray:
    """``MathUtils::removeZeros``: non-zero values in row-major order."""
    flat = np.asarray(values).ravel()
    return flat[flat != 0]


def elements_in_range(
    values: np.ndarray, low: float | np.floating, high: float | np.floating
) -> np.ndarray:
    """``MathUtils::getElementsInRange``: values strictly between the bounds.

    The C++ version collects them in parallel, so their order is undefined;
    callers only use order-independent results.
    """
    flat = np.asarray(values, dtype=np.float32).ravel()
    return flat[(flat > F32(low)) & (flat < F32(high))]
