"""Weights as bytes. Plain NumPy arrays, never pickle: pickle could run code on the other side."""
import io

import numpy as np


def pack(array):
    buffer = io.BytesIO()
    np.save(buffer, np.asarray(array), allow_pickle=False)
    return buffer.getvalue()


def unpack(content, dtype, length):
    try:
        array = np.load(io.BytesIO(content), allow_pickle=False)
    except (ValueError, EOFError, OSError) as error:
        raise ValueError("not a NumPy array") from error
    if array.dtype != np.dtype(dtype) or array.shape != (length,):
        raise ValueError(f"expected {length} numbers of type {np.dtype(dtype)}")
    return array
