"""Đọc preds.pkl (pickle chứa torch.Tensor, định dạng lưu cũ của torch) mà KHÔNG cần cài torch.

Tensor -> numpy.ndarray. Chỉ hỗ trợ tensor CPU trên storage kiểu cũ (_load_from_bytes), đủ cho preds.pkl của mmdet_test.
Dùng: from torchless_pkl import load; preds = load('preds.pkl')
"""
from __future__ import annotations

import io
import pickle
import struct
from typing import Any

import numpy as np

_DT = {'FloatStorage': np.float32, 'DoubleStorage': np.float64, 'HalfStorage': np.float16, 'LongStorage': np.int64,
       'IntStorage': np.int32, 'ShortStorage': np.int16, 'CharStorage': np.int8, 'ByteStorage': np.uint8,
       'BoolStorage': np.bool_, 'BFloat16Storage': np.uint16}


class _StorageType:
    def __init__(self, name: str):
        self.dtype = np.dtype(_DT[name])


def _load_storage(b: bytes) -> np.ndarray:
    """Định dạng torch.save cũ: magic, protocol, sys_info, pickle chính (persistent_id), danh sách key, dữ liệu thô."""
    f = io.BytesIO(b)
    for _ in range(3):
        pickle.load(f)
    meta: dict[str, tuple[np.dtype, int]] = {}

    class P(pickle.Unpickler):
        def find_class(self, mod: str, name: str) -> Any:
            if mod == 'torch' and name in _DT:
                return _StorageType(name)
            return super().find_class(mod, name)

        def persistent_load(self, pid: Any) -> Any:
            _, st, key, _loc, numel = pid[:5]
            meta[key] = (st.dtype, numel)
            return key

    root_key = P(f).load()
    keys = pickle.load(f)
    data = {}
    for k in keys:
        (n,) = struct.unpack('<q', f.read(8))
        dt = meta[k][0]
        data[k] = np.frombuffer(f.read(n * dt.itemsize), dtype=dt)
    return data[root_key]


def _rebuild(storage: np.ndarray, offset: int, size: tuple, stride: tuple, *_: Any) -> np.ndarray:
    if not size:
        return storage[offset].copy()
    it = storage.itemsize
    return np.lib.stride_tricks.as_strided(storage[offset:], shape=size, strides=[s * it for s in stride]).copy()


class _U(pickle.Unpickler):
    def find_class(self, mod: str, name: str) -> Any:
        if (mod, name) == ('torch.storage', '_load_from_bytes'):
            return _load_storage
        if (mod, name) == ('torch._utils', '_rebuild_tensor_v2'):
            return _rebuild
        return super().find_class(mod, name)


def load(path: str) -> Any:
    with open(path, 'rb') as f:
        return _U(f).load()
