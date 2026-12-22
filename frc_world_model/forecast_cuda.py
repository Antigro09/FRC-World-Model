"""Single-owner CUDA graph for the fixed kit-model-2 FP32 mean ensemble."""

import ctypes as c
import threading
import weakref
from pathlib import Path

import numpy as np


class CudaRollout:
    def __init__(self, library, weights):
        api = c.CDLL(str(Path(library).resolve(strict=True)))
        ptr, size = c.c_void_p, c.c_size_t
        api.forecast_open.argtypes = [c.POINTER(ptr), ptr, size]
        api.forecast_open.restype = c.c_char_p
        api.forecast_step.argtypes = [ptr, ptr, size, ptr, size]
        api.forecast_step.restype = c.c_char_p
        api.forecast_close.argtypes = [ptr]
        api.forecast_close.restype = None
        self.api = api
        self.handle = ptr()
        self.lock = threading.Lock()
        self.input = np.empty(2 * (16 * 6 + 16 * 3 + 8 * 3), np.float32)
        self.states, self.actions, self.future = (
            self.input[:192].reshape(2, 16, 6),
            self.input[192:288].reshape(2, 16, 3),
            self.input[288:].reshape(2, 8, 3),
        )
        blob = weights.read_bytes()
        error = api.forecast_open(c.byref(self.handle), blob, len(blob))
        if error:
            raise RuntimeError(error.decode())
        self._cleanup = weakref.finalize(self, api.forecast_close, self.handle)

    def __call__(self, states, actions, future):
        out = np.empty((3, 2, 8, 6), np.float32)
        with self.lock:
            self.states[:] = states
            self.actions[:] = actions
            self.future[:] = future
            error = self.api.forecast_step(
                self.handle,
                self.input.ctypes.data,
                self.input.nbytes,
                out.ctypes.data,
                out.nbytes,
            )
            if error:
                raise RuntimeError(error.decode())
        return out
