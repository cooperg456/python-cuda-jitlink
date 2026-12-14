from functools import cache

from numba import float32
from numba import cuda

from . import _elementwise

@cache
def _compile(fn):
    lto_ir, _ = cuda.compile_for_current_device(fn, float32(float32, float32),
                                                abi_info={"abi_name": "elementwise_op"},
                                                output="ltoir", forceinline=True)
    return lto_ir

def apply(x, y, fn):
    return _elementwise.apply(_compile(fn), x, y)
