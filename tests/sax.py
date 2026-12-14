import numpy as np
from numba import cuda

import elementwise

a = np.float32(3.0)

def saxpy(x, y):
    return a * x + y

x = np.full(1 << 20, 1.0, dtype=np.float32)
y = np.full(1 << 20, 2.0, dtype=np.float32)

y = elementwise.apply(x, y, saxpy)

print("Max error: ", np.max(np.abs(y - 5.0)))
