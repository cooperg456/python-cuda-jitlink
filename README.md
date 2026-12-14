# numba-device-callbacks

Run a precompiled CUDA kernel with user specified device functions written in Python.

The kernel is compiled once at build time. At runtime, the Python function is  compiled to LTO-IR with Numba and linked 
into the kernel with nvJitLink, so it is inlined and runs as if written directly in CUDA C++.

## Example

```python
import numpy as np
from numba import cuda

import elementwise

a = np.float32(3.0)

def saxpy(x, y):
    return a * x + y

x = np.full(1 << 20, 1.0, dtype=np.float32)
y = np.full(1 << 20, 2.0, dtype=np.float32)

y = elementwise.apply(x, y, saxpy)  ##  y[i] = saxpy(x[i], y[i])

print("Max error: ", np.max(np.abs(y - 5.0)))
```

## Requirements

- NVIDIA GPU with compute capability 7.5 or newer
- CUDA Toolkit 12 or newer (nvcc and nvJitLink)
- Python 3.10 or newer

numba-cuda, nvcc and nvJitLink must come from the same major CUDA version
(all 12.x or all 13.x). LTO-IR does not link across major versions.

## Install

```
pip install .
```

## License

[Apache 2.0](https://choosealicense.com/licenses/apache-2.0/)
