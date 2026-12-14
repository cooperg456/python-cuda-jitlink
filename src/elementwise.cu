extern "C" {
    __device__
    float elementwise_op(float x, float y);

    __global__
    void elementwise_kernel(int n, float* x, float* y) {
        int index = blockIdx.x * blockDim.x + threadIdx.x;
        int stride = blockDim.x * gridDim.x;
        for (int i = index; i < n; i += stride)
            y[i] = elementwise_op(x[i], y[i]);
    }
}
