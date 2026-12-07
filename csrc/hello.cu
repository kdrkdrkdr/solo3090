// cubin 로드 경로 확인용: x[i] = x[i] * a + 1
extern "C" __global__ void axpy1(float* x, float a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i] * a + 1.0f;
}
