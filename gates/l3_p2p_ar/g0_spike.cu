// G0 build spike: prove xmake-free cucc build of a kernel that includes
// MetaX's vllm_custom_all_reduce.cuh (lever-3 prerequisite).
#include <hcflashinfer/comm/vllm_custom_all_reduce.cuh>

__global__ void add_kernel(const float* a, const float* b, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = a[i] + b[i];
}

extern "C" int spike_add(const float* a, const float* b, float* out, int n,
                         void* stream) {
  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  add_kernel<<<blocks, threads, 0, (hcStream_t)stream>>>(a, b, out, n);
  return (int)hcGetLastError();
}
