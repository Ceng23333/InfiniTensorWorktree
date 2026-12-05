// MEAR reduce kernels (lever 3 v2). Built standalone with cucc; dlopened by the engine.
// Platform rules: slot pointers passed as direct args (unrolled use); no null args ever.
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

template <typename T>
__global__ void reduce8(const T* s0, const T* s1, const T* s2, const T* s3,
                        const T* s4, const T* s5, const T* s6, const T* s7,
                        T* out, int n, int W) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;
  for (; i < n; i += stride) {
    float acc = 0.0f;  // fixed ascending-rank order => bitwise-deterministic across ranks
    acc += (float)s0[i];
    acc += (float)s1[i];
    if (W > 2) acc += (float)s2[i];
    if (W > 3) acc += (float)s3[i];
    if (W > 4) acc += (float)s4[i];
    if (W > 5) acc += (float)s5[i];
    if (W > 6) acc += (float)s6[i];
    if (W > 7) acc += (float)s7[i];
    out[i] = (T)acc;
  }
}

template <typename T>
static void launch(const void* const* p, void* out, int n, int W, void* stream) {
  reduce8<T><<<8, 256, 0, (hcStream_t)stream>>>(
      (const T*)p[0], (const T*)p[1], (const T*)p[2], (const T*)p[3],
      (const T*)p[4], (const T*)p[5], (const T*)p[6], (const T*)p[7],
      (T*)out, n, W);
}

extern "C" int mear_reduce(void* out, const void* ptrs, int n, int W, int dtype_code, void* stream) {
  const void** p = (const void**)ptrs;
  switch (dtype_code) {
    case 0: launch<float>(p, out, n, W, stream); break;
    case 1: launch<__half>(p, out, n, W, stream); break;
    case 2: launch<__nv_bfloat16>(p, out, n, W, stream); break;
    default: return -1;
  }
  cudaStreamCaptureStatus cap;
  if (hcStreamIsCapturing((hcStream_t)stream, &cap) == hcSuccess && cap != hcStreamCaptureStatusNone) {
    return (int)hcGetLastError();  // no device sync while capturing (illegal during capture)
  }
  return (int)hcGetLastError() | (int)hcDeviceSynchronize();
}
