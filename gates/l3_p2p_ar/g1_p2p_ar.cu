// G1: minimal C wrapper around MetaX vllm_custom_all_reduce.cuh (lever 3).
#include <hcflashinfer/comm/vllm_custom_all_reduce.cuh>
#include <cstdint>
#include <stdio.h>
#include <stdlib.h>

using namespace vllm;

extern "C" {

int g1_set_device(int dev) { return (int)cudaSetDevice(dev); }

int g1_malloc(int dev, size_t bytes, void** out) {
  cudaError_t e = cudaSetDevice(dev);
  if (e != cudaSuccess) return (int)e;
  e = cudaMalloc(out, bytes);
  return (int)e;
}

int g1_memset(int dev, void* ptr, int val, size_t bytes) {
  cudaError_t e = cudaSetDevice(dev);
  if (e != cudaSuccess) return (int)e;
  return (int)cudaMemset(ptr, val, bytes);
}

int g1_ipc_handle(int dev, void* ptr, uint8_t* out80) {
  cudaError_t e = cudaSetDevice(dev);
  if (e != cudaSuccess) return (int)e;
  e = cudaIpcGetMemHandle((cudaIpcMemHandle_t*)out80, ptr);
  return (int)e;
}

int g1_open_handle(int dev, const uint8_t* h80, void** out) {
  cudaError_t e = cudaSetDevice(dev);
  if (e != cudaSuccess) return (int)e;
  e = cudaIpcOpenMemHandle(out, *((const cudaIpcMemHandle_t*)h80),
                           cudaIpcMemLazyEnablePeerAccess);
  return (int)e;
}

int g1_enable_peer(int dev, int peer) {
  cudaError_t e = cudaSetDevice(dev);
  if (e != cudaSuccess) return (int)e;
  e = cudaDeviceEnablePeerAccess(peer, 0);
  return (int)e;  // peerAccessAlreadyEnabled(504?) is treated as success by caller
}

void* g1_init(void** signals, void* rank_data, size_t rank_data_sz, int rank, int world) {
  try {
    return (void*)new CustomAllreduce((Signal**)signals, rank_data, rank_data_sz,
                                      rank, world, true);
  } catch (...) { return nullptr; }
}

int g1_register(void* ca_, void** ptrs) {
  auto* ca = (CustomAllreduce*)ca_;
  try { ca->register_buffer(ptrs); return 0; } catch (...) { return -100; }
}

// f32 allreduce of a registered buffer (eager path).
int g1_allreduce_f32(void* ca_, void* stream, void* in, void* out, int size) {
  auto* ca = (CustomAllreduce*)ca_;
  try {
    ca->allreduce<float>((cudaStream_t)stream, (float*)in, (float*)out, size, 36);
    return 0;
  } catch (...) { return -101; }
}

// bf16 allreduce (decode path).
int g1_allreduce_bf16(void* ca_, void* stream, void* in, void* out, int size) {
  auto* ca = (CustomAllreduce*)ca_;
  try {
    ca->allreduce<nv_bfloat16>((cudaStream_t)stream, (nv_bfloat16*)in, (nv_bfloat16*)out, size, 36);
    return 0;
  } catch (...) { return -101; }
}

int g1_sync(int dev) {
  cudaError_t e = cudaSetDevice(dev);
  if (e != cudaSuccess) return (int)e;
  return (int)cudaDeviceSynchronize();
}

}  // extern "C"

extern "C" {
// ---- MEAR additions (v2 redesign) ----
// Slot pointers passed directly as args (fixed for process lifetime => graph-capture safe).
__global__ void g2_reduce_slots(const float* s0, const float* s1, const float* s2, const float* s3,
                                const float* s4, const float* s5, const float* s6, const float* s7,
                                float* out, int n, int W) {
  // PLATFORM RULE (G1 findings): remote pointers must be used DIRECTLY - loading them from a
  // local pointer array breaks the ATU translation (reads return 0). Fully unrolled below.
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    float acc = s0[i] + s1[i];
    if (W > 2) acc += s2[i];
    if (W > 3) acc += s3[i];
    if (W > 4) acc += s4[i];
    if (W > 5) acc += s5[i];
    if (W > 6) acc += s6[i];
    if (W > 7) acc += s7[i];
    out[i] = acc;  // fixed ascending order: bitwise-deterministic
  }
}

int g2_reduce(void* slots_dev_array, void* out, int n, int W, void* stream) {
  // slots_dev_array is an int64[8] host array of device pointers (unused slots = 0).
  unsigned long long ps[8];
  ps[0] = ((unsigned long long*)slots_dev_array)[0];
  // PLATFORM RULE: unused slots must still receive a VALID pointer - the compiler speculates
  // the guarded loads, and a null arg faults with XNACK/ATU.
  for (int i = 1; i < 8; i++) {
    unsigned long long v = (i < W) ? ((unsigned long long*)slots_dev_array)[i] : ps[0];
    ps[i] = v;
  }
  if (getenv("G2_ARG_DEBUG")) { fprintf(stderr, "g2_reduce args:"); for (int q = 0; q < 3; q++) fprintf(stderr, " s%d=%llx", q, (unsigned long long)ps[q]); fprintf(stderr, " out=%p n=%d W=%d; ", out, n, W); }
  g2_reduce_slots<<<1, 64, 0, (cudaStream_t)stream>>>(
      (const float*)ps[0], (const float*)ps[1], (const float*)ps[2], (const float*)ps[3],
      (const float*)ps[4], (const float*)ps[5], (const float*)ps[6], (const float*)ps[7],
      (float*)out, n, W);
  int rc = (int)cudaGetLastError();
  return rc | (int)cudaDeviceSynchronize();
}

void* g1_ev_create(int dev) {
  if (cudaSetDevice(dev) != cudaSuccess) return nullptr;
  cudaEvent_t ev;
  if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) return nullptr;
  return (void*)ev;
}

int g1_ev_record(void* ev, void* stream) {
  return (int)cudaEventRecord((cudaEvent_t)ev, (cudaStream_t)stream);
}

int g1_ev_wait(void* ev, void* stream) {
  return (int)cudaStreamWaitEvent((cudaStream_t)stream, (cudaEvent_t)ev, 0);
}

int g1_memcpy_peer(void* dst, void* src, size_t bytes, void* stream) {
  return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, (cudaStream_t)stream);
}

}  // extern "C"
