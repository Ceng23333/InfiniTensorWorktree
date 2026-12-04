// G1: minimal C wrapper around MetaX vllm_custom_all_reduce.cuh (lever 3).
#include <hcflashinfer/comm/vllm_custom_all_reduce.cuh>
#include <cstdint>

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
