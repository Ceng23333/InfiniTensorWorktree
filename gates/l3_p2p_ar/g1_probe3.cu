// Probe 3: three write mechanisms into peer memory from a kernel on another GPU.
__global__ void write_plain(float* peer) { peer[0] = 11.0f; }
__global__ void write_atomic(unsigned int* peer) { atomicExch(peer + 4, 22u); }
__global__ void write_st_global(float* peer) { __stcg(peer, 33.0f); }
extern "C" int probe3(void* peer_ptr, void* stream) {
  write_plain<<<1,1,0,(hcStream_t)stream>>>((float*)peer_ptr);
  write_atomic<<<1,1,0,(hcStream_t)stream>>>((unsigned int*)peer_ptr);
  write_st_global<<<1,1,0,(hcStream_t)stream>>>((float*)peer_ptr);
  int rc = (int)hcGetLastError();
  return rc | (int)hcDeviceSynchronize();
}
extern "C" int probe_memcpy(int dst_dev, void* dst, int src_dev, void* src, size_t bytes, void* stream) {
  return (int)hcMemcpyAsync(dst, src, bytes, hcMemcpyDeviceToDevice, (hcStream_t)stream);
}
