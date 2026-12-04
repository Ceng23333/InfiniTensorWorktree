// Probe: can a kernel on GPU A deref a pointer to GPU B memory (via IPC-opened mapping)?
__global__ void read_peer(const float* peer, float* out) { out[0] = peer[0]; out[1] = peer[1]; }
extern "C" int probe_read(const float* peer, float* out, void* stream) {
  read_peer<<<1, 1, 0, (hcStream_t)stream>>>(peer, out);
  return (int)hcDeviceSynchronize();
}
