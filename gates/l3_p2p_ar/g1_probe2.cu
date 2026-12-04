// Probe 2: kernel on GPU A writes into GPU B's memory (barrier pattern), GPU B reads it back.
__global__ void write_peer(volatile float* peer) { peer[0] = 42.0f; }
extern "C" int probe_write(void* peer_ptr, void* stream) {
  write_peer<<<1, 1, 0, (hcStream_t)stream>>>((volatile float*)peer_ptr);
  int rc = (int)hcGetLastError();
  rc |= (int)hcDeviceSynchronize();
  return rc;
}
