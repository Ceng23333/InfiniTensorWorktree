// Probe 5: kernel on dev B reads a pointer allocated (a) by torch on dev A, (b) by wrapper cudaMalloc on dev A.
__global__ void sum2(const float* a, const float* b, float* out) { out[0] = a[0] + b[0]; }
extern "C" int probe5(void* pa, void* pb, void* out, void* stream) {
  sum2<<<1, 1, 0, (hcStream_t)stream>>>((const float*)pa, (const float*)pb, (float*)out);
  return (int)hcGetLastError() | (int)hcDeviceSynchronize();
}
extern "C" int probe5_alloc(int dev, size_t bytes, void** out) {
  if (hcSetDevice(dev) != hcSuccess) return -1;
  return (int)hcMalloc(out, bytes);
}
