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

// Signature bisect: same tail args as g2_reduce_slots.
__global__ void tsum8(const float* s0, const float* s1, const float* s2, const float* s3,
                      const float* s4, const float* s5, const float* s6, const float* s7,
                      float* out, int n, int W) {
  float acc = s0[0] + s1[0];
  if (W > 2) acc += s2[0];
  if (W > 3) acc += s3[0];
  if (W > 4) acc += s4[0];
  if (W > 5) acc += s5[0];
  if (W > 6) acc += s6[0];
  if (W > 7) acc += s7[0];
  out[0] = acc;
}
extern "C" int ptsum8(void* p0, void* p1, void* out, int n, int W, void* stream) {
  tsum8<<<1, 1, 0, (hcStream_t)stream>>>((const float*)p0, (const float*)p1, (const float*)p0, (const float*)p0,
                                         (const float*)p0, (const float*)p0, (const float*)p0, (const float*)p0, (float*)out, n, W);
  return (int)hcGetLastError() | (int)hcDeviceSynchronize();
}
