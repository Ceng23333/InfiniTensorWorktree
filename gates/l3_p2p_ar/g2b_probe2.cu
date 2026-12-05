// Bisect capture-legality of each op type on a given (capturing) stream.
__global__ void addk(const float* in, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = in[i] * 2.0f;
}
extern "C" int probe_kernel_capture(void* stream) {
  hcError_t e = hcGetLastError();  // clear sticky
  float* a; float* out;
  if (hcMalloc(&a, 64) || hcMalloc(&out, 64)) return -1;
  float h[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
  hcMemcpy(a, h, 64, hcMemcpyHostToDevice);
  addk<<<1, 16, 0, (hcStream_t)stream>>>(a, out, 16);   // eager launch first
  if ((e = hcDeviceSynchronize()) != hcSuccess) return -100 + (int)e;
  hcStreamBeginCapture((hcStream_t)stream, hcStreamCaptureModeThreadLocal);
  addk<<<1, 16, 0, (hcStream_t)stream>>>(a, out, 16);   // captured launch
  e = hcGetLastError();
  hcGraph_t graph = nullptr;
  hcStreamEndCapture((hcStream_t)stream, &graph);
  printf("captured-launch lasterr=%d graph=%p\n", (int)e, graph);
  return e != hcSuccess ? (int)e : (graph ? 0 : -5);
}
