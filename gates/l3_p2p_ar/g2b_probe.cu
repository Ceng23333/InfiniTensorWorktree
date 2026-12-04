// Probe: capture a device graph on the DEFAULT stream (stream 0), instantiate, replay, verify.
#include <stdio.h>
__global__ void addk(const float* in, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = in[i] * 2.0f;
}
extern "C" int probe_capture_default(int dev, int mode, int nreplay, float* host_out) {
  hcSetDevice(dev);
  float* a; float* b; float* out;
  if (hcMalloc(&a, 64) || hcMalloc(&b, 64) || hcMalloc(&out, 64)) return -1;
  float h[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
  if (hcMemcpy(a, h, 64, hcMemcpyHostToDevice)) return -2;
  hcStream_t s = (hcStream_t)0;
  hcError_t e = hcStreamBeginCapture(s, (hcStreamCaptureMode)mode);
  if (e != hcSuccess) { printf("begin_capture rc=%d\n", (int)e); return (int)e - 100; }
  hcMemcpyAsync(b, a, 64, hcMemcpyDeviceToDevice, s);
  addk<<<2, 8, 0, s>>>(b, out, 16);
  hcGraph_t graph = nullptr;
  e = hcStreamEndCapture(s, &graph);
  if (e != hcSuccess || !graph) { printf("end_capture rc=%d graph=%p\n", (int)e, graph); return (int)e - 200; }
  hcGraphExec_t gexec = nullptr;
  hcGraphNode_t errNode = nullptr;
  e = hcGraphInstantiate(&gexec, graph, &errNode, nullptr, 0);
  if (e != hcSuccess) { printf("instantiate rc=%d\n", (int)e); return (int)e - 300; }
  for (int r = 0; r < nreplay; r++) {
    e = hcGraphLaunch(gexec, s);
    if (e != hcSuccess) { printf("launch rc=%d replay=%d\n", (int)e, r); return (int)e - 400; }
  }
  e = hcDeviceSynchronize();
  hcMemcpy(host_out, out, 64, hcMemcpyDeviceToHost);
  return (int)e;
}
