// Probe 4: cross-device event ordering. Kernel A on dev X sets flag via memcpy; dev Y waits event, then reads.
#include <hc_runtime_api.h>
extern "C" void* probe_ev_create(int dev) {
  hcSetDevice(dev);
  hcEvent_t ev;
  if (hcEventCreateWithFlags(&ev, hcEventDisableTiming) != hcSuccess) return nullptr;
  return (void*)ev;
}
extern "C" int probe_ev_record(void* ev, void* stream) {
  return (int)hcEventRecord((hcEvent_t)ev, (hcStream_t)stream);
}
extern "C" int probe_ev_wait(void* ev, void* stream) {
  return (int)hcStreamWaitEvent((hcStream_t)stream, (hcEvent_t)ev);
}
