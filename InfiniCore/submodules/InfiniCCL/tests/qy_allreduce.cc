// Exercise the public InfiniCCL API on two isolated Denglin GPUs.
// Run in a container with exactly two visible devices.
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#include "comm.h"

#define CHECK(call)                                                    \
  do {                                                                 \
    auto status = (call);                                              \
    if (status != 0) {                                                 \
      std::fprintf(stderr, "%s failed with %d\n", #call, int(status)); \
      std::abort();                                                    \
    }                                                                  \
  } while (false)

static void run_rank(int rank, infinicclUniqueId id) {
  CHECK(cudaSetDevice(rank));
  cudaStream_t stream;
  CHECK(cudaStreamCreate(&stream));
  infinicclComm_t comm;
  CHECK(infinicclCommInitRank(&comm, 2, id, rank));
  // Exactly representable BF16 values 1 and 2 must sum to 3.
  std::vector<uint16_t> data(2048, rank ? 0x4000 : 0x3f80);
  const size_t bytes = data.size() * sizeof(uint16_t);
  void* buffer = nullptr;
  CHECK(cudaMalloc(&buffer, bytes));
  CHECK(cudaMemcpyAsync(buffer, data.data(), bytes, cudaMemcpyHostToDevice,
                        stream));
  CHECK(infinicclAllReduce(buffer, buffer, data.size(), infinicclBFloat16,
                           infinicclSum, comm, stream));
  CHECK(cudaMemcpyAsync(data.data(), buffer, bytes, cudaMemcpyDeviceToHost,
                        stream));
  CHECK(cudaStreamSynchronize(stream));
  for (auto bits : data) {
    if (bits != 0x4040) {
      std::fprintf(stderr, "rank %d got %04x, expected 4040\n", rank,
                   unsigned(bits));
      std::abort();
    }
  }
  CHECK(infinicclCommDestroy(comm));
  CHECK(cudaFree(buffer));
  CHECK(cudaStreamDestroy(stream));
}

int main() {
  int count = 0;
  CHECK(cudaGetDeviceCount(&count));
  if (count != 2) return 2;
  infinicclUniqueId id{};
  CHECK(infinicclGetUniqueId(&id));
  std::thread first(run_rank, 0, id);
  std::thread second(run_rank, 1, id);
  first.join();
  second.join();
  std::puts("PASS InfiniCCL QY BF16 sum, 2048 elements on both ranks");
}
