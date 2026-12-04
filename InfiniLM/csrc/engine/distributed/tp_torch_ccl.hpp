#pragma once

// vLLM-shaped TP collectives on MetaX: one torch ProcessGroupNCCL(=HCCL) per local
// rank, sharing an in-process store, exposed to InfiniCore's AllReduce op through a
// hook. torch's HCCL backend is graph-aware (cross-stream capture), so the collective
// can be captured inside the decode device graph — the path vLLM uses on this stack.
// The libinfiniccl communicator mis-replays once device graphs are launched.

#include <infiniccl/infiniccl.h>

#include <vector>

namespace infinilm::engine::distributed {

// Create one process group per local rank for `comms` (keyed by the infiniccl
// communicator pointer the model's all-reduce ops carry) and register the hook.
// Disabled with INFINILM_TP_AR_BACKEND=infiniccl.
void registerTorchCcl(const std::vector<infinicclComm_t> &comms,
                      const std::vector<int> &device_ids,
                      int world_size,
                      int rank_offset);

// Drop the process groups while the device driver is still alive (they are
// otherwise destroyed after InfiniRT shutdown at exit and torch's comm abort
// then throws on a shut-down driver).
void unregisterTorchCcl();

// MEAR backend (lever 3 v2): memcpy-event allreduce that avoids HCCL entirely -
// required at world 8 on Mars X203 (world-8 HCCL SIGBUSes in thread-per-rank shape).
// Enable with INFINILM_TP_AR_BACKEND=mear; larger-than-slot messages stay on infiniccl.
void registerMearCcl(const std::vector<infinicclComm_t> &comms,
                     const std::vector<int> &device_ids,
                     int world_size);

} // namespace infinilm::engine::distributed
