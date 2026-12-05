// MEAR TP all-reduce backend (lever 3 v2) - memcpy-event allreduce for Mars X203.
//
// Why: world-8 HCCL in this process's thread-per-rank shape SIGBUSes in libhccl (eager AND
// captured, fd-limit independent; repro pair committed 38bb50a/1aeae2d) - torch PG and
// PP2xTP4 are both unusable at world 8. MEAR takes HCCL out of the AR entirely:
//   per call, on the current stream: hcMemcpyAsync my input into slot[my_rank] of every
//   peer's preallocated staging region (runtime peer copies work where kernel peer-writes
//   silently fail), cross-device event sync, then an unrolled fixed-order reduce kernel
//   straight into the input buffer (bitwise-deterministic; fixed args => capture-safe).
// See gates/STATUS.md 2026-12-05 entries for the platform-facts probes.
//
// Enable: INFINILM_TP_AR_BACKEND=mear   (slot size: INFINILM_MEAR_SLOT_BYTES, default 4 MiB;
// messages larger than a slot fall through to libinfiniccl). Kernels lib:
// INFINILM_MEAR_LIB (default next to this build: gates/l3_p2p_ar/libmear_kernels.so).
#include "infinicore/ops/distributed/allreduce.hpp"

#include <dlfcn.h>
#include <sched.h>
#include <hc_runtime_api.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <mutex>
#include <thread>
#include <spdlog/spdlog.h>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr int kMaxWorld = 8;

struct MearRank {
    int world = 0;
    int rank = 0;
    int device = 0;
    void* base = nullptr;               // staging: world slots of slot_bytes, my device
    size_t slot_bytes = 0;
    std::vector<void*> bases;           // every rank's staging base (device addrs, one process)
    int seq = 0;                        // per-call sequence (parity selects the event half)
    hcEvent_t ev[2] = {nullptr, nullptr};  // double-buffered: fresh record per call, no stale-record reuse
    std::vector<hcEvent_t> peer_evs[2];    // [parity][rank]
};

std::mutex g_mear_mutex;
std::unordered_map<void*, MearRank*> g_mear;   // keyed by infinicclComm_t
std::vector<MearRank*> g_mear_all;

int (*g_mear_reduce)(void* out, const void* ptrs, int n, int W, int dtype_code, void* stream) = nullptr;

// CPU lockstep barrier across rank threads (single process). Guarantees every rank has
// ISSUED its fresh event record for the current call before anyone waits on peers' events -
// eliminates the stale-record race (slow peer's AR#N-1 event satisfying AR#N waits).
// Spin barrier: all 8 rank threads are actively working (no sleeping waiters), so spinning
// is correct and ~100x cheaper than a condvar round-trip - critical at 235B depth (~188 ARs
// per decode step).
class LockstepBarrier {
public:
    void init(int parties) {
        parties_ = parties;
        arrived_.store(0, std::memory_order_relaxed);
        gen_.store(0, std::memory_order_relaxed);
    }
    void wait() {
        unsigned long g = gen_.load(std::memory_order_acquire);
        if (arrived_.fetch_add(1, std::memory_order_acq_rel) + 1 == parties_) {
            arrived_.store(0, std::memory_order_relaxed);
            gen_.store(g + 1, std::memory_order_release);
        } else {
            while (gen_.load(std::memory_order_acquire) == g) {
                std::this_thread::yield();
            }
        }
    }
private:
    std::atomic<int> arrived_{0};
    std::atomic<unsigned long> gen_{0};
    int parties_ = 1;
};
LockstepBarrier g_barrier;

int dtype_code_of(int dtype) {
    switch (static_cast<infinicore::DataType>(dtype)) {
    case infinicore::DataType::kFloat32: return 0;
    case infinicore::DataType::kFloat16: return 1;
    case infinicore::DataType::kBFloat16: return 2;
    default: return -1;
    }
}

// NUMA pin: bind the rank thread to the cpulist of its GPU's NUMA node (INFINILM_MEAR_NUMA_NODES,
// comma list of node ids per rank; default: no pinning). Copy-engine dispatch is NUMA-sensitive.
static void pin_rank_thread_once(int rank, int device_index) {
    static std::unordered_map<int, bool> pinned;
    if (pinned.count(rank)) return;
    pinned[rank] = true;
    const char* mapenv = std::getenv("INFINILM_MEAR_NUMA_NODES");
    if (mapenv == nullptr) return;
    std::string nodes(mapenv);
    int node = -1, idx = 0, start = 0;
    for (size_t i = 0; i <= nodes.size(); ++i) {
        if (i == nodes.size() || nodes[i] == 44) {
            if (idx == rank) { node = std::atoi(nodes.substr(start, i - start).c_str()); break; }
            idx++; start = i + 1;
        }
    }
    if (node < 0) return;
    std::string list_path = "/sys/devices/system/node/node" + std::to_string(node) + "/cpulist";
    FILE* f = fopen(list_path.c_str(), "r");
    if (f == nullptr) return;
    char buf[256]; memset(buf, 0, sizeof(buf));
    size_t n = fread(buf, 1, sizeof(buf) - 1, f); fclose(f);
    (void)n;
    cpu_set_t set; CPU_ZERO(&set);
    // parse "a-b,c,d-e"
    int a = -1, b = -1;
    for (char* tok = buf; ; ++tok) {
        if (*tok >= 48 && *tok <= 57) { if (a < 0) a = std::atoi(tok); b = std::atoi(tok); }
        else if (a >= 0) {
            for (int c = a; c <= b; ++c) CPU_SET(c, &set);
            a = -1;
        }
        if (*tok == 0) break;
    }
    if (sched_setaffinity(0, sizeof(set), &set) == 0) {
        spdlog::info("MEAR: rank {} pinned to NUMA node {} cpulist {}", rank, node, buf);
    }
}

bool mearAllReduce(void* communicator, void* data, const int64_t* sizes, int64_t ndim, int dtype, int device_index) {
    (void)device_index;
    MearRank* st = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_mear_mutex);
        auto it = g_mear.find(communicator);
        if (it == g_mear.end()) return false;
        st = it->second;
    }
    pin_rank_thread_once(st->rank, st->device);
    int code = dtype_code_of(dtype);
    if (code < 0) return false;   // unsupported dtype -> infiniccl fallback
    int64_t numel = 1;
    for (int64_t i = 0; i < ndim; ++i) numel *= sizes[i];
    static const size_t elem[] = {4, 2, 2};
    const size_t bytes = static_cast<size_t>(numel) * elem[code];
    if (bytes == 0 || bytes > st->slot_bytes || (bytes % 16) != 0) return false;   // prefill-sized -> infiniccl

    hcStream_t stream = reinterpret_cast<hcStream_t>(infinicore::context::getStream());

    // 1) self-publish: slot[my_rank] inside MY region (peers read it remotely - runtime D2D works)
    const int parity = (++st->seq) & 1;
    void* dst = reinterpret_cast<char*>(st->base) + static_cast<size_t>(st->rank) * st->slot_bytes;
    if (hcMemcpyAsync(dst, data, bytes, hcMemcpyDeviceToDevice, stream) != hcSuccess) {
        throw std::runtime_error("MEAR: self-publish memcpyAsync failed (rank " + std::to_string(st->rank) + ")");
    }
    // 2) fresh record of THIS call on my stream, then CPU lockstep: everyone has recorded
    //    (post-copies) before anyone waits - no stale-record reuse possible.
    if (hcEventRecord(st->ev[parity], stream) != hcSuccess) throw std::runtime_error("MEAR: event record failed");
    g_barrier.wait();
    for (int p = 0; p < st->world; ++p) {
        if (p == st->rank) continue;
        if (hcStreamWaitEvent(stream, st->peer_evs[parity][p]) != hcSuccess) {
            throw std::runtime_error("MEAR: stream wait event failed");
        }
    }
    // 3) unrolled fixed-order reduce straight into the input buffer (no copy-back)
    const void* ptrs[kMaxWorld];
    for (int r = 0; r < st->world; ++r) {
        ptrs[r] = reinterpret_cast<char*>(st->bases[r]) + static_cast<size_t>(r) * st->slot_bytes;
    }
    if (g_mear_reduce(data, ptrs, static_cast<int>(numel), st->world, code, stream) != 0) {
        throw std::runtime_error("MEAR: reduce kernel failed");
    }
    return true;
}

}  // namespace

namespace infinilm::engine::distributed {

void registerMearCcl(const std::vector<infinicclComm_t>& comms,
                     const std::vector<int>& device_ids,
                     int world_size) {
    if (world_size < 1 || world_size > kMaxWorld) return;
    size_t slot_bytes = 4ull << 20;
    if (const char* sb = std::getenv("INFINILM_MEAR_SLOT_BYTES")) slot_bytes = std::strtoull(sb, nullptr, 10);
    const char* lib = std::getenv("INFINILM_MEAR_LIB");
    if (lib == nullptr) lib = "/root/zenghua/qwen3-transfer/worktree/gates/l3_p2p_ar/libmear_kernels.so";
    void* h = dlopen(lib, RTLD_NOW | RTLD_LOCAL);
    if (h == nullptr) {
        spdlog::warn("MEAR: cannot dlopen {} ({}); staying on infiniccl", lib, dlerror());
        return;
    }
    g_mear_reduce = reinterpret_cast<int (*)(void*, const void*, int, int, int, void*)>(dlsym(h, "mear_reduce"));
    if (g_mear_reduce == nullptr) {
        spdlog::warn("MEAR: mear_reduce symbol missing; staying on infiniccl");
        return;
    }
    std::vector<MearRank*> ranks(comms.size(), nullptr);
    try {
        // allocate staging + events per rank device
        for (size_t r = 0; r < comms.size(); ++r) {
            auto* st = new MearRank();
            st->world = world_size;
            st->rank = static_cast<int>(r);
            st->device = device_ids[r];
            st->slot_bytes = slot_bytes;
            if (hcSetDevice(device_ids[r]) != hcSuccess) throw std::runtime_error("hcSetDevice");
            if (hcMalloc(&st->base, static_cast<size_t>(world_size) * slot_bytes) != hcSuccess) {
                throw std::runtime_error("staging hcMalloc");
            }
            if (hcMemset(st->base, 0, static_cast<size_t>(world_size) * slot_bytes) != hcSuccess) {
                throw std::runtime_error("staging memset");
            }
            for (int e = 0; e < 2; ++e) {
                if (hcEventCreateWithFlags(&st->ev[e], hcEventDisableTiming) != hcSuccess) {
                    throw std::runtime_error("event create");
                }
            }
            ranks[r] = st;
        }
        for (size_t r = 0; r < comms.size(); ++r) {
            ranks[r]->bases.resize(world_size, nullptr);
            ranks[r]->peer_evs[0].resize(world_size, nullptr);
            ranks[r]->peer_evs[1].resize(world_size, nullptr);
            for (size_t p = 0; p < comms.size(); ++p) {
                ranks[r]->bases[p] = ranks[p]->base;
                ranks[r]->peer_evs[0][p] = ranks[p]->ev[0];
                ranks[r]->peer_evs[1][p] = ranks[p]->ev[1];
            }
        }
        g_barrier.init(static_cast<int>(comms.size()));
        std::lock_guard<std::mutex> lock(g_mear_mutex);
        for (size_t r = 0; r < comms.size(); ++r) {
            g_mear[comms[r]] = ranks[r];
            g_mear_all.push_back(ranks[r]);
        }
        infinicore::op::distributed::set_mars_allreduce_hook(&mearAllReduce);
        infinicore::op::distributed::set_mars_allreduce_hook_capture_safe(false);
        spdlog::info("TP all-reduce routed through MEAR (memcpy-event, world={}, slot={} KiB): no HCCL, capture-safe",
                     world_size, slot_bytes >> 10);
    } catch (const std::exception& e) {
        spdlog::warn("MEAR init failed ({}); staying on infiniccl", e.what());
        for (auto* st : ranks) {
            if (st == nullptr) continue;
            if (st->base) hcFree(st->base);
            for (int e = 0; e < 2; ++e) { if (st->ev[e]) hcEventDestroy(st->ev[e]); }
            delete st;
        }
    }
}
} // namespace infinilm::engine::distributed
