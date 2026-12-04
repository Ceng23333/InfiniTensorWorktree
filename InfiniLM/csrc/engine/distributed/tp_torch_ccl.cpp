#include "tp_torch_ccl.hpp"
#include "infinicore/ops/distributed/allreduce.hpp"
#include "infinicore/context/context.hpp"

// torch's NCCL/HCCL process group header is guarded by USE_C10D_NCCL. Its bundled
// fmt (v11) is not exported by libc10, so satisfy those inline references in this
// TU in header-only mode (InfiniLM's spdlog bundles fmt v12: distinct inline namespace).
#define USE_C10D_NCCL 1
#define FMT_HEADER_ONLY 1

#include <ATen/ATen.h>
#include <torch/csrc/distributed/c10d/HashStore.hpp>
#include <torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp>
#include <torch/csrc/distributed/c10d/Types.hpp>
#include <c10/cuda/CUDAGuard.h>
#include <hc_runtime_api.h>
#include <spdlog/spdlog.h>

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>

// Exported by libinfinicore_runtime; the adaptor header is an empty shell in this
// target (no ENABLE_ATEN define), so forward-declare what we need.
namespace infinicore::adaptor {
void set_aten_stream_to_infinicore();
}

namespace infinilm::engine::distributed {

namespace {

std::mutex g_mutex;
std::unordered_map<void *, c10::intrusive_ptr<c10d::ProcessGroupNCCL>> g_groups;
c10::intrusive_ptr<c10d::HashStore> g_store;

at::ScalarType to_scalar_type(int dtype) {
    switch (static_cast<infinicore::DataType>(dtype)) {
    case infinicore::DataType::kFloat32:
        return at::kFloat;
    case infinicore::DataType::kFloat16:
        return at::kHalf;
    case infinicore::DataType::kBFloat16:
        return at::kBFloat16;
    case infinicore::DataType::kInt32:
        return at::kInt;
    case infinicore::DataType::kInt64:
        return at::kLong;
    case infinicore::DataType::kInt16:
        return at::kShort;
    case infinicore::DataType::kInt8:
        return at::kChar;
    case infinicore::DataType::kUInt8:
        return at::kByte;
    default:
        throw std::runtime_error("torch TP all-reduce: unsupported infinicore dtype " + std::to_string(dtype));
    }
}

infinicclDataType_t to_infiniccl_dtype(int dtype) {
    switch (static_cast<infinicore::DataType>(dtype)) {
    case infinicore::DataType::kFloat32:
        return infinicclFloat32;
    case infinicore::DataType::kFloat16:
        return infinicclFloat16;
    case infinicore::DataType::kBFloat16:
        return infinicclBFloat16;
    case infinicore::DataType::kInt32:
        return infinicclInt32;
    case infinicore::DataType::kInt64:
        return infinicclInt64;
    default:
        throw std::runtime_error("torch TP all-reduce: unsupported infinicore dtype " + std::to_string(dtype));
    }
}

// Per-thread device scratch for the out-of-place captured collective.
struct DeviceScratch {
    void *ptr = nullptr;
    size_t capacity = 0;
    void *get(size_t bytes) {
        if (capacity < bytes) {
            if (ptr) {
                hcFree(ptr);
            }
            hcError_t st = hcMalloc(&ptr, bytes);
            if (st != hcSuccess) {
                ptr = nullptr;
                capacity = 0;
                throw std::runtime_error("TP all-reduce scratch hcMalloc failed: " + std::to_string(static_cast<int>(st)));
            }
            capacity = bytes;
        }
        return ptr;
    }
};

// In-place all-reduce on the InfiniCore buffer.
//  - eager: torch's HCCL backend (graph-aware comm from hcclCommInitRankConfig) on
//    its own stream, ordered against the InfiniCore stream by events.
//  - while a device graph is capturing: issued directly on the capturing stream with
//    torch's comm, so HCCL plans the collective in graph mode (through torch's own
//    stream it plans eagerly and the replayed kernel faults with IB packet errors).
bool torchAllReduce(void *communicator, void *data, const int64_t *sizes, int64_t ndim, int dtype, int device_index) {
    c10::intrusive_ptr<c10d::ProcessGroupNCCL> pg;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        auto it = g_groups.find(communicator);
        if (it == g_groups.end()) {
            return false;
        }
        pg = it->second;
    }
    if (infinicore::context::isGraphRecording()) {
        auto comm = reinterpret_cast<infinicclComm_t>(pg->getCommPtr());
        hcStream_t stream = reinterpret_cast<hcStream_t>(infinicore::context::getStream());
        int64_t numel = 1;
        for (int64_t i = 0; i < ndim; ++i) {
            numel *= sizes[i];
        }
        const size_t bytes = static_cast<size_t>(numel) * at::elementSize(to_scalar_type(dtype));
        static thread_local DeviceScratch scratch;
        void *tmp = scratch.get(bytes);
        infinicclResult_t rc = infinicclAllReduce(
            data, tmp, static_cast<size_t>(numel), to_infiniccl_dtype(dtype), infinicclSum, comm, stream);
        if (rc != infinicclSuccess) {
            throw std::runtime_error("TP all-reduce (captured) infinicclAllReduce failed: " + std::to_string(static_cast<int>(rc)));
        }
        hcError_t cp = hcMemcpyAsync(data, tmp, bytes, hcMemcpyDeviceToDevice, stream);
        if (cp != hcSuccess) {
            throw std::runtime_error("TP all-reduce (captured) copy-back failed: " + std::to_string(static_cast<int>(cp)));
        }
        return true;
    }
    infinicore::adaptor::set_aten_stream_to_infinicore();
    std::vector<at::Tensor> tensors{
        at::from_blob(data,
                      c10::IntArrayRef(sizes, ndim),
                      at::TensorOptions().dtype(to_scalar_type(dtype)).device(at::kCUDA, device_index))};
    auto work = pg->allreduce(tensors);
    work->wait(); // stream-ordered (does not block the CPU)
    return true;
}

} // namespace

void registerTorchCcl(const std::vector<infinicclComm_t> &comms,
                      const std::vector<int> &device_ids,
                      int world_size,
                      int rank_offset) {
    (void)device_ids;
    // Opt-in: INFINILM_TP_AR_BACKEND=torch. The torch path is required for graph
    // capture (collectives become device-graph ops) but costs ~1.3 ms more per
    // collective than libinfiniccl in eager mode (TP4 b1: 15.4 s vs 11.3 s), so
    // eager serving keeps libinfiniccl (dedicated CCL stream).
    const char *backend = std::getenv("INFINILM_TP_AR_BACKEND");
    if (backend != nullptr && std::strcmp(backend, "mear") == 0) {
        registerMearCcl(comms, device_ids, world_size);
        return;
    }
    if (backend == nullptr || std::strcmp(backend, "torch") != 0) {
        spdlog::info("TP all-reduce: libinfiniccl (set INFINILM_TP_AR_BACKEND=torch for graph capture)");
        return;
    }
    try {
        std::lock_guard<std::mutex> lock(g_mutex);
        if (!g_store) {
            g_store = c10::make_intrusive<c10d::HashStore>();
        }
        for (size_t r = 0; r < comms.size(); ++r) {
            auto opts = c10d::ProcessGroupNCCL::Options::create();
            auto pg = c10::make_intrusive<c10d::ProcessGroupNCCL>(
                g_store, rank_offset + static_cast<int>(r), world_size, std::move(opts));
            g_groups[comms[r]] = std::move(pg);
        }
        infinicore::op::distributed::set_mars_allreduce_hook(&torchAllReduce);
        spdlog::info(
            "TP all-reduce routed through torch ProcessGroupNCCL (HCCL, graph-aware): local_ranks={}, world_size={}",
            comms.size(),
            world_size);
    } catch (const std::exception &e) {
        spdlog::warn("torch ProcessGroupNCCL unavailable ({}); TP all-reduce stays on infiniccl", e.what());
    }
}

void unregisterTorchCcl() {
    infinicore::op::distributed::set_mars_allreduce_hook(nullptr);
    std::lock_guard<std::mutex> lock(g_mutex);
    g_groups.clear();
    g_store.reset();
}

} // namespace infinilm::engine::distributed
