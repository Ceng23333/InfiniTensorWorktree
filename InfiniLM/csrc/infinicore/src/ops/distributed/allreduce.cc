#include "infinicore/ops/distributed/allreduce.hpp"
#include "infinicore/context/context.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <sys/stat.h>
#include <utility>
#include <vector>
#include "../../utils.hpp"
#include "utils.hpp"

namespace infinicore::op::distributed {

namespace {
AllReduceHook g_mars_allreduce_hook = nullptr;
bool g_mars_allreduce_hook_capture_safe = true;  // torch/HCCL hook is graph-aware; MEAR sets false
}

void set_mars_allreduce_hook_capture_safe(bool safe) { g_mars_allreduce_hook_capture_safe = safe; }


void set_mars_allreduce_hook(AllReduceHook hook) {
    g_mars_allreduce_hook = hook;
}

bool mars_allreduce_hook_present() {
    return g_mars_allreduce_hook != nullptr;
}

// ---- takeover-3 A/B instrumentation -------------------------------------------------------
// INFINILM_TP_AR_BACKEND=none : skip the TP all-reduce entirely (A/B arm for the CCL share of the
//                               decode step; partial sums propagate -> timing valid, output not).
// INFINILM_AR_PROFILE=1       : per device (rank) /tmp/ar_prof/dev<N>.txt, one line per call:
//                               "<call> <entry_ns> <exit_ns>" (steady clock; the entry skew across
//                               ranks is the lockstep wait for peers).
namespace arprof {
enum class Mode { kDefault, kNone };
inline Mode mode() {
    static const Mode m = [] {
        const char *b = std::getenv("INFINILM_TP_AR_BACKEND");
        return (b != nullptr && std::string(b) == "none") ? Mode::kNone : Mode::kDefault;
    }();
    return m;
}
inline bool on() {
    static const bool v = [] { mkdir("/tmp/ar_prof", 0755); return std::getenv("INFINILM_AR_PROFILE") != nullptr; }();
    return v;
}
inline int64_t nowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct Buf {
    static constexpr size_t kCap = 1 << 16;
    std::vector<std::pair<int64_t, int64_t>> t = std::vector<std::pair<int64_t, int64_t>>(kCap);
    size_t n = 0;
    int dev = -1;
    ~Buf() { dump(); }
    void dump() const {
        if (n == 0) {
            return;
        }
        char path[128];
        std::snprintf(path, sizeof path, "/tmp/ar_prof/dev%d.txt", dev);
        if (FILE *f = std::fopen(path, "w")) {
            for (size_t i = 0; i < n; ++i) {
                std::fprintf(f, "%zu %lld %lld\n", i, static_cast<long long>(t[i].first), static_cast<long long>(t[i].second));
            }
            std::fclose(f);
        }
    }
};
thread_local Buf tl_buf;
} // namespace arprof

struct ArProf {
    int64_t t0 = 0;
    size_t idx = 0;
    bool active = false;
    explicit ArProf(int dev) {
        if (!arprof::on()) {
            return;
        }
        active = true;
        arprof::tl_buf.dev = dev;
        t0 = arprof::nowNs();
        idx = arprof::tl_buf.n;
    }
    ~ArProf() {
        if (!active || idx >= arprof::Buf::kCap) {
            return;
        }
        arprof::tl_buf.t[idx] = {t0, arprof::nowNs()};
        arprof::tl_buf.n = idx + 1;
        if ((idx + 1) % 960 == 0) {
            arprof::tl_buf.dump();
            std::fprintf(stderr, "[ar-prof] dev=%d calls=%zu\n", arprof::tl_buf.dev, idx + 1);
        }
    }
};

struct PlannedMeta {
    graph::GraphTensor output, input;
    infinicclRedOp_t op;
    infinicclComm_t communicator;
};

// HCCL collectives are not capture-safe with the current CANN RI graph API.
// MetaX (metax-9, Qwen3-30B TP4): an infinicclAllReduce captured inside the
// decode device graph mis-replays on the first replay (IB packet-type trap on
// multiple ranks -> garbage router ids -> MoE OOB). Collectives therefore run
// eagerly as host segments between captured compute segments on Mars.
AllReduce::AllReduce(Tensor output, const Tensor &input, infinicclRedOp_t op, infinicclComm_t communicator)
    : device_graph_capture_safe_(output->device().type() != Device::Type::kAscend
                                 && (output->device().type() != Device::Type::kMars
                                     || (mars_allreduce_hook_present() && g_mars_allreduce_hook_capture_safe))) {
    INFINICORE_ASSERT(output->dtype() == input->dtype());
    INFINICORE_ASSERT_TENSORS_SAME_DEVICE(output, input);
    INFINICORE_ASSERT(output->is_contiguous() && input->is_contiguous());
    INFINICORE_ASSERT(output->numel() == input->numel());
    planned_meta_ = new PlannedMeta{graph::GraphTensor(output), graph::GraphTensor(input), op, communicator};
}

bool AllReduce::is_device_graph_capture_safe() const {
    return device_graph_capture_safe_;
}
AllReduce::~AllReduce() {
    if (planned_meta_) {
        PlannedMeta *meta = reinterpret_cast<PlannedMeta *>(planned_meta_);
        delete meta;
    }
}

namespace {

// MetaX: an HCCL collective enqueued on the compute stream right after a
// device-graph launch on that stream faults (IB packet-type error -> memory
// violation in hcclKernel_AllReduce). Issue collectives on a dedicated
// per-thread CCL stream ordered against the compute stream with events — the
// same shape as torch's ProcessGroupHCCL (the path vLLM uses on this stack).
void checkHc(const char *what, hcError_t status) {
    if (status != hcSuccess) {
        throw std::runtime_error(std::string("Mars allreduce ") + what + " failed: hc error " + std::to_string(static_cast<int>(status)));
    }
}

struct MarsCclStream {
    hcStream_t stream = nullptr;
    hcEvent_t ready = nullptr;
    hcEvent_t done = nullptr;
    MarsCclStream() {
        checkHc("hcStreamCreate", hcStreamCreate(&stream));
        checkHc("hcEventCreate(ready)", hcEventCreate(&ready));
        checkHc("hcEventCreate(done)", hcEventCreate(&done));
    }
};

} // namespace

void AllReduce::run() const {
    PlannedMeta *meta = reinterpret_cast<PlannedMeta *>(planned_meta_);

    if (meta->input->device().type() == Device::Type::kMars) {
        ArProf prof(static_cast<int>(meta->input->device().index()));
        if (arprof::mode() == arprof::Mode::kNone) {
            return; // A/B arm: collective skipped (partial sums propagate)
        }
        if (g_mars_allreduce_hook != nullptr) {
            const auto &shape = meta->input->shape();
            std::vector<int64_t> sizes(shape.begin(), shape.end());
            if (g_mars_allreduce_hook(meta->communicator,
                                      meta->input->data(),
                                      sizes.data(),
                                      static_cast<int64_t>(sizes.size()),
                                      static_cast<int>(meta->input->dtype()),
                                      meta->input->device().index())) {
                return;
            }
        }
        static thread_local MarsCclStream ccl;
        hcStream_t compute = reinterpret_cast<hcStream_t>(infinicore::context::getStream());
        checkHc("hcEventRecord(ready)", hcEventRecord(ccl.ready, compute));
        checkHc("hcStreamWaitEvent(ready)", hcStreamWaitEvent(ccl.stream, ccl.ready, 0));
        detail::checkInfiniccl(
            "infinicclAllReduce",
            infinicclAllReduce(meta->input->data(),
                               meta->output->data(),
                               meta->input->numel(),
                               detail::toInfinicclDataType(meta->input->dtype()),
                               meta->op,
                               meta->communicator,
                               reinterpret_cast<void *>(ccl.stream)));
        checkHc("hcEventRecord(done)", hcEventRecord(ccl.done, ccl.stream));
        checkHc("hcStreamWaitEvent(done)", hcStreamWaitEvent(compute, ccl.done, 0));
        return;
    }

    detail::checkInfiniccl(
        "infinicclAllReduce",
        infinicclAllReduce(meta->input->data(),
                           meta->output->data(),
                           meta->input->numel(),
                           detail::toInfinicclDataType(meta->input->dtype()),
                           meta->op,
                           meta->communicator,
                           reinterpret_cast<void *>(infinicore::context::getStream())));
}

void AllReduce::execute(Tensor output, const Tensor &input, infinicclRedOp_t op, infinicclComm_t communicator) {
    INFINICORE_ASSERT(output->dtype() == input->dtype());
    INFINICORE_GRAPH_OP_RECORD_OR_RUN(AllReduce, output, input, op, communicator);
}

Tensor allreduce(const Tensor &input, infinicclRedOp_t op, infinicclComm_t communicator) {
    auto output = Tensor::empty(input->shape(), input->dtype(), input->device());
    allreduce_(output, input, op, communicator);
    return output;
}

void allreduce_(Tensor output, const Tensor &input, infinicclRedOp_t op, infinicclComm_t communicator) {
    INFINICORE_ASSERT(output->dtype() == input->dtype());
    AllReduce::execute(output, input, op, communicator);
}
} // namespace infinicore::op::distributed
