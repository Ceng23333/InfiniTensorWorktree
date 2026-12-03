#include "infinicore/ops/gemm.hpp"

#include "../../utils.hpp"
#include "infinicore/adaptor/aten_adaptor.hpp"

#ifdef ENABLE_ATEN

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <mutex>
#include <vector>

// Native InfiniOps fallbacks exported by gemm_infiniops.cc (defined under
// ENABLE_INFINIOPS_API, always set for infinicore_runtime builds).
namespace infinicore::op::gemm_impl::infiniops {
void *plan_native(class Tensor c, const class Tensor &a, const class Tensor &b, float alpha, float beta);
void run_native(void *planned_meta);
void cleanup_native(void **planned_meta_ptr);
} // namespace infinicore::op::gemm_impl::infiniops

namespace infinicore::op::gemm_impl::mars_aten {

namespace {

struct PlannedMeta {
    Tensor c, a, b;
    graph::GraphTensor c_tensor, a_tensor, b_tensor;
    float alpha, beta;
    // Non-2D GEMMs are delegated to the native InfiniOps implementation;
    // nested_meta then holds the native plan and must be torn down by the
    // native cleanup, not by ~PlannedMeta().
    bool native = false;
    void *nested_meta = nullptr;
};

bool trace_enabled() {
    static const bool enabled = [] {
        const char *value = std::getenv("INFINILM_MARS_GEMM_ATEN_TRACE");
        return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

void trace(const char *stage, const Tensor &c, const Tensor &a, const Tensor &b) {
    if (!trace_enabled()) {
        return;
    }
    std::fprintf(
        stderr,
        "[MARS_GEMM_ATEN] device=%d stage=%s c=[%zu,%zu] a=[%zu,%zu] b=[%zu,%zu]\n",
        c->device().index(),
        stage,
        static_cast<size_t>(c->size(0)),
        static_cast<size_t>(c->size(1)),
        static_cast<size_t>(a->size(0)),
        static_cast<size_t>(a->size(1)),
        static_cast<size_t>(b->size(0)),
        static_cast<size_t>(b->size(1)));
    std::fflush(stderr);
}

void require_2d(const Tensor &tensor, const char *name) {
    if (tensor->ndim() != 2) {
        throw std::invalid_argument(std::string("Mars ATen Gemm requires 2D ") + name);
    }
}

at::Tensor raw_to_aten(
    const char *name,
    const Tensor &tensor,
    bool require_device) {
    std::vector<int64_t> sizes;
    sizes.reserve(tensor->ndim());
    for (const auto size : tensor->shape()) {
        sizes.push_back(static_cast<int64_t>(size));
    }

    auto output = at::empty(
        sizes,
        at::TensorOptions()
            .dtype(adaptor::to_at_dtype(tensor->dtype()))
            .device(adaptor::to_at_device(tensor->device()))
            .memory_format(at::MemoryFormat::Contiguous));
    const cudaError_t error = cudaMemcpy(
        output.data_ptr(),
        tensor->data(),
        tensor->nbytes(),
        cudaMemcpyDefault);
    if (error != cudaSuccess) {
        throw std::runtime_error(
            std::string("Mars ATen Gemm raw copy failed for ") + name + ": " +
            cudaGetErrorString(error));
    }
    return output;
}

at::Tensor weight_to_aten(const Tensor &tensor) {
    static std::mutex mutex;
    static std::unordered_map<const void *, at::Tensor> cache;
    const void *key = tensor->data();
    {
        std::lock_guard<std::mutex> lock(mutex);
        const auto found = cache.find(key);
        if (found != cache.end()) {
            return found->second;
        }
    }
    auto value = raw_to_aten("B", tensor, true);
    {
        std::lock_guard<std::mutex> lock(mutex);
        cache.emplace(key, value);
    }
    return value;
}

// Convert the GEMM B operand to a row-major contiguous ATen tensor.
// raw_to_aten does a flat memcpy of the underlying buffer, so it only
// reproduces the values when the source layout is row-major contiguous.
// linear() hands us weight->permute({1, 0}) — a view whose flat buffer is
// still [N, K] — and a raw copy of that buffer silently transposes every
// GEMM (observed as near-zero-cosine QKV projections with byte-exact
// weights). Reinterpret the buffer through the view's own sizes/strides
// via from_blob, then materialize contiguous once and cache it.
at::Tensor gemm_operand_b_to_aten(const Tensor &tensor) {
    static std::mutex mutex;
    static std::unordered_map<const void *, at::Tensor> cache;
    const void *key = tensor->data();
    {
        std::lock_guard<std::mutex> lock(mutex);
        const auto found = cache.find(key);
        if (found != cache.end()) {
            return found->second;
        }
    }
    std::vector<int64_t> sizes, strides;
    sizes.reserve(tensor->ndim());
    strides.reserve(tensor->ndim());
    for (size_t i = 0; i < tensor->ndim(); ++i) {
        sizes.push_back(static_cast<int64_t>(tensor->size(i)));
        strides.push_back(static_cast<int64_t>(tensor->stride(i)));
    }
    auto view = at::from_blob(
        reinterpret_cast<void *>(const_cast<std::byte *>(tensor->data())),
        sizes,
        strides,
        at::TensorOptions()
            .dtype(adaptor::to_at_dtype(tensor->dtype()))
            .device(adaptor::to_at_device(tensor->device())));
    auto value = view.contiguous();
    {
        std::lock_guard<std::mutex> lock(mutex);
        cache.emplace(key, value);
    }
    return value;
}

void *plan(Tensor c, const Tensor &a, const Tensor &b, float alpha, float beta) {
    INFINICORE_ASSERT(c->device().type() == Device::Type::kMars);
    INFINICORE_ASSERT_TENSORS_SAME_DEVICE(c, a, b);
    if (c->ndim() != 2 || a->ndim() != 2 || b->ndim() != 2) {
        // Batched/3D GEMMs go through the native InfiniOps implementation.
        auto *meta = new PlannedMeta{
            c, a, b,
            graph::GraphTensor(c), graph::GraphTensor(a), graph::GraphTensor(b),
            alpha, beta, /*native=*/true, nullptr};
        meta->nested_meta = ::infinicore::op::gemm_impl::infiniops::plan_native(c, a, b, alpha, beta);
        return meta;
    }
    return new PlannedMeta{
        c,
        a,
        b,
        graph::GraphTensor(c),
        graph::GraphTensor(a),
        graph::GraphTensor(b),
        alpha,
        beta};
}

bool async_enabled() {
    static const bool enabled = [] {
        const char *backend = std::getenv("INFINILM_MARS_GEMM_BACKEND");
        return backend != nullptr && std::strcmp(backend, "torch_async") == 0;
    }();
    return enabled;
}

// vLLM-aligned GEMM: at::matmul_out directly on the InfiniCore tensors.
// ATen kernels read/write InfiniCore device memory fine (verified zero-copy on
// metax-9); the only requirement is stream alignment, which the legacy
// run() below never did — hence its synchronous staging copies.
void run_async(void *planned_meta) {
    auto *planned = reinterpret_cast<PlannedMeta *>(planned_meta);
    const auto device = planned->c->device();
    const c10::cuda::CUDAGuard device_guard(device.index());
    adaptor::set_aten_stream_to_infinicore();
    auto a = adaptor::to_aten_tensor(planned->a_tensor);
    auto b = adaptor::to_aten_tensor(planned->b_tensor);
    auto c = adaptor::to_aten_tensor(planned->c_tensor);
    if (planned->beta == 0.0f && planned->alpha == 1.0f) {
        at::matmul_out(c, a, b);
    } else {
        at::addmm_out(c, c, a, b, planned->beta, planned->alpha);
    }
}

void run(void *planned_meta) {
    auto *planned = reinterpret_cast<PlannedMeta *>(planned_meta);
    if (planned->native) {
        ::infinicore::op::gemm_impl::infiniops::run_native(planned->nested_meta);
        return;
    }
    if (async_enabled()) {
        run_async(planned_meta);
        return;
    }
    const auto device = planned->c->device();
    const c10::cuda::CUDAGuard device_guard(device.index());
    trace("begin", planned->c, planned->a, planned->b);

    // Keep transposed Mars weights non-contiguous. ATen dispatches them to the
    // transposed BLAS path; forcing a clone hits a Mars copy-kernel failure.
    // InfiniCore can return host-backed activations when TP8 HBM fragments.
    // ATen's from_blob rejects those, so copy by inferred pointer kind. The B
    // side is persistent and cached by data pointer to avoid per-GEMM copies.
    auto a = raw_to_aten("A", planned->a, false);
    auto b = gemm_operand_b_to_aten(planned->b);

    // Mars selects a failing HCBLASLt context for small-M BF16 shapes under
    // the InfiniCore memory layout. M=88 is proven by the batch-8 gate, so pad
    // small token blocks to that M and return the original rows.
    const int64_t rows = a.size(0);
    constexpr int64_t kMinMatrixRows = 88;
    at::Tensor result;
    if (rows < kMinMatrixRows) {
        // Rows beyond the real token count are never read after narrowing the
        // result, so avoid Mars' fill-kernel path here.
        auto padded_a = at::empty(
            {kMinMatrixRows, a.size(1)}, a.options());
        padded_a.narrow(0, 0, rows).copy_(a);
        result = at::matmul(padded_a, b);
        result = result.narrow(0, 0, rows);
    } else {
        result = at::matmul(a, b);
    }
    if (planned->alpha != 1.0f) {
        result = result * planned->alpha;
    }
    if (planned->beta != 0.0f) {
        auto existing_c = raw_to_aten("C", planned->c, false);
        result = result + planned->beta * existing_c;
    }

    const cudaError_t copy_error = cudaMemcpy(
        planned->c->data(),
        result.data_ptr(),
        planned->c->nbytes(),
        cudaMemcpyDefault);
    if (copy_error != cudaSuccess) {
        throw std::runtime_error(
            std::string("Mars ATen Gemm output copy failed: ") +
            cudaGetErrorString(copy_error));
    }
    at::cuda::getCurrentCUDAStream().synchronize();
    trace("end", planned->c, planned->a, planned->b);
}

void cleanup(void **planned_meta_ptr) {
    auto *planned = *reinterpret_cast<PlannedMeta **>(planned_meta_ptr);
    if (planned && planned->native) {
        ::infinicore::op::gemm_impl::infiniops::cleanup_native(&planned->nested_meta);
    }
    delete planned;
    *planned_meta_ptr = nullptr;
}


} // namespace

void run_direct(Tensor c, const Tensor &a, const Tensor &b, float alpha, float beta) {
    PlannedMeta planned{
        c,
        a,
        b,
        graph::GraphTensor(c),
        graph::GraphTensor(a),
        graph::GraphTensor(b),
        alpha,
        beta};
    run(&planned);
}

namespace {

static bool registered = []() {
    Gemm::plan_dispatcher().registerDevice(Device::Type::kMars, &plan, true);
    Gemm::run_dispatcher().registerDevice(Device::Type::kMars, &run, true);
    Gemm::cleanup_dispatcher().registerDevice(Device::Type::kMars, &cleanup, true);
    return true;
}();

} // namespace
} // namespace infinicore::op::gemm_impl::mars_aten

#endif
