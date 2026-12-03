// vLLM-path fused MoE runner for Mars (takeover session, 2026-12-02).
//
// Alignment target = the vLLM-mars 0.20 production path used by the frozen
// baseline: UnquantizedFusedMoEMethod -> moe_backend="triton" -> ht_TritonExperts
// -> try_get_optimal_moe_config (tuned X203 config) -> moe_align_block_size ->
// invoke_fused_moe_triton_kernel. We reach it through the standalone
// `fused_experts_impl` entry, which handles any M (no pad-to-8 cats) and applies
// the routed weighting + top-k sum exactly like the hcop op did.
//
// Memory contract (verified on metax-9, gates/interop_test2.py): infinicore
// kernels, hcop ops and Triton all read torch-owned storage zero-copy, so the
// packed expert weights live in at::empty buffers wrapped with
// infinicore::Tensor::from_blob (see FusedMoeExperts). Only the per-step
// activations/topk are staged with cudaMemcpyAsync on the InfiniCore stream;
// ATen's current stream is aligned to it (adaptor::set_aten_stream_to_infinicore)
// so the Triton launch and the copy-back are ordered.

#include "mars_vllm_triton_moe_runner.hpp"

#include "infinicore/adaptor/aten_adaptor.hpp" // empty unless ENABLE_ATEN (the _infinilm target does not define it)
#include "infinicore/context/context.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <c10/core/ScalarType.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>
#include <torch/csrc/utils/pybind.h> // pybind11 caster for at::Tensor

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

// Exported by libinfinicore_runtime.so (defined in infinicore/src/adaptor/aten_adaptor.cc).
namespace infinicore::adaptor {
at::Tensor to_aten_tensor(const infinicore::Tensor &t);
c10::cuda::CUDAStream get_cuda_stream();
void set_aten_stream_to_infinicore();
} // namespace infinicore::adaptor

namespace infinilm::layers::moe {

namespace {

// Raw device pointer of an infinicore tensor (through its ATen view; the sanctioned
// pattern used by the Mars bridges).
void *raw_ptr(const infinicore::Tensor &t) {
    return infinicore::adaptor::to_aten_tensor(t).data_ptr();
}

c10::cuda::CUDAStream infinicore_stream() {
    return infinicore::adaptor::get_cuda_stream();
}

void align_aten_stream() {
    infinicore::adaptor::set_aten_stream_to_infinicore();
}

bool graph_recording() {
    return infinicore::context::isGraphRecording();
}

const std::string kEnvName = "INFINILM_MARS_MOE_BACKEND";

std::string read_backend_env() {
    const char *raw = std::getenv(kEnvName.c_str());
    std::string value = raw ? std::string(raw) : std::string();
    for (auto &ch : value) {
        if (ch >= 'A' && ch <= 'Z') {
            ch = static_cast<char>(ch - 'A' + 'a');
        }
    }
    while (!value.empty() && (value.back() == ' ' || value.back() == '\t' || value.back() == '\n' || value.back() == '\r')) {
        value.pop_back();
    }
    return value;
}

} // namespace

bool mars_moe_backend_is_triton() {
    static const std::string backend = read_backend_env();
    return backend == "triton" || backend == "vllm" || backend == "vllm-triton";
}

const std::string &mars_moe_backend_name() {
    static const std::string backend = read_backend_env();
    return backend;
}

namespace {

at::ScalarType to_aten_scalar(const infinicore::DataType &dtype) {
    using infinicore::DataType;
    if (dtype == DataType::kBFloat16) {
        return at::kBFloat16;
    }
    if (dtype == DataType::kFloat16) {
        return at::kHalf;
    }
    if (dtype == DataType::kFloat32) {
        return at::kFloat;
    }
    if (dtype == DataType::kInt32) {
        return at::kInt;
    }
    if (dtype == DataType::kInt64) {
        return at::kLong;
    }
    throw std::runtime_error("MarsVllmTritonMoeRunner: unsupported dtype");
}

size_t scalar_bytes(at::ScalarType t) {
    return static_cast<size_t>(c10::elementSize(t));
}

void copy_d2d_async(void *dst, const void *src, size_t bytes, const char *what) {
    if (bytes == 0) {
        return;
    }
    const cudaError_t status = cudaMemcpyAsync(dst, const_cast<void *>(src), bytes,
                                               cudaMemcpyDeviceToDevice,
                                               infinicore_stream());
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("MarsVllmTritonMoeRunner: ") + what +
                                 " copy failed: " + cudaGetErrorString(status));
    }
}

pybind11::object &triton_entry() {
    static pybind11::object fn;
    if (!fn) {
        pybind11::module_ mod = pybind11::module_::import(
            "vllm_mars.model_executor.layers.fused_moe.fused_moe");
        fn = mod.attr("fused_experts_impl");
    }
    return fn;
}

std::string shape_to_string(const infinicore::Shape &shape) {
    std::string result = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i != 0) {
            result += ", ";
        }
        result += std::to_string(shape[i]);
    }
    return result + "]";
}

void check_packed_weight(const infinicore::Tensor &tensor,
                         const std::string &name,
                         const infinicore::Device &device,
                         const infinicore::DataType &dtype,
                         const infinicore::Shape &shape) {
    if (!tensor) {
        throw std::runtime_error("Mars vLLM-Triton MoE requires " + name);
    }
    if (tensor->device() != device || tensor->dtype() != dtype || tensor->shape() != shape) {
        throw std::runtime_error("Mars vLLM-Triton MoE weight mismatch for " + name +
                                 ": expected " + shape_to_string(shape));
    }
}

} // namespace

MarsVllmTritonMoeRunner::MarsVllmTritonMoeRunner(size_t num_local_experts,
                                                 size_t hidden_size,
                                                 size_t intermediate_size_per_partition)
    : num_local_experts_(num_local_experts),
      hidden_size_(hidden_size),
      intermediate_size_per_partition_(intermediate_size_per_partition) {}

void MarsVllmTritonMoeRunner::ensure_capacity(size_t num_tokens,
                                              at::ScalarType hidden_dtype,
                                              at::ScalarType weight_dtype,
                                              at::ScalarType id_dtype,
                                              size_t top_k) const {
    if (capacity_ >= num_tokens && t_hidden_.scalar_type() == hidden_dtype &&
        t_topk_weights_.scalar_type() == weight_dtype && t_topk_ids_.scalar_type() == id_dtype &&
        static_cast<size_t>(t_topk_ids_.size(1)) == top_k) {
        return;
    }
    if (graph_recording()) {
        throw std::runtime_error("MarsVllmTritonMoeRunner staging buffers were not sized before graph capture");
    }
    // Grow with headroom so prefill chunks of varying size do not thrash.
    size_t want = num_tokens < 64 ? 64 : num_tokens + num_tokens / 2;
    const size_t aligned = (want + 7) / 8 * 8;
    auto options = at::TensorOptions().device(at::kCUDA);
    t_hidden_ = at::empty({static_cast<int64_t>(aligned), static_cast<int64_t>(hidden_size_)},
                          options.dtype(hidden_dtype));
    t_topk_weights_ = at::empty({static_cast<int64_t>(aligned), static_cast<int64_t>(top_k)},
                                options.dtype(weight_dtype));
    t_topk_ids_ = at::empty({static_cast<int64_t>(aligned), static_cast<int64_t>(top_k)},
                            options.dtype(id_dtype));
    capacity_ = aligned;
}

CombineInput MarsVllmTritonMoeRunner::run(const DispatchOutput &dispatch_output,
                                          const MoeWeights &weights,
                                          MoeWorkspace &workspace) const {
    const auto &hidden_states = dispatch_output.hidden_states;
    const auto &topk_ids = dispatch_output.topk_output.topk_ids;
    const auto &topk_weights = dispatch_output.topk_output.topk_weights;
    if (!hidden_states || hidden_states->ndim() != 2) {
        throw std::runtime_error("Mars vLLM-Triton MoE requires a 2D hidden-state tensor");
    }
    if (!topk_ids || topk_ids->ndim() != 2 || !topk_weights || topk_weights->ndim() != 2) {
        throw std::runtime_error("Mars vLLM-Triton MoE requires 2D top-k tensors");
    }

    const auto device = hidden_states->device();
    const auto dtype = hidden_states->dtype();
    const size_t num_tokens = hidden_states->shape()[0];
    const size_t top_k = topk_ids->shape()[1];

    check_packed_weight(weights.packed_w13, "w13", device, dtype,
                        {num_local_experts_, intermediate_size_per_partition_ * 2, hidden_size_});
    check_packed_weight(weights.packed_w2, "w2", device, dtype,
                        {num_local_experts_, hidden_size_, intermediate_size_per_partition_});

    if (!workspace.fused_moe_output ||
        workspace.fused_moe_output->dtype() != dtype ||
        workspace.fused_moe_output->shape() != infinicore::Shape{num_tokens, hidden_size_}) {
        if (graph_recording()) {
            throw std::runtime_error("Mars vLLM-Triton MoE output tensor was not initialized before graph capture");
        }
        workspace.fused_moe_output = infinicore::Tensor::empty({num_tokens, hidden_size_}, dtype, device);
    }
    workspace.fused_moe_output_tokens_capacity = num_tokens;

    if (!workspace.sorted_token_ids) {
        workspace.sorted_token_ids = infinicore::Tensor::empty({1}, infinicore::DataType::kInt32, device);
    }
    if (!workspace.expert_ids) {
        workspace.expert_ids = infinicore::Tensor::empty({1}, infinicore::DataType::kInt32, device);
    }
    if (!workspace.num_tokens_post_padded) {
        workspace.num_tokens_post_padded = infinicore::Tensor::empty({1}, infinicore::DataType::kInt32, device);
    }

    const at::ScalarType hidden_dtype = to_aten_scalar(dtype);
    const at::ScalarType weight_dtype = to_aten_scalar(topk_weights->dtype());
    const at::ScalarType id_dtype = to_aten_scalar(topk_ids->dtype());
    ensure_capacity(num_tokens, hidden_dtype, weight_dtype, id_dtype, top_k);

    at::Tensor h = t_hidden_.narrow(0, 0, static_cast<int64_t>(num_tokens));
    at::Tensor tw = t_topk_weights_.narrow(0, 0, static_cast<int64_t>(num_tokens));
    at::Tensor ti = t_topk_ids_.narrow(0, 0, static_cast<int64_t>(num_tokens));

    // infinicore -> torch staging on the InfiniCore stream.
    copy_d2d_async(h.data_ptr(), raw_ptr(hidden_states),
                   num_tokens * hidden_size_ * scalar_bytes(hidden_dtype), "hidden_states");
    copy_d2d_async(tw.data_ptr(), raw_ptr(topk_weights),
                   num_tokens * top_k * scalar_bytes(weight_dtype), "topk_weights");
    copy_d2d_async(ti.data_ptr(), raw_ptr(topk_ids),
                   num_tokens * top_k * scalar_bytes(id_dtype), "topk_ids");

    // Triton launches on ATen's current stream: align it with InfiniCore so the
    // launch is ordered after the staging copies and before the copy-back.
    align_aten_stream();

    at::Tensor w13 = infinicore::adaptor::to_aten_tensor(weights.packed_w13);
    at::Tensor w2 = infinicore::adaptor::to_aten_tensor(weights.packed_w2);

    at::Tensor result;
    {
        // GIL held for the Python call; the py::object is destroyed (under the GIL)
        // before the guard releases it. `result` keeps its own ATen reference.
        pybind11::gil_scoped_acquire gil;
        pybind11::object out = triton_entry()(
            h, w13, w2, tw, ti,
            pybind11::arg("inplace") = false,
            pybind11::arg("activation") = "silu",
            pybind11::arg("apply_router_weight_on_input") = false,
            pybind11::arg("global_num_experts") = static_cast<int64_t>(w13.size(0)));
        result = out.cast<at::Tensor>();
    }

    if (result.scalar_type() != hidden_dtype || result.dim() != 2 ||
        static_cast<size_t>(result.size(0)) != num_tokens ||
        static_cast<size_t>(result.size(1)) != hidden_size_ || !result.is_contiguous()) {
        throw std::runtime_error("Mars vLLM-Triton MoE returned an unexpected output tensor");
    }

    // torch -> infinicore copy-back on the aligned stream.
    copy_d2d_async(raw_ptr(workspace.fused_moe_output), result.data_ptr(),
                   num_tokens * hidden_size_ * scalar_bytes(hidden_dtype), "output");

    MoeRoutingMetadata routing_metadata;
    routing_metadata.sorted_token_ids = workspace.sorted_token_ids;
    routing_metadata.expert_ids = workspace.expert_ids;
    routing_metadata.num_tokens_post_padded = workspace.num_tokens_post_padded;

    CombineInput combine_input;
    combine_input.format = CombineInputFormat::Standard;
    combine_input.hidden_states = workspace.fused_moe_output;
    combine_input.topk_output = dispatch_output.topk_output;
    combine_input.routing_metadata = routing_metadata;
    return combine_input;
}

} // namespace infinilm::layers::moe
