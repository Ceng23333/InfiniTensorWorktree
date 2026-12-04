#if defined(ENABLE_ATEN) && defined(ENABLE_MARS_API)

#include "infinicore/context/context.hpp"
#include "infinicore/adaptor/aten_adaptor.hpp"
#include "infinicore/graph/graph.hpp"
#include "infinicore/ops/moe_fused_dense.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <ATen/core/ivalue.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/DispatchKeySet.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/util/Optional.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace infinicore::op::moe_fused_dense_impl::mars_vllm {
namespace {

struct PlannedMeta {
    graph::GraphTensor output;
    graph::GraphTensor hidden_states;
    graph::GraphTensor w13;
    graph::GraphTensor w2;
    graph::GraphTensor topk_weights;
    graph::GraphTensor topk_ids;
    graph::GraphTensor sorted_token_ids;
    graph::GraphTensor expert_ids;
    graph::GraphTensor num_tokens_post_padded;
};

// W8A8 int8 experts: same tensors plus the per-output-channel fp32 scales.
struct PlannedMetaW8A8 {
    graph::GraphTensor output;
    graph::GraphTensor hidden_states;
    graph::GraphTensor w13;
    graph::GraphTensor w2;
    graph::GraphTensor w13_scale;
    graph::GraphTensor w2_scale;
    graph::GraphTensor topk_weights;
    graph::GraphTensor topk_ids;
    graph::GraphTensor sorted_token_ids;
    graph::GraphTensor expert_ids;
    graph::GraphTensor num_tokens_post_padded;
};

const c10::OperatorHandle &mars_fused_experts_op() {
    static const auto op = c10::Dispatcher::singleton().findSchemaOrThrow(
        "vllm::hpcc_outplace_fused_experts", "");
    return op;
}

bool mars_fused_experts_available() {
    try {
        mars_fused_experts_op();
        return true;
    } catch (...) {
        return false;
    }
}

void require_contiguous(const at::Tensor &tensor, const char *name) {
    if (!tensor.is_contiguous()) {
        throw std::runtime_error(std::string("Mars fused MoE requires contiguous ") + name);
    }
}

// Shared body of both Mars fused-MoE ops: boxed call into vllm_mars and the (recorded) copy-back into the
// InfiniCore output. `w13_scale` undefined => bf16 experts; defined => W8A8 int8 experts with dynamic
// per-token int8 activations (per_channel_quant=true: the op quantizes the activations itself).
// Callers set the device guard and align the ATen stream first (as the bf16 op always did).
void run_mars_fused_experts(const at::Tensor &hidden,
                            const at::Tensor &w13,
                            const at::Tensor &w2,
                            const at::Tensor &topk_weights,
                            const at::Tensor &topk_ids,
                            const at::Tensor &output,
                            const at::Tensor &w13_scale,
                            const at::Tensor &w2_scale) {
    adaptor::trace_mars_aten("moe_fused_dense", "begin");

    require_contiguous(hidden, "hidden_states");
    require_contiguous(w13, "w13");
    require_contiguous(w2, "w2");
    require_contiguous(topk_weights, "topk_weights");
    require_contiguous(topk_ids, "topk_ids");
    require_contiguous(output, "output");

    const bool int8 = w13_scale.defined();
    if (int8 != w2_scale.defined()) {
        throw std::runtime_error("Mars fused MoE W8A8 needs both w13_scale and w2_scale");
    }
    if (int8) {
        if (w13.scalar_type() != at::kChar || w2.scalar_type() != at::kChar) {
            throw std::runtime_error("Mars fused MoE W8A8 requires int8 w13/w2");
        }
        if (w13_scale.scalar_type() != at::kFloat || w2_scale.scalar_type() != at::kFloat) {
            throw std::runtime_error("Mars fused MoE W8A8 requires float32 scales");
        }
        require_contiguous(w13_scale, "w13_scale");
        require_contiguous(w2_scale, "w2_scale");
        if (w13_scale.dim() != 3 || w13_scale.size(0) != w13.size(0)
            || w13_scale.size(1) != w13.size(1) || w13_scale.size(2) != 1
            || w2_scale.dim() != 3 || w2_scale.size(0) != w2.size(0)
            || w2_scale.size(1) != w2.size(1) || w2_scale.size(2) != 1) {
            throw std::runtime_error(
                "Mars fused MoE W8A8 scale shapes must be [E, N, 1] matching w13/w2");
        }
    }

    c10::Stack stack;
    stack.reserve(26);
    stack.emplace_back(hidden);
    stack.emplace_back(w13);
    stack.emplace_back(w2);
    stack.emplace_back(topk_weights);
    stack.emplace_back(topk_ids);
    stack.emplace_back(std::string("silu"));
    stack.emplace_back(false); // apply_router_weight_on_input
    stack.emplace_back(false); // use_fp8_w8a8
    stack.emplace_back(int8);  // use_int8_w8a8
    stack.emplace_back(false); // use_int8_w8a16
    stack.emplace_back(false); // use_int4_w4a8
    stack.emplace_back(false); // use_int4_w4a16
    stack.emplace_back(false); // use_mxfp4_w4a16
    stack.emplace_back(); // ocp_mx_scheme
    stack.emplace_back(int8); // per_channel_quant: channel-wise weights, dynamic per-token activations
    stack.emplace_back(static_cast<int64_t>(w13.size(0)));
    stack.emplace_back(); // expert_map
    if (int8) {
        stack.emplace_back(w13_scale); // w1_scale
        stack.emplace_back(w2_scale);  // w2_scale
    } else {
        stack.emplace_back(); // w1_scale
        stack.emplace_back(); // w2_scale
    }
    stack.emplace_back(); // w1_zp
    stack.emplace_back(); // w2_zp
    stack.emplace_back(); // a1_scale
    stack.emplace_back(); // a2_scale
    stack.emplace_back(); // block_shape
    stack.emplace_back(); // w1_bias
    stack.emplace_back(); // w2_bias

    mars_fused_experts_op().callBoxed(stack);
    adaptor::trace_mars_aten("moe_fused_dense", "end");
    if (stack.empty() || !stack[0].isTensor()) {
        throw std::runtime_error("Mars fused MoE op did not return a tensor");
    }
    auto result = stack[0].toTensor();
    if (result.scalar_type() != output.scalar_type()
        || result.sizes() != output.sizes()
        || !result.is_contiguous() || !output.is_contiguous()) {
        throw std::runtime_error("Mars fused MoE result is not directly copyable");
    }
    const size_t nbytes = result.numel() * result.element_size();
    // Under stream capture a blocking cudaMemcpy executes eagerly (unrecorded) and `result` (ATen pool) is recycled
    // when run() returns: at replay the recorded kernels write into foreign memory and the layer output is never
    // refreshed (hollow decode graph on hpcc 3.9 / torch 2.10). Record an async copy on the aligned stream and
    // retain `result` for the graph's lifetime. In eager mode the same async copy is stream-ordered (the next
    // InfiniCore op is enqueued on this stream) and the caching allocator frees `result` stream-aware.
    if (infinicore::context::isGraphRecording()) {
        adaptor::retain_for_graph(result);
    }
    const cudaError_t copy_status = cudaMemcpyAsync(
        output.data_ptr(),
        result.data_ptr(),
        nbytes,
        cudaMemcpyDeviceToDevice,
        at::cuda::getCurrentCUDAStream());
    if (copy_status != cudaSuccess) {
        throw std::runtime_error(
            std::string("Mars fused MoE result copy failed: ")
            + cudaGetErrorString(copy_status));
    }
}

} // namespace

// ---------------------------------------------------------------------------------------------
// bf16 experts (MoeFusedDense)
// ---------------------------------------------------------------------------------------------

void *plan(Tensor output,
           const Tensor &hidden_states,
           const Tensor &w13,
           const Tensor &w2,
           const Tensor &topk_weights,
           const Tensor &topk_ids,
           const Tensor &sorted_token_ids,
           const Tensor &expert_ids,
           const Tensor &num_tokens_post_padded) {
    if (!mars_fused_experts_available()) {
        throw std::runtime_error(
            "Mars moe_fused_dense requires torch.ops.vllm.hpcc_outplace_fused_experts; "
            "import vllm_mars.model_executor.layers.fused_moe.fused_moe first");
    }
    return new PlannedMeta{
        graph::GraphTensor(output),
        graph::GraphTensor(hidden_states),
        graph::GraphTensor(w13),
        graph::GraphTensor(w2),
        graph::GraphTensor(topk_weights),
        graph::GraphTensor(topk_ids),
        graph::GraphTensor(sorted_token_ids),
        graph::GraphTensor(expert_ids),
        graph::GraphTensor(num_tokens_post_padded)};
}

void run(void *planned_meta) {
    auto *p = reinterpret_cast<PlannedMeta *>(planned_meta);
    const auto device = p->hidden_states->device();
    const c10::cuda::CUDAGuard device_guard(device.index());
    adaptor::set_aten_stream_to_infinicore();
    run_mars_fused_experts(
        adaptor::to_aten_tensor(p->hidden_states),
        adaptor::to_aten_tensor(p->w13),
        adaptor::to_aten_tensor(p->w2),
        adaptor::to_aten_tensor(p->topk_weights),
        adaptor::to_aten_tensor(p->topk_ids),
        adaptor::to_aten_tensor(p->output),
        at::Tensor(),
        at::Tensor());
}

void cleanup(void **planned_meta_ptr) {
    delete *reinterpret_cast<PlannedMeta **>(planned_meta_ptr);
    *planned_meta_ptr = nullptr;
}

// ---------------------------------------------------------------------------------------------
// W8A8 int8 experts (MoeFusedDenseW8A8)
// ---------------------------------------------------------------------------------------------

void *plan_w8a8(Tensor output,
                const Tensor &hidden_states,
                const Tensor &w13,
                const Tensor &w2,
                const Tensor &w13_scale,
                const Tensor &w2_scale,
                const Tensor &topk_weights,
                const Tensor &topk_ids,
                const Tensor &sorted_token_ids,
                const Tensor &expert_ids,
                const Tensor &num_tokens_post_padded) {
    if (!mars_fused_experts_available()) {
        throw std::runtime_error(
            "Mars moe_fused_dense_w8a8 requires torch.ops.vllm.hpcc_outplace_fused_experts; "
            "import vllm_mars.model_executor.layers.fused_moe.fused_moe first");
    }
    return new PlannedMetaW8A8{
        graph::GraphTensor(output),
        graph::GraphTensor(hidden_states),
        graph::GraphTensor(w13),
        graph::GraphTensor(w2),
        graph::GraphTensor(w13_scale),
        graph::GraphTensor(w2_scale),
        graph::GraphTensor(topk_weights),
        graph::GraphTensor(topk_ids),
        graph::GraphTensor(sorted_token_ids),
        graph::GraphTensor(expert_ids),
        graph::GraphTensor(num_tokens_post_padded)};
}

void run_w8a8(void *planned_meta) {
    auto *p = reinterpret_cast<PlannedMetaW8A8 *>(planned_meta);
    const auto device = p->hidden_states->device();
    const c10::cuda::CUDAGuard device_guard(device.index());
    adaptor::set_aten_stream_to_infinicore();
    run_mars_fused_experts(
        adaptor::to_aten_tensor(p->hidden_states),
        adaptor::to_aten_tensor(p->w13),
        adaptor::to_aten_tensor(p->w2),
        adaptor::to_aten_tensor(p->topk_weights),
        adaptor::to_aten_tensor(p->topk_ids),
        adaptor::to_aten_tensor(p->output),
        adaptor::to_aten_tensor(p->w13_scale),
        adaptor::to_aten_tensor(p->w2_scale));
}

void cleanup_w8a8(void **planned_meta_ptr) {
    delete *reinterpret_cast<PlannedMetaW8A8 **>(planned_meta_ptr);
    *planned_meta_ptr = nullptr;
}

static bool registered = []() {
    MoeFusedDense::plan_dispatcher().registerDevice(Device::Type::kMars, &plan, true);
    MoeFusedDense::run_dispatcher().registerDevice(Device::Type::kMars, &run, true);
    MoeFusedDense::cleanup_dispatcher().registerDevice(Device::Type::kMars, &cleanup, true);
    MoeFusedDenseW8A8::plan_dispatcher().registerDevice(Device::Type::kMars, &plan_w8a8, true);
    MoeFusedDenseW8A8::run_dispatcher().registerDevice(Device::Type::kMars, &run_w8a8, true);
    MoeFusedDenseW8A8::cleanup_dispatcher().registerDevice(Device::Type::kMars, &cleanup_w8a8, true);
    return true;
}();

} // namespace infinicore::op::moe_fused_dense_impl::mars_vllm

#endif
