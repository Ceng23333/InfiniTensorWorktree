#pragma once

#include "../device.hpp"
#include "../graph/graph.hpp"
#include "../tensor.hpp"
#include "common/op.hpp"

namespace infinicore::op {

// Capture-safe for QY full_and_piecewise (vLLM / pre-refactor InfiniLM proven).
// Impls skip host sync while the stream is capturing (see sync_unless_capturing).
INFINICORE_GRAPH_OP_CLASS(MoeFusedDense,
                          Tensor,
                          const Tensor &,
                          const Tensor &,
                          const Tensor &,
                          const Tensor &,
                          const Tensor &,
                          const Tensor &,
                          const Tensor &,
                          const Tensor &);

Tensor moe_fused_dense(
    const Tensor &hidden_states,
    const Tensor &w13,
    const Tensor &w2,
    const Tensor &topk_weights,
    const Tensor &topk_ids,
    const Tensor &sorted_token_ids,
    const Tensor &expert_ids,
    const Tensor &num_tokens_post_padded);

void moe_fused_dense_(
    Tensor output,
    const Tensor &hidden_states,
    const Tensor &w13,
    const Tensor &w2,
    const Tensor &topk_weights,
    const Tensor &topk_ids,
    const Tensor &sorted_token_ids,
    const Tensor &expert_ids,
    const Tensor &num_tokens_post_padded);

// W8A8 int8 fused MoE (compressed-tensors): int8 weights w13 [E, 2I, H] / w2 [E, H, I] with per-output-channel
// fp32 scales w13_scale [E, 2I, 1] / w2_scale [E, H, 1], dynamic per-token int8 activations, bf16 in/out.
// Same contract as MoeFusedDense plus the two scale tensors. Mars-only: dispatched to vllm_mars's
// hpcc_outplace_fused_experts int8 path. The bf16 op above is left untouched.
INFINICORE_GRAPH_OP_CLASS(MoeFusedDenseW8A8,
                          Tensor,
                          const Tensor &,
                          const Tensor &,
                          const Tensor &,
                          const Tensor &,
                          const Tensor &,
                          const Tensor &,
                          const Tensor &,
                          const Tensor &,
                          const Tensor &,
                          const Tensor &);

void moe_fused_dense_w8a8_(
    Tensor output,
    const Tensor &hidden_states,
    const Tensor &w13,
    const Tensor &w2,
    const Tensor &w13_scale,
    const Tensor &w2_scale,
    const Tensor &topk_weights,
    const Tensor &topk_ids,
    const Tensor &sorted_token_ids,
    const Tensor &expert_ids,
    const Tensor &num_tokens_post_padded);

} // namespace infinicore::op
