#pragma once

#include "base_runner.hpp"

#include <ATen/ATen.h>

#include <cstddef>
#include <string>

namespace infinilm::layers::moe {

// "triton" => InfiniLM's fused MoE follows the vLLM-mars production path
// (fused_experts_impl: moe_align_block_size + Triton experts with the tuned
// X203 config). Any other value keeps the hcop hpcc_outplace_fused_experts bridge.
bool mars_moe_backend_is_triton();
const std::string &mars_moe_backend_name();

// vLLM-path runner: stages hidden/topk into torch buffers, calls
// vllm_mars...fused_experts_impl (Python) under the GIL, copies the output back.
// Expert weights are expected to be torch-backed (see FusedMoeExperts) so the
// Triton kernels read them natively as at::Tensor views.
class MarsVllmTritonMoeRunner final : public MoeRunnerCore {
public:
    MarsVllmTritonMoeRunner(size_t num_local_experts,
                            size_t hidden_size,
                            size_t intermediate_size_per_partition);

    CombineInput run(const DispatchOutput &dispatch_output,
                     const MoeWeights &weights,
                     MoeWorkspace &workspace) const override;

private:
    size_t num_local_experts_ = 0;
    size_t hidden_size_ = 0;
    size_t intermediate_size_per_partition_ = 0;

    mutable at::Tensor t_hidden_;
    mutable at::Tensor t_topk_weights_;
    mutable at::Tensor t_topk_ids_;
    mutable size_t capacity_ = 0;

    void ensure_capacity(size_t num_tokens,
                         at::ScalarType hidden_dtype,
                         at::ScalarType weight_dtype,
                         at::ScalarType id_dtype,
                         size_t top_k) const;
};

} // namespace infinilm::layers::moe
