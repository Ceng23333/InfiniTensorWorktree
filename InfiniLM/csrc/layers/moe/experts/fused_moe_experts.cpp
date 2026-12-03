#include "fused_moe_experts.hpp"
#include "../runner/mars_vllm_triton_moe_runner.hpp"
#include <ATen/ATen.h>
#include <vector>

#include "../../../global_state/global_state.hpp"
#include "../ep/ep_config.hpp"

#include <string>

namespace infinilm::layers::moe {

namespace {

// vLLM-path (INFINILM_MARS_MOE_BACKEND=triton): the packed expert weights are
// allocated in torch-owned HBM and wrapped zero-copy as infinicore parameters
// (verified: infinicore ops, hcop ops and Triton all read torch storage). The
// loader still copies into this storage (Parameter::load). Owners are kept for
// the process lifetime.
std::vector<at::Tensor> &torch_owned_moe_weights() {
    static std::vector<at::Tensor> owners;
    return owners;
}

at::ScalarType moe_aten_dtype(const infinicore::DataType &dtype) {
    using infinicore::DataType;
    if (dtype == DataType::kBFloat16) return at::kBFloat16;
    if (dtype == DataType::kFloat16) return at::kHalf;
    if (dtype == DataType::kFloat32) return at::kFloat;
    throw std::runtime_error("FusedMoeExperts: unsupported dtype for torch-backed MoE weights");
}

infinicore::nn::Parameter make_torch_backed_parameter(const infinicore::Shape &shape,
                                                      const infinicore::DataType &dtype,
                                                      const infinicore::Device &device) {
    std::vector<int64_t> sizes;
    for (auto d : shape) sizes.push_back(static_cast<int64_t>(d));
    at::Tensor owner = at::empty(sizes, at::TensorOptions().dtype(moe_aten_dtype(dtype)).device(at::kCUDA));
    torch_owned_moe_weights().push_back(owner);
    return infinicore::nn::Parameter(infinicore::Tensor::from_blob(owner.data_ptr(), shape, dtype, device));
}

} // namespace

FusedMoeExperts::FusedMoeExperts(std::shared_ptr<infinilm::config::ModelConfig> model_config,
                                 const infinicore::Device &device) {
    num_experts_ = model_config->get<size_t>("num_experts");
    hidden_size_ = model_config->get<size_t>("hidden_size");
    const size_t intermediate_size = model_config->get<size_t>("moe_intermediate_size");
    const auto dtype = model_config->get_dtype();
    ASSERT(num_experts_ > 0);

    const auto ep_config = make_ep_config();
    const auto expert_placement = make_expert_placement(ep_config, num_experts_);
    const size_t num_local_experts = expert_placement.local_num_experts;

    const engine::distributed::RankInfo &rank_info = infinilm::global_state::get_tensor_model_parallel_rank_info();
    const size_t tp_rank = static_cast<size_t>(rank_info.tp_rank);
    const size_t tp_size = static_cast<size_t>(rank_info.tp_size);
    const bool ep_enabled = ep_config.backend != EPBackend::Disabled;
    if (ep_enabled) {
        intermediate_size_per_partition_ = intermediate_size;
    } else {
        ASSERT(intermediate_size % tp_size == 0);
        intermediate_size_per_partition_ = intermediate_size / tp_size;
    }
    const size_t expert_tp_rank = ep_enabled ? 0 : tp_rank;
    const size_t expert_tp_size = ep_enabled ? 1 : tp_size;

    if (mars_moe_backend_is_triton() && device.type() == infinicore::Device::Type::kMars) {
        w13_weight_ = make_torch_backed_parameter(
            {num_local_experts, intermediate_size_per_partition_ * 2, hidden_size_}, dtype, device);
        w2_weight_ = make_torch_backed_parameter(
            {num_local_experts, hidden_size_, intermediate_size_per_partition_}, dtype, device);
    } else {
    w13_weight_ = infinicore::nn::Parameter(
        {num_local_experts, intermediate_size_per_partition_ * 2, hidden_size_},
        dtype,
        device);
    w2_weight_ = infinicore::nn::Parameter(
        {num_local_experts, hidden_size_, intermediate_size_per_partition_},
        dtype,
        device);
    }
    this->register_parameter("w13_weight", w13_weight_);
    this->register_parameter("w2_weight", w2_weight_);

    for (size_t local_expert = 0; local_expert < num_local_experts; ++local_expert) {
        const size_t global_expert = expert_placement.local_expert_start + local_expert;
        auto gate_weight = w13_weight_
                               ->narrow({{0, local_expert, 1}, {1, 0, intermediate_size_per_partition_}})
                               ->squeeze(0);
        auto up_weight = w13_weight_
                             ->narrow({{0, local_expert, 1}, {1, intermediate_size_per_partition_, intermediate_size_per_partition_}})
                             ->squeeze(0);
        auto down_weight = w2_weight_
                               ->narrow({{0, local_expert, 1}})
                               ->squeeze(0);

        const std::string prefix = std::to_string(global_expert) + ".";
        this->register_parameter(
            prefix + "gate_proj.weight",
            infinicore::nn::Parameter(gate_weight, 0, expert_tp_rank, expert_tp_size));
        this->register_parameter(
            prefix + "up_proj.weight",
            infinicore::nn::Parameter(up_weight, 0, expert_tp_rank, expert_tp_size));
        this->register_parameter(
            prefix + "down_proj.weight",
            infinicore::nn::Parameter(down_weight, 1, expert_tp_rank, expert_tp_size));
    }

    moe_weights_.packed_w13 = w13_weight_;
    moe_weights_.packed_w2 = w2_weight_;
}

const MoeWeights &FusedMoeExperts::moe_weights() const {
    return moe_weights_;
}

} // namespace infinilm::layers::moe
