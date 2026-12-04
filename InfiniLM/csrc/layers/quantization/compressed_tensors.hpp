#pragma once

#include "base_quantization.hpp"
#include "none_quantization.hpp"
#include <string>
#include <vector>
namespace infinilm::quantization {

// compressed-tensors W8A8 int8 (INT8 per-channel symmetric weights, fp32 [out, 1] `weight_scale`).
//
// `targets` (compressed-tensors semantics, as in vLLM): a missing target list applies to every layer; a
// `re:` entry is a Python `re.match` pattern on the parameter prefix, a plain entry matches the prefix or
// any dotted suffix of it. When the targets leave dense Linears unquantized (e.g. "re:.*mlp\\.experts.*"),
// this scheme behaves as NoneQuantization for everything a Linear asks of it, and only
// moe_experts_w8a8_int8() reports the quantized experts to FusedMoeExperts.
class CompressedTensors : public BaseQuantization {
public:
    explicit CompressedTensors(const nlohmann::json &quant_config);

    QuantScheme get_quant_scheme() const override {
        return QuantScheme::COMPRESSED_TENSOR_W8A8I8;
    };

    bool targets_layer(const std::string &prefix) const override;
    bool moe_experts_w8a8_int8() const override { return moe_experts_w8a8_int8_; }

    std::vector<ParamDescriptor> get_param_layout(
        size_t in_features, size_t out_features,
        int split_dim, int tp_rank, int tp_size,
        int tp_num_heads,
        const infinicore::DataType &dtype,
        bool bias) const override;

    infinicore::Tensor forward(
        const ParamsMap &params,
        const infinicore::Tensor &input,
        bool has_bias,
        float alpha = 1.0f) const override;

    std::vector<SplitParam> split_params(
        const std::unordered_map<std::string, infinicore::nn::Parameter> &params,
        const std::vector<SplitInfo> &splits,
        int narrow_dim,
        int tp_rank, int tp_size, int tp_num_heads) const override;

    std::shared_ptr<BaseQuantization> process_weights_after_loading(
        ParamsMap &params,
        const infinicore::Device &device,
        int split_dim = -1) const override;

private:
    bool any_target_matches(const std::vector<std::string> &prefixes) const;

    std::vector<std::string> targets_;
    bool targets_all_ = true;          // no target list: every layer is targeted
    bool dense_targeted_ = true;       // a target matches dense attention/MLP projections
    bool moe_experts_w8a8_int8_ = false; // int8 weights + dynamic per-token int8 activations, experts targeted
    NoneQuantization dense_fallback_;  // used for every Linear-facing method when !dense_targeted_
};

} // namespace infinilm::quantization
