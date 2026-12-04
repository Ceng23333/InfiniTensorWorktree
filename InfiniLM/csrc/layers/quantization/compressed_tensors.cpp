#include "compressed_tensors.hpp"
#include "infinicore/ops/linear_w8a8i8.hpp"
#include "infinicore/ops/mul_scalar.hpp"

#include <cmath>
#include <optional>
#include <regex>
#include <spdlog/spdlog.h>

namespace infinilm::quantization {

namespace {

// compressed-tensors `_match_targets`: `re:` entries are Python re.match patterns; plain entries match the
// prefix itself or any dotted suffix of it.
bool target_matches(const std::string &target, const std::string &prefix) {
    if (target.rfind("re:", 0) == 0) {
        try {
            return std::regex_search(prefix, std::regex("^(?:" + target.substr(3) + ")", std::regex::ECMAScript));
        } catch (const std::regex_error &) {
            return false;
        }
    }
    if (prefix == target) {
        return true;
    }
    return prefix.size() > target.size() + 1
           && prefix.compare(prefix.size() - target.size(), target.size(), target) == 0
           && prefix[prefix.size() - target.size() - 1] == '.';
}

bool group_says_w8a8_int8(const nlohmann::json &group) {
    if (!group.is_object()) {
        return false;
    }
    const auto &weights = group.value("weights", nlohmann::json::object());
    const bool int8_weights = weights.is_object()
                              && weights.value("num_bits", 0) == 8
                              && weights.value("type", std::string()) == "int"
                              && weights.value("symmetric", false);
    const auto &acts = group.value("input_activations", nlohmann::json());
    const bool dynamic_per_token_int8 = acts.is_object()
                                        && acts.value("dynamic", false)
                                        && acts.value("strategy", std::string()) == "token"
                                        && acts.value("num_bits", 0) == 8
                                        && acts.value("type", std::string()) == "int";
    return int8_weights && dynamic_per_token_int8;
}

} // namespace

CompressedTensors::CompressedTensors(const nlohmann::json &quant_config)
    : BaseQuantization(quant_config) {
    // `targets` lives inside each config group (llmcompressor: config_groups.<g>.targets); accept a top-level
    // list too. A missing/empty target list everywhere means every layer is targeted.
    std::vector<std::string> targets;
    const auto collect = [&targets](const nlohmann::json &node) {
        if (node.is_object() && node.contains("targets") && node.at("targets").is_array()) {
            for (const auto &t : node.at("targets")) {
                if (t.is_string()) {
                    targets.push_back(t.get<std::string>());
                }
            }
        }
    };
    collect(quant_config_);
    const auto &groups = quant_config_.value("config_groups", nlohmann::json::object());
    if (groups.is_object()) {
        for (auto it = groups.begin(); it != groups.end(); ++it) {
            collect(it.value());
        }
    }
    if (!targets.empty()) {
        targets_ = std::move(targets);
        targets_all_ = false;
    }
    // Dense Linears (attention projections, dense MLP, lm_head) are quantized only when a target can match one.
    dense_targeted_ = any_target_matches({"model.layers.0.self_attn.q_proj",
                                          "model.layers.0.self_attn.k_proj",
                                          "model.layers.0.self_attn.v_proj",
                                          "model.layers.0.self_attn.o_proj",
                                          "model.layers.0.mlp.gate_proj",
                                          "model.layers.0.mlp.up_proj",
                                          "model.layers.0.mlp.down_proj",
                                          "lm_head"});
    // Experts are W8A8 int8 when a config group says so and a target covers them.
    bool w8a8 = false;
    if (groups.is_object()) {
        for (auto it = groups.begin(); it != groups.end(); ++it) {
            w8a8 = w8a8 || group_says_w8a8_int8(it.value());
        }
    }
    moe_experts_w8a8_int8_ = w8a8 && any_target_matches({"model.layers.0.mlp.experts.0.gate_proj",
                                                          "model.layers.0.mlp.experts.0.up_proj",
                                                          "model.layers.0.mlp.experts.0.down_proj"});
    static bool logged = false;
    if (!logged) {
        logged = true;
        std::string joined;
        for (const auto &t : targets_) {
            joined += (joined.empty() ? "" : " ; ") + t;
        }
        spdlog::info("[CompressedTensors] targets={} dense_linears_quantized={} moe_experts_w8a8_int8={}",
                     targets_all_ ? "<all>" : joined, dense_targeted_, moe_experts_w8a8_int8_);
    }
}

bool CompressedTensors::any_target_matches(const std::vector<std::string> &prefixes) const {
    if (targets_all_) {
        return true;
    }
    for (const auto &prefix : prefixes) {
        for (const auto &target : targets_) {
            if (target_matches(target, prefix)) {
                return true;
            }
        }
    }
    return false;
}

bool CompressedTensors::targets_layer(const std::string &prefix) const {
    if (targets_all_) {
        return true;
    }
    for (const auto &target : targets_) {
        if (target_matches(target, prefix)) {
            return true;
        }
    }
    return false;
}

std::vector<ParamDescriptor> CompressedTensors::get_param_layout(
    size_t in_features, size_t out_features,
    int split_dim, int tp_rank, int tp_size,
    int tp_num_heads,
    const infinicore::DataType &dtype,
    bool bias) const {
    if (!dense_targeted_) {
        return dense_fallback_.get_param_layout(in_features, out_features, split_dim, tp_rank, tp_size,
                                                tp_num_heads, dtype, bias);
    }

    std::vector<ParamDescriptor> descs;
    descs.push_back({"weight", {out_features, in_features}, infinicore::DataType::kInt8, split_dim, tp_rank, tp_size});
    // weight_scale is per-output-channel [out_features, 1]; always split on
    // dim0 (output dimension) for ColumnParallel, and don't split for RowParallel.
    int scale_split_dim = (split_dim == 0) ? 0 : -1;
    int scale_tp_size = (split_dim == 0) ? tp_size : 1;
    int scale_tp_rank = (split_dim == 0) ? tp_rank : 0;
    descs.push_back({"weight_scale", {out_features, 1}, infinicore::DataType::kFloat32, scale_split_dim, scale_tp_rank, scale_tp_size});
    if (bias) {
        descs.push_back({"bias", {out_features}, dtype, -1, 0, 1});
    }
    return descs;
}

infinicore::Tensor CompressedTensors::forward(
    const ParamsMap &params,
    const infinicore::Tensor &input,
    bool has_bias,
    float alpha) const {
    if (!dense_targeted_) {
        return dense_fallback_.forward(params, input, has_bias, alpha);
    }

    auto input_contiguous = input->is_contiguous() ? input : input->contiguous();
    auto weight = params.at("weight");
    auto weight_scale = params.at("weight_scale");

    std::optional<infinicore::Tensor> bias_opt;
    if (has_bias) {
        bias_opt = params.at("bias");
    }

    auto effective_weight_scale = weight_scale;
    if (std::fabs(alpha - 1.0f) > 1e-7f) {
        effective_weight_scale = infinicore::op::mul_scalar(weight_scale, static_cast<double>(alpha));
    }

    return infinicore::op::linear_w8a8i8(input_contiguous->contiguous(), weight, effective_weight_scale, bias_opt);
}

std::vector<SplitParam> CompressedTensors::split_params(
    const std::unordered_map<std::string, infinicore::nn::Parameter> &params,
    const std::vector<SplitInfo> &splits,
    int narrow_dim,
    int tp_rank, int tp_size, int tp_num_heads) const {
    if (!dense_targeted_) {
        return dense_fallback_.split_params(params, splits, narrow_dim, tp_rank, tp_size, tp_num_heads);
    }

    std::vector<SplitParam> result;
    auto weight_it = params.find("weight");
    auto scale_it = params.find("weight_scale");
    auto bias_it = params.find("bias");

    for (const auto &s : splits) {
        result.push_back({s.prefix + ".weight",
                          infinicore::nn::Parameter(
                              weight_it->second->narrow({{static_cast<size_t>(narrow_dim), s.start, s.size}}),
                              narrow_dim, tp_rank, tp_size, s.num_shards)});
        result.push_back({s.prefix + ".weight_scale",
                          infinicore::nn::Parameter(
                              scale_it->second->narrow({{static_cast<size_t>(narrow_dim), s.start, s.size}}),
                              narrow_dim, tp_rank, tp_size, s.num_shards)});
        if (bias_it != params.end()) {
            result.push_back({s.prefix + ".bias",
                              infinicore::nn::Parameter(
                                  bias_it->second->narrow({{0, s.start, s.size}}),
                                  0, tp_rank, tp_size, s.num_shards)});
        }
    }
    return result;
}

std::shared_ptr<BaseQuantization> CompressedTensors::process_weights_after_loading(
    ParamsMap &params,
    const infinicore::Device &device,
    int split_dim) const {
    if (!dense_targeted_) {
        return dense_fallback_.process_weights_after_loading(params, device, split_dim);
    }
    return nullptr;
}

} // namespace infinilm::quantization
