# SPDX-License-Identifier: Apache-2.0
# Vendored from the C610 dl-vllm image's /opt/vllm_minicpm5/vllm_minicpm5/
# model.py (MiniCPM5 MoE for vLLM v0.21.0) — the M8 shim-v3 edition
# (vendored_vllm/minicpm5_vllm_orig.py is the pristine copy). Same class
# structure, names and forward signatures; engine components come from
# vllm_compat_v3 (shim-v3 facade). MoE is implemented correctness-first on
# the bridge tier (per-expert loop, intermediate-split TP), recording the
# classes the M2 NI TODO locked; ic-kernel ports are the perf follow-up.
"""Inference-only MiniCPM5 MoE model compatible with HuggingFace weights (shim path)."""

from collections.abc import Iterable

import torch as _torch  # bridge math
import torch.nn.functional as _F

import infinitorch as torch
from infinitorch import from_torch
from infinitorch import nn

from vllm_compat_v3 import (
    AttentionType,
    Attention as AttentionShim,
    AutoWeightsLoader,
    CacheConfig,
    IntermediateTensors,
    Linear,
    LocalArgmaxMixin,
    LogitsProcessor,
    PPMissingLayer,
    ParallelLMHead,
    QuantizationConfig,
    RMSNorm,
    RowParallelLinear,
    SupportsLoRA,
    SupportsPP,
    VllmConfig,
    VocabParallelEmbedding,
    extract_layer_index,
    get_pp_group,
    get_rope,
    get_tensor_model_parallel_world_size,
    init_logger,
    maybe_prefix,
)

logger = init_logger(__name__)

tp_size = get_tensor_model_parallel_world_size()


class Qwen2MLP(nn.Module):
    """Dense MLP semantics with HF-named projections (TP edition is bound
    harness-side via mod.Qwen2MLP = TPQwen2MLP, same as the qwen3 vendored
    file). Used for the first-k dense layers AND the MoE shared expert."""

    def __init__(self, hidden_size, intermediate_size, hidden_act="silu",
                 quant_config=None, prefix=""):
        super().__init__()
        self.gate_proj = Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x):
        gate = self.gate_proj(x).to_torch().clone()
        up = self.up_proj(x).to_torch().clone()
        h = _F.silu(gate) * up
        return self.down_proj(from_torch(h.contiguous()))


MiniCPM5MoEMLP = Qwen2MLP  # original class name (dense/shared expert MLP)


class RouterGate(nn.Module):
    """Replicated router: fp32 sigmoid + e_score_correction_bias, per the
    stock vendored comment ("keep gate matmul / bias in float32 like HF
    TopkRouter"). NOT TP-sharded — every rank sees all experts so the
    selected set is identical across ranks. Params are plain torch tensors
    (the shim nn.Module registers them via __setattr__ — no nn.Parameter)."""

    def __init__(self, hidden_size, n_routed_experts, prefix=""):
        super().__init__()
        dev = _torch.device("cuda") if _torch.cuda.is_available() \
            else _torch.device("cpu")
        self.weight = _torch.empty(n_routed_experts, hidden_size,
                                   dtype=_torch.bfloat16, device=dev)
        self.e_score_correction_bias = _torch.zeros(
            n_routed_experts, dtype=_torch.float32, device=dev)

    def forward(self, x_torch):
        logits = x_torch.to(_torch.float32) @ self.weight.to(_torch.float32).T \
            + self.e_score_correction_bias.to(_torch.float32)
        return logits  # bridge [T, n_routed_experts] fp32


class SharedExpertShim(nn.Module):
    """The minicpm5 shared expert is a DENSE MLP — served through the same
    correctly-marked col/row modules as the routed experts (the patched
    Qwen2MLP targets the layer-0 dense MLP whose dims match _TP_INTER_TOTAL)."""

    def __init__(self, hidden_size, inter_full):
        super().__init__()
        inter_local = max(1, inter_full // tp_size)
        self.gate_proj = Linear(hidden_size, inter_local, bias=False)
        self.gate_proj._tp_shard = ("col",)
        self.gate_proj._ckpt_out_total = inter_full
        self.up_proj = Linear(hidden_size, inter_local, bias=False)
        self.up_proj._tp_shard = ("col",)
        self.up_proj._ckpt_out_total = inter_full
        self.down_proj = RowParallelLinear(inter_full, hidden_size, bias=False)

    def forward(self, x_ic):
        g = self.gate_proj(x_ic).to_torch()
        u = self.up_proj(x_ic).to_torch()
        h = _F.silu(g) * u
        return self.down_proj(from_torch(h.contiguous()))[0]


class ExpertMLPShim(nn.Module):
    """One routed expert, intermediate-split across TP. TPLinear sniffs the
    kind against the global _TP_INTER_TOTAL (the dense 8192) — wrong for the
    512-dim experts — so the markers are stamped EXPLICITLY here: col Linears
    constructed LOCAL out with _ckpt_out_total = inter_full; down as
    RowParallelLinear over the FULL in (self-reducing). Checkpoint keys map
    1:1: experts.{M}.gate_proj.weight / up_proj / down_proj."""

    def __init__(self, hidden_size, inter_full):
        super().__init__()
        inter_local = max(1, inter_full // tp_size)
        self.gate_proj = Linear(hidden_size, inter_local, bias=False)
        self.gate_proj._tp_shard = ("col",)
        self.gate_proj._ckpt_out_total = inter_full
        self.up_proj = Linear(hidden_size, inter_local, bias=False)
        self.up_proj._tp_shard = ("col",)
        self.up_proj._ckpt_out_total = inter_full
        self.down_proj = RowParallelLinear(inter_full, hidden_size, bias=False)


class MiniCPM5MoESparseMoeBlockShim(nn.Module):
    """Correctness-first MoE: fp32 sigmoid+bias router -> top-k -> per-expert
    bridge loop over the local intermediate halves -> weighted accumulate ->
    ONE TP reduce for the routed output (the shared expert reduces inside
    its own RowParallel down). Classes recorded per the M2 NI TODO:
    router / experts(grouped_gemm) / dispatch are IMPLEMENTED here."""

    def __init__(self, vllm_config, prefix=""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        hidden = int(config.hidden_size)
        self.n_routed_experts = int(config.n_routed_experts)
        self.n_shared_experts = int(getattr(config, "n_shared_experts", 0) or 0)
        self.top_k = int(config.num_experts_per_tok)
        # TP editions take FULL dims and split internally (attention passes
        # LOCAL — different convention, see MiniCPM5MoEAttention).
        inter_full = int(config.moe_intermediate_size)
        self.routed_scaling_factor = float(
            getattr(config, "routed_scaling_factor", 1.0) or 1.0)
        self.norm_topk = bool(getattr(config, "norm_topk_prob", True))
        self.hidden_size = hidden

        self.gate = RouterGate(hidden, self.n_routed_experts, prefix=f"{prefix}.gate")
        self.experts = nn.ModuleList([
            ExpertMLPShim(hidden, inter_full)
            for _ in range(self.n_routed_experts)
        ])
        if self.n_shared_experts > 0:
            shared_inter = inter_full * self.n_shared_experts
            self.shared_experts = SharedExpertShim(hidden, shared_inter)
        else:
            self.shared_experts = None

    def _routed(self, x_t, topk_w, topk_i):
        """Weighted sum over selected experts on this rank's halves.
        x_t bridge 2-D [T, H]; returns bridge [T, H] partial (pre-reduce)."""
        acc = _torch.zeros(x_t.shape[0], self.hidden_size, dtype=x_t.dtype,
                           device=x_t.device)
        flat_i = topk_i.reshape(-1)
        flat_w = topk_w.reshape(-1)
        kk = topk_i.shape[1]
        for e in topk_i.unique().tolist():
            sel = (topk_i == e).nonzero(as_tuple=False)  # [n, 2] (token, slot)
            toks = sel[:, 0]
            xs = x_t[toks]
            expert = self.experts[e]
            g = expert.gate_proj(from_torch(xs)).to_torch()
            u = expert.up_proj(from_torch(xs)).to_torch()
            h = _F.silu(g) * u
            y = expert.down_proj(from_torch(h))[0].to_torch()
            w = topk_w[toks, sel[:, 1]].unsqueeze(-1)
            acc.index_add_(0, toks, (y * w.to(acc.dtype)).to(acc.dtype))
        return acc

    def forward(self, hidden_states_ic):
        x_t = hidden_states_ic.to_torch().clone()
        is_1d = x_t.dim() == 1
        if is_1d:
            x_t = x_t.view(1, -1)
        logits = self.gate.forward(x_t)
        scores = logits.sigmoid()
        topk_w, topk_i = _torch.topk(scores, k=self.top_k, dim=-1)
        if self.norm_topk:
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
        topk_w = topk_w * self.routed_scaling_factor
        routed = self._routed(x_t, topk_w, topk_i)
        # no extra TP reduce: each expert's RowParallel down self-reduces, so
        # `routed` is already the full weighted MoE output on every rank.
        out = routed
        if self.shared_experts is not None:
            shared = self.shared_experts(hidden_states_ic).to_torch()
            out = out + shared
        out = from_torch(out.contiguous())
        return out.view(-1) if is_1d else out


class MiniCPM5MoEAttention(nn.Module):
    """GQA with gated attention: checkpoint q_proj packs per-head [q | gate]
    (2x heads x head_dim rows, head-major) -> contiguous column split keeps
    whole heads per rank; fp32 sigmoid gate after attention."""

    def __init__(self, hidden_size, num_heads, num_kv_heads, rope_parameters,
                 max_position=131072, head_dim=None, qkv_bias=False,
                 use_gated_attention=True, cache_config=None,
                 quant_config=None, prefix="", rms_norm_eps=1e-06):
        super().__init__()
        self.hidden_size = hidden_size
        self.total_num_heads = num_heads
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = head_dim or (hidden_size // self.total_num_heads)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim ** -0.5
        self.use_gated_attention = use_gated_attention

        if use_gated_attention:
            self.q_proj = Linear(hidden_size,
                                 self.num_heads * self.head_dim * 2, bias=qkv_bias)
            self.k_proj = Linear(hidden_size, self.num_kv_heads * self.head_dim,
                                 bias=qkv_bias)
            self.v_proj = Linear(hidden_size, self.num_kv_heads * self.head_dim,
                                 bias=qkv_bias)
        else:
            self.q_proj = Linear(hidden_size, self.q_size, bias=qkv_bias)
            self.k_proj = Linear(hidden_size, self.kv_size, bias=qkv_bias)
            self.v_proj = Linear(hidden_size, self.kv_size, bias=qkv_bias)
        self.qkv_proj = None

        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim, hidden_size, bias=False)

        self.rotary_emb = get_rope(self.head_dim, max_position=max_position,
                                   rope_parameters=rope_parameters)
        self.attn = AttentionShim(
            self.num_heads, self.head_dim, self.scaling,
            num_kv_heads=self.num_kv_heads, cache_config=cache_config,
            quant_config=quant_config, prefix=f"{prefix}.attn",
            attn_type=AttentionType.DECODER)

    def forward(self, positions, hidden_states):
        T = hidden_states.to_torch().shape[0]
        q_gate = self.q_proj(hidden_states).to_torch().clone()
        if self.use_gated_attention:
            q_gate = q_gate.view(T, self.num_heads, 2 * self.head_dim)
            q = q_gate[:, :, :self.head_dim].reshape(T, self.q_size).contiguous()
            gate = q_gate[:, :, self.head_dim:].reshape(T, self.q_size).contiguous()
        else:
            q = q_gate
            gate = None
        k = self.k_proj(hidden_states).to_torch().clone()
        v = self.v_proj(hidden_states).to_torch().clone()
        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn(q, k, v).to_torch().clone()
        if gate is not None:
            attn_output = attn_output * _torch.sigmoid(gate.to(_torch.float32)).to(
                attn_output.dtype)
        output, _ = self.o_proj(from_torch(attn_output.contiguous()))
        return output


class MiniCPM5MoEDecoderLayer(nn.Module):
    def __init__(self, config, vllm_config, prefix=""):
        super().__init__()
        cache_config = getattr(vllm_config, "cache_config", None)
        quant_config = vllm_config.quant_config
        self.hidden_size = int(config.hidden_size)
        max_position = int(getattr(config, "max_position_embeddings", 131072))
        layer_idx = extract_layer_index(prefix)
        first_k = int(getattr(config, "first_k_dense_replace", 0) or 0)
        use_gated = bool(getattr(config, "use_gated_attention", True))

        self.self_attn = MiniCPM5MoEAttention(
            hidden_size=self.hidden_size,
            num_heads=int(config.num_attention_heads),
            num_kv_heads=int(config.num_key_value_heads),
            rope_parameters=dict(getattr(config, "rope_scaling", {}) or {}),
            max_position=max_position,
            head_dim=getattr(config, "head_dim", None),
            qkv_bias=bool(getattr(config, "attention_bias", False)),
            use_gated_attention=use_gated,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
            rms_norm_eps=float(getattr(config, "rms_norm_eps", 1e-06)),
        )
        if layer_idx >= first_k:
            self.mlp = MiniCPM5MoESparseMoeBlockShim(
                vllm_config=vllm_config, prefix=f"{prefix}.mlp")
        else:
            self.mlp = Qwen2MLP(
                hidden_size=self.hidden_size,
                intermediate_size=int(config.intermediate_size),
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
            )
        self.input_layernorm = RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(self.hidden_size,
                                                eps=config.rms_norm_eps)

    def forward(self, positions, hidden_states, residual):
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions=positions,
                                       hidden_states=hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states,
                                                                residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class MiniCPM5MoEModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix=""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.prefix = maybe_prefix(prefix, "model")
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size, quant_config=quant_config,
            prefix=f"{self.prefix}.embed_tokens")
        self.layers = nn.ModuleList([
            MiniCPM5MoEDecoderLayer(config, vllm_config,
                                    prefix=f"{self.prefix}.layers.{i}")
            for i in range(int(config.num_hidden_layers))
        ])
        self.norm = RMSNorm(int(config.hidden_size), eps=config.rms_norm_eps)

    def embed_input_ids(self, input_ids):
        return self.embed_tokens(input_ids)

    def forward(self, input_ids, positions, intermediate_tensors=None,
                inputs_embeds=None):
        if input_ids is not None:
            hidden_states = self.embed_tokens(input_ids)
        else:
            hidden_states = inputs_embeds
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        hidden_states = from_torch(residual.to_torch() + hidden_states.to_torch())
        hidden_states = self.norm(hidden_states)
        return hidden_states

    def make_empty_intermediate_tensors(self, batch_size, dtype, device):
        return IntermediateTensors()


class MiniCPM5MoEForCausalLM(
    LocalArgmaxMixin, nn.Module, SupportsLoRA, SupportsPP
):
    hf_to_vllm_mapper = {}
    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
    }
    embedding_modules = {
        "embed_tokens": "input_embeddings",
        "lm_head": "output_embeddings",
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix=""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.vllm_config = vllm_config
        self.quant_config = quant_config
        self.model = MiniCPM5MoEModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                int(config.vocab_size), int(config.hidden_size),
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "lm_head"))
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(int(config.vocab_size))
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors)

    def embed_input_ids(self, input_ids):
        return self.model.embed_input_ids(input_ids)

    def forward(self, input_ids, positions, intermediate_tensors=None,
                inputs_embeds=None):
        return self.model(input_ids, positions, intermediate_tensors,
                          inputs_embeds)

    def compute_logits(self, hidden_states):
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable):
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights)
