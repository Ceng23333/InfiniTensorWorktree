"""vllm_qwen3_moe_model_v3 — the MoE twin of vllm_qwen3_model_v3 (DEC-M2).

Same conventions as the dense vendored file: the module is imported UNMODIFIED
by the harness through the vllm_compat_il import flip (sys.modules[
"vllm_compat_v3"] = vllm_compat_il, THEN import this file — every
vllm_compat_v3 name binds the compat layer's TP-shadowed impls). Zero
HF-file edits; the MoE math comes from infinitorch.moe (the M12 NI sites'
implemented surface, HF-parity-proven — tests/moe_math_parity_pod.py 22/22).

Layer policy mirrors HF Qwen3MoeDecoderLayer: a layer is SPARSE iff
layer_idx not in mlp_only_layers and num_experts > 0 and
(layer_idx + 1) % decoder_sparse_step == 0 (the 30B-A3B / 235B-A22B
checkpoints are all-sparse).

TP story (DEC-M2 decision of record — TP-per-expert, correctness-first):
  router   Linear(H, E)  -> TPLinear "replicated" kind (full construct, full
            copy per rank; deterministic top-k identical on every rank)
  experts  ModuleList[Qwen3MoeExpertMLP]; per-expert gate/up = TPLinear
            "col" over I_m (no collective), down = RowParallelLinear used via
            forward_partial (GEMM WITHOUT the collective) — the weighted
            combine is summed per token and the layer's SINGLE down-AR slot
            carries the rank partials (2 ARs/layer preserved: the FF-M4
            segA->ar_g->segB->ar_g law is untouched).
  The EP variant (whole experts per rank) is the recorded decode-bs1 perf
  lever; it changes sharding + the combine collective, NOT this file's math.
"""
from collections.abc import Iterable

import torch as _torch  # bridge math
import torch.nn.functional as _F

import infinitorch as torch
from infinitorch import from_torch
from infinitorch import nn
from infinitorch import moe as _moe  # the parity-proven MoE math
from transformers import Qwen3MoeConfig

from vllm_compat_v3 import (
    AttentionType,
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
    SupportsEagle,
    SupportsEagle3,
    SupportsLoRA,
    SupportsPP,
    VllmConfig,
    VocabParallelEmbedding,
    extract_layer_index,
    get_pp_group,
    get_tensor_model_parallel_world_size,
    init_logger,
    maybe_prefix,
    set_default_rope_theta,
)

from vllm_qwen3_model_v3 import Qwen2MLP, Qwen3Attention  # the dense vendored twin

logger = init_logger(__name__)

tp_size = get_tensor_model_parallel_world_size()


def _tp_allreduce_partial(t):
    """The layer's single down-AR slot for the MoE combine. No-op at TP1
    (the flip binds vllm_compat_il's collective; same contract as the dense
    RowParallelLinear.forward's reduce)."""
    try:
        from vllm_compat_v3 import _tp_allreduce
        return _tp_allreduce(t)
    except Exception:
        return t


class Qwen3MoeExpertMLP(nn.Module):
    """One expert: gate/up (col, no collective) + down (row, partial GEMM).

    The combine weights and the single layer AR are the SPARSE BLOCK's job —
    this module never reduces across ranks."""

    def __init__(self, hidden_size, moe_intermediate_size, prefix=""):
        super().__init__()
        self.gate_proj = Linear(hidden_size, moe_intermediate_size, bias=False)
        self.up_proj = Linear(hidden_size, moe_intermediate_size, bias=False)
        self.down_proj = RowParallelLinear(moe_intermediate_size, hidden_size,
                                           bias=False)

    def forward_partial(self, x):
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        h = _F.silu(gate.to_torch()) * up.to_torch()
        # partial down GEMM — no collective (the block combines then ARs once)
        dp = self.down_proj
        if hasattr(dp, "forward_partial"):
            return dp.forward_partial(from_torch(h.contiguous()))
        # TP1 plain compat stub: plain forward IS the partial (no collective)
        out = dp(from_torch(h.contiguous()))
        out = out[0] if isinstance(out, tuple) else out
        return out.to_torch()


class Qwen3MoeRouter(nn.Module):
    """Replicated router as a SHIM module with a plain tensor weight.

    Why not the compat Linear: (1) the (H, E) shape collides with k/v locals
    at TP4 ((2048, 128) for the 30B-A3B shapes) — shape-keyed resolution
    cannot distinguish them; (2) the shim Module registers only shim
    children — a raw torch Linear is invisible to named_modules and the
    loader would call its key unmapped. A plain tensor in _parameters has
    NO _tp_shard marker -> the loader copies it WHOLE per rank (deterministic
    top-k identical everywhere) and no collective exists. The
    hf/models/qwen3_moe.py plan template holds the router the same way."""

    def __init__(self, hidden_size, num_experts):
        super().__init__()
        self.weight = _torch.empty(
            num_experts, hidden_size, dtype=_torch.bfloat16,
            device="cuda" if _torch.cuda.is_available() else "cpu")

    def forward(self, x):
        xt = x.to_torch() if not isinstance(x, _torch.Tensor) else x
        return _torch.nn.functional.linear(xt, self.weight)


class Qwen3MoeSparseMoeBlock(nn.Module):
    """Router (replicated) -> expert partials -> weighted combine -> AR.

    Eager arm: per-hit-expert partials (the HF mask-loop discipline). The
    captured runner builds the fixed-slot bmm variant over STACKED rank-local
    shards at capture-build time (infinitorch.moe.experts_forward_slots /
    stack_expert_weights) — this forward is never inside a graph."""

    def __init__(self, config: Qwen3MoeConfig, prefix: str = ""):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob
        self.gate = Qwen3MoeRouter(config.hidden_size, config.num_experts)
        self.experts = nn.ModuleList([
            Qwen3MoeExpertMLP(config.hidden_size, config.moe_intermediate_size,
                              prefix=f"{prefix}.experts.{i}")
            for i in range(config.num_experts)
        ])

    def forward(self, x):
        xt = x.to_torch() if not isinstance(x, _torch.Tensor) else x
        logits, w, ids = _moe.router_route(xt, self.gate.weight.data,
                                           self.top_k, self.norm_topk_prob)
        out = _torch.zeros_like(xt)
        E = len(self.experts)
        mask = _torch.nn.functional.one_hot(ids, num_classes=E + 1)
        mask = mask.permute(2, 1, 0)
        hit = _torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for e in hit:
            e = int(e[0])
            if e == E:
                continue
            pos, tok = _torch.where(mask[e])
            cur = xt[tok]
            partial = self.experts[e].forward_partial(
                from_torch(cur.contiguous()))            # (n, H) torch partial
            partial = partial * w[tok, pos, None]
            out.index_add_(0, tok, partial.to(out.dtype))
        # the layer's single down-AR slot (2 ARs/layer preserved)
        return from_torch(_tp_allreduce_partial(out).contiguous())


class Qwen3MoeDecoderLayer(nn.Module):
    """The dense vendored layer with the FFN swapped by the sparse policy."""

    def __init__(
        self,
        config: Qwen3MoeConfig,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        per_layer_sliding_window: int | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.layer_idx = extract_layer_index(prefix)
        set_default_rope_theta(config, default_theta=1000000)

        attn_type = AttentionType.DECODER if getattr(config, "is_causal", True) \
            else AttentionType.ENCODER_ONLY

        self.self_attn = Qwen3Attention(
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            max_position=config.max_position_embeddings,
            num_kv_heads=config.num_key_value_heads,
            rms_norm_eps=config.rms_norm_eps,
            qkv_bias=getattr(config, "attention_bias", False),
            head_dim=getattr(config, "head_dim", None),
            cache_config=cache_config,
            quant_config=quant_config,
            rope_parameters=config.rope_parameters,
            prefix=f"{prefix}.self_attn",
            attn_type=attn_type,
            dual_chunk_attention_config=getattr(
                config, "dual_chunk_attention_config", None),
            per_layer_sliding_window=per_layer_sliding_window,
        )
        sparse = ((self.layer_idx not in config.mlp_only_layers)
                  and config.num_experts > 0
                  and (self.layer_idx + 1) % config.decoder_sparse_step == 0)
        if sparse:
            self.mlp = Qwen3MoeSparseMoeBlock(config, prefix=f"{prefix}.mlp")
        else:
            self.mlp = Qwen2MLP(
                hidden_size=self.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
            )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size,
                                                eps=config.rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Self Attention
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
        )

        # Sparse / dense FFN (per the layer policy)
        hidden_states, residual = self.post_attention_layernorm(hidden_states,
                                                                residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class Qwen3MoeModel(nn.Module):
    """The dense vendored Qwen3Model shape with the MoE layer type."""

    hf_to_vllm_mapper = {}

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.prefix = maybe_prefix(prefix, "model")

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size, quant_config=quant_config,
            prefix=f"{self.prefix}.embed_tokens",
        )

        def make_layer(idx):
            prefix_layer = f"{self.prefix}.layers.{idx}"
            return Qwen3MoeDecoderLayer(
                config=config,
                cache_config=getattr(vllm_config, "cache_config", None),
                quant_config=quant_config,
                prefix=prefix_layer,
            )

        self.layers = nn.ModuleList(
            [make_layer(i) for i in range(config.num_hidden_layers)])

        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_ids is not None:
            hidden_states = self.embed_tokens(input_ids)
        else:
            hidden_states = inputs_embeds
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        hidden_states = from_torch(residual.to_torch() +
                                   hidden_states.to_torch())  # final residual (HF)
        hidden_states = self.norm(hidden_states)
        return hidden_states

    def make_empty_intermediate_tensors(self, batch_size, dtype, device):
        return IntermediateTensors()


class Qwen3MoeForCausalLM(
    LocalArgmaxMixin, nn.Module, SupportsLoRA, SupportsPP, SupportsEagle, SupportsEagle3
):
    hf_to_vllm_mapper = Qwen3MoeModel.hf_to_vllm_mapper
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }
    embedding_modules = {
        "embed_tokens": "input_embeddings",
        "lm_head": "output_embeddings",
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config

        self.config = config
        self.vllm_config = vllm_config
        self.quant_config = quant_config

        self.model = Qwen3MoeModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )

        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
            if config.tie_word_embeddings:
                self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
        else:
            self.lm_head = PPMissingLayer()

        self.logits_processor = LogitsProcessor(config.vocab_size)

        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        hidden_states = self.model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )
        return hidden_states

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        logits = self.logits_processor(self.lm_head, hidden_states)
        return logits

    def load_weights(self, weights: Iterable[tuple[str, _torch.Tensor]]) -> set:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights)
