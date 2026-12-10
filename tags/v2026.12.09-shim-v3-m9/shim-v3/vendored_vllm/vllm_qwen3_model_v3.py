# SPDX-License-Identifier: Apache-2.0
# Vendored from vLLM v0.30.0 model_executor/models/qwen3.py — the M8 shim-v3
# edition of vendored_vllm/vllm_qwen3_model.py (v0). Same class structure,
# names and forward signatures; engine components come from vllm_compat_v3
# (shim-v3 facade). Adaptations vs the v0 file (all recorded in
# notes/M8-probe.md): fused-qkv split and head views go through the zero-copy
# bridge (ic view cannot split dims); PagedAttention reads the step context
# from the paged service singleton so the vendored call self.attn(q, k, v) is
# unchanged. All ops run on the shim's native infinicore tier.
"""Inference-only Qwen3 model compatible with HuggingFace weights (shim path)."""

from collections.abc import Iterable
from typing import Any

import torch as _torch  # bridge math
import torch.nn.functional as _F

import infinitorch as torch
from infinitorch import from_torch
from infinitorch import nn
from transformers import Qwen3Config

from vllm_compat_v3 import (
    AttentionType,
    Attention as AttentionShim,
    EncoderOnlyAttention as EncoderOnlyAttentionShim,
    AutoWeightsLoader,
    CacheConfig,
    IntermediateTensors,
    LocalArgmaxMixin,
    Linear,
    LogitsProcessor,
    PPMissingLayer,
    ParallelLMHead,
    QuantizationConfig,
    QKVParallelLinear,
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
    get_rope,
    get_tensor_model_parallel_world_size,
    init_logger,
    maybe_prefix,
    set_default_rope_theta,
)

logger = init_logger(__name__)

tp_size = get_tensor_model_parallel_world_size()


class Qwen2MLP(nn.Module):
    """vLLM Qwen2MLP semantics with HF-named projections (shim-native ops)."""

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


class Qwen3Attention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        rope_parameters: dict,
        max_position: int = 4096 * 32,
        head_dim: int | None = None,
        rms_norm_eps: float = 1e-06,
        qkv_bias: bool = False,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        attn_type: str = AttentionType.DECODER,
        dual_chunk_attention_config: dict[str, Any] | None = None,
        per_layer_sliding_window: int | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.total_num_heads = num_heads
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = head_dim or hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim ** -0.5
        self.dual_chunk_attention_config = dual_chunk_attention_config

        # HF-named projections (weights load 1:1); qkv_proj is a callable
        # adapter fusing them in forward — exactly vLLM's fused QKV output.
        self.q_proj = Linear(hidden_size, self.num_heads * self.head_dim, bias=qkv_bias)
        self.k_proj = Linear(hidden_size, self.num_kv_heads * self.head_dim, bias=qkv_bias)
        self.v_proj = Linear(hidden_size, self.num_kv_heads * self.head_dim, bias=qkv_bias)

        class _QKVFn:
            def __init__(self, att):
                self.att = att

            def __call__(self, x):
                att = self.att
                q = att.q_proj(x).to_torch()
                k = att.k_proj(x).to_torch()
                v = att.v_proj(x).to_torch()
                return from_torch(_torch.cat((q, k, v), dim=-1)), None

        self._qkv_fn = _QKVFn(self)

        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=max_position,
            rope_parameters=rope_parameters,
            dual_chunk_attention_config=dual_chunk_attention_config,
        )
        attn_cls = (
            EncoderOnlyAttentionShim
            if attn_type == AttentionType.ENCODER_ONLY
            else AttentionShim
        )
        self.attn = attn_cls(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            per_layer_sliding_window=per_layer_sliding_window,
            prefix=f"{prefix}.attn",
            attn_type=attn_type,
        )
        self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)

    @property
    def qkv_proj(self):
        return self._qkv_fn

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        T = hidden_states.to_torch().shape[0]
        # separate projections (no fused cat): TP1 correctness path — the
        # fused _QKVFn cat/slice produced deterministic value corruption
        q = self.q_proj(hidden_states).to_torch().clone()  # clone barrier (F-M8-P1-3)
        k = self.k_proj(hidden_states).to_torch().clone()
        v = self.v_proj(hidden_states).to_torch().clone()
        # Add qk-norm (per-head RMSNorm; bridge views — F-M8-P1-3)
        q_by_head = self.q_norm(
            from_torch(q.view(T, self.num_heads, self.head_dim)))
        k_by_head = self.k_norm(
            from_torch(k.view(T, self.num_kv_heads, self.head_dim)))
        q = q_by_head.to_torch().clone().reshape(T, self.q_size)
        k = k_by_head.to_torch().clone().reshape(T, self.kv_size)
        q, k = self.rotary_emb(positions, q, k)   # torch in/out (bridge tier)
        attn_output = self.attn(q, k, v)
        output, _ = self.o_proj(attn_output)
        return output


class Qwen3DecoderLayer(nn.Module):
    def __init__(
        self,
        config: Qwen3Config,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        per_layer_sliding_window: int | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        set_default_rope_theta(config, default_theta=1000000)
        dual_chunk_attention_config = getattr(
            config, "dual_chunk_attention_config", None
        )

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
            dual_chunk_attention_config=dual_chunk_attention_config,
            per_layer_sliding_window=per_layer_sliding_window,
        )
        self.mlp = Qwen2MLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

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

        # Fully Connected
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


ALL_DECODER_LAYER_TYPES = {
    "attention": Qwen3DecoderLayer,
}


class Qwen3Model(nn.Module):
    """Self-contained shim variant of vLLM's Qwen3Model (Qwen2Model base inlined)."""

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
            return ALL_DECODER_LAYER_TYPES["attention"](
                config=config,
                cache_config=getattr(vllm_config, "cache_config", None),
                quant_config=quant_config,
                prefix=prefix_layer,
            )

        self.layers = nn.ModuleList([make_layer(i) for i in range(config.num_hidden_layers)])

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
                                   hidden_states.to_torch())  # final residual add (HF)
        hidden_states = self.norm(hidden_states)
        return hidden_states

    def make_empty_intermediate_tensors(self, batch_size, dtype, device):
        return IntermediateTensors()


class Qwen3ForCausalLM(
    LocalArgmaxMixin, nn.Module, SupportsLoRA, SupportsPP, SupportsEagle, SupportsEagle3
):
    hf_to_vllm_mapper = Qwen3Model.hf_to_vllm_mapper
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

        self.model = Qwen3Model(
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
